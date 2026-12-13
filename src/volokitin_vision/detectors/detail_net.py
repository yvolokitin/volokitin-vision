"""Experimental single-frame detector with a supervised, hard routing budget.

The shallow encoder reads each source patch with a halo. In inference only the
current patch needs dense high-resolution activations. Global fusion and the
head still use a full stride-eight map. Training retains autograd activations.
Each class can represent one box per cell. This module has no pretrained weights.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class Prediction:
    height: int
    width: int
    logits: Tensor             # [class, row, column]
    offsets: Tensor            # [class, xy, row, column], fraction of valid cell
    log_sizes: Tensor          # [class, wh, row, column], log of size in strides
    route_logits: Tensor       # [tile], row-major
    selected: tuple[int, ...]


def _integer(value):
    return type(value) is int and value > 0


class DetailNet(nn.Module):
    """Native RGB input, sparse external category IDs, and one shared box head."""

    stride = 8
    # Three stride-two 4x4 convolutions and a final 3x3 cover 38 pixels.
    # A 16-pixel halo on either side of an 8-pixel cell covers that footprint.
    halo = 16

    def __init__(self, category_ids=(1,), tile_size=128, width=16, category_names=None):
        super().__init__()
        ids = tuple(category_ids)
        if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct nonnegative integer category IDs")
        if not _integer(tile_size) or tile_size % self.stride:
            raise ValueError("tile_size must be a positive multiple of eight")
        if not _integer(width) or width < 4:
            raise ValueError("width must be an integer >= 4")
        self.category_ids, self.tile_size, self.width = ids, tile_size, width
        names = tuple(map(str, ids)) if category_names is None else tuple(category_names)
        if (len(names) != len(ids) or any(not isinstance(n, str) or not n.strip() for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("Supply one distinct class name for each category ID")
        self.category_names = names
        shallow = width // 2
        self.early = nn.Sequential(
            nn.Conv2d(3, shallow, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(shallow, shallow, 4, 2, 1, groups=shallow), nn.SiLU(),
            nn.Conv2d(shallow, width, 4, 2, 1), nn.SiLU(),
        )
        self.context = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.SiLU())
        self.base = nn.Sequential(nn.Conv2d(2 * width, width, 3, padding=1), nn.SiLU())
        self.router = nn.Conv2d(width, 1, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        self.fuse = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.SiLU())
        self.head = nn.Conv2d(width, 5 * len(ids), 1)
        with torch.no_grad():
            self.head.bias[::5].fill_(-2.0)

    def _patch(self, image, y, x):
        """Read a single tile with overlap, padding only outside the input."""
        h, w = image.shape[-2:]
        a, b = y.start * self.stride - self.halo, y.stop * self.stride + self.halo
        c, d = x.start * self.stride - self.halo, x.stop * self.stride + self.halo
        view = image[:, max(0, a):b, max(0, c):d].unsqueeze(0)
        rgb = view.to(self.head.weight)
        if image.dtype == torch.uint8:
            rgb = rgb / 255
        return F.pad(rgb, (max(0, -c), max(0, d - w), max(0, -a), max(0, b - h)))

    @staticmethod
    def _stitch(tiles, cols):
        return torch.cat([torch.cat(tiles[i:i + cols], dim=3)
                          for i in range(0, len(tiles), cols)], dim=2)

    def forward(self, image: Tensor, budget=None, *, selected=None) -> Prediction:
        """Use [3,H,W] uint8 or floating RGB in [0,1]. Default budget is ceil(N/4).

        Pass explicit tile indices instead of a budget for controlled training.
        Ranking is discrete. The route loss supervises the selector directly.
        """
        if image.ndim != 3 or image.shape[0] != 3 or min(image.shape) < 1:
            raise ValueError("Expected one nonempty RGB tensor [3,H,W]")
        if image.dtype != torch.uint8 and not image.is_floating_point():
            raise ValueError("Expected uint8 or floating point RGB")
        if image.is_floating_point() and not (image.amin() >= 0 and image.amax() <= 1):
            raise ValueError("Floating RGB values must be finite and in [0,1]")
        h, w = image.shape[-2:]
        rows, cols = math.ceil(h / self.tile_size), math.ceil(w / self.tile_size)
        n = rows * cols
        if selected is not None:
            selected = tuple(selected)
            if (budget is not None or any(type(i) is not int or not 0 <= i < n for i in selected)
                    or len(set(selected)) != len(selected)):
                raise ValueError("Use distinct valid tile indices without a budget")
        elif budget is None:
            budget = math.ceil(n / 4)
        elif type(budget) is not int or not 0 <= budget <= n:
            raise ValueError("Budget must be an integer between zero and the tile count")

        step = self.tile_size // self.stride
        ny, nx = math.ceil(h / self.stride), math.ceil(w / self.stride)
        areas = [(slice(r, min(r + step, ny)), slice(c, min(c + step, nx)))
                 for r in range(0, ny, step) for c in range(0, nx, step)]
        margin = self.halo // self.stride
        early, rgb = [], []
        for y, x in areas:
            patch = self._patch(image, y, x)
            early.append(self.early(patch)[:, :, margin:-margin, margin:-margin])
            rgb.append(F.avg_pool2d(patch[:, :, self.halo:-self.halo, self.halo:-self.halo],
                                    self.stride))
        context = self.context(self._stitch(rgb, cols))
        context = context + context.mean((2, 3), keepdim=True)
        base = self.base(torch.cat([self._stitch(early, cols), context], dim=1))
        priorities = self.router(base)[0, 0]
        scores = torch.stack([priorities[y, x].mean() + priorities[y, x].amax()
                              for y, x in areas])
        if selected is None:
            # Stable tie breaking by row-major index, with one host transfer.
            values = scores.detach().tolist()
            selected = tuple(sorted(range(n), key=lambda i: -values[i])[:budget])

        tiles = [base[:, :, y, x] for y, x in areas]
        for i in selected:
            patch = self._patch(image, *areas[i])
            local = self.detail(patch)[:, :, margin:-margin, margin:-margin]
            tiles[i] = tiles[i] + self.fuse(torch.cat([tiles[i], local], dim=1))
        raw = self.head(self._stitch(tiles, cols)).reshape(len(self.category_ids), 5, ny, nx)
        return Prediction(h, w, raw[:, 0], raw[:, 1:3].sigmoid(), raw[:, 3:5], scores, selected)

    def _extent(self, pred, row, col):
        return (min(self.stride, pred.width - col * self.stride),
                min(self.stride, pred.height - row * self.stride))

    def loss(self, pred, targets, route_targets=None, *, hard_negatives=0):
        """Targets are (category_id, x1, y1, x2, y2) rows in source pixels.

        By default each nonempty core tile has a positive routing label.
        Override with a probability per tile for a miss or gain objective.
        Same-class collisions in one cell are rejected to avoid silent GT loss.
        """
        centers = torch.zeros_like(pred.logits, device="cpu")
        routes = torch.zeros_like(pred.route_logits, device="cpu")
        indices, offsets, sizes = [], [], []
        for category, x1, y1, x2, y2 in targets:
            if (category not in self.category_ids or not 0 <= x1 < x2 <= pred.width
                    or not 0 <= y1 < y2 <= pred.height):
                raise ValueError("Unknown category or invalid source box")
            cx, cy = float(x1 + x2) / 2, float(y1 + y2) / 2
            row, col = int(cy // self.stride), int(cx // self.stride)
            key = (self.category_ids.index(category), row, col)
            if centers[key]:
                raise ValueError("Two centers of the same class share a cell")
            centers[key] = 1
            indices.append(key)
            dx, dy = self._extent(pred, row, col)
            offsets.append(((cx - col * self.stride) / dx, (cy - row * self.stride) / dy))
            sizes.append((math.log((x2 - x1) / self.stride), math.log((y2 - y1) / self.stride)))
            tile = int(cy // self.tile_size) * math.ceil(pred.width / self.tile_size)
            routes[tile + int(cx // self.tile_size)] = 1
        if route_targets is not None:
            labels = torch.as_tensor(route_targets, device="cpu", dtype=routes.dtype).detach()
            if labels.shape != routes.shape or not ((labels >= 0) & (labels <= 1)).all():
                raise ValueError("Expected a finite probability for every tile")
            routes = labels

        truth = centers.to(pred.logits)
        ce = F.binary_cross_entropy_with_logits(pred.logits, truth, reduction="none")
        focal = ce * (pred.logits.sigmoid() - truth).square()
        center = (truth * focal).sum() / max(1, len(indices)) + 5 * ((1 - truth) * focal).mean()
        if type(hard_negatives) is not int or hard_negatives < 0:
            raise ValueError("hard_negatives must be a nonnegative integer")
        if hard_negatives and len(indices) < truth.numel():
            bg = focal[truth == 0]
            center = center + 5 * bg.topk(min(hard_negatives, bg.numel())).values.mean()
        route = F.binary_cross_entropy_with_logits(pred.route_logits, routes.to(pred.route_logits))
        offset = size = pred.logits.new_zeros(())
        if indices:
            idx = tuple(torch.tensor(v, device=pred.logits.device) for v in zip(*indices))
            xy = pred.offsets.permute(0, 2, 3, 1)[idx]
            wh = pred.log_sizes.permute(0, 2, 3, 1)[idx]
            offset = F.smooth_l1_loss(xy, xy.new_tensor(offsets))
            size = F.smooth_l1_loss(wh, wh.new_tensor(sizes))
        return dict(total=center + offset + size + route, center=center, offset=offset,
                    size=size, route=route)

    @torch.no_grad()
    def decode(self, pred, threshold=0.25, limit=100):
        """Return score-sorted dense candidates, clipped to image bounds, without NMS."""
        if not 0 <= threshold <= 1 or type(limit) is not int or limit < 0:
            raise ValueError("Invalid threshold or limit")
        if limit == 0:
            return []
        if not all(torch.isfinite(t).all().item()
                   for t in (pred.logits, pred.offsets, pred.log_sizes, pred.route_logits)):
            raise ValueError("Nonfinite prediction")
        scores = pred.logits.sigmoid().flatten()
        keep = torch.nonzero(scores > threshold).flatten()
        idx = keep[torch.argsort(scores[keep], descending=True, stable=True)[:limit]]
        ny, nx = pred.logits.shape[-2:]
        # Gather only retained candidates, avoiding two full-frame copies of
        # all four regression channels for every class on large images.
        channel, cells = idx // (ny * nx), idx % (ny * nx)
        rows, cols = cells // nx, cells % nx
        xy = pred.offsets[channel, :, rows, cols]
        wh = pred.log_sizes[channel, :, rows, cols]
        boxes = torch.cat((xy, wh), dim=1).tolist()
        result = []
        for i, score, (ox, oy, lw, lh) in zip(idx.tolist(), scores[idx].tolist(), boxes):
            category, cell = divmod(i, ny * nx)
            row, col = divmod(cell, nx)
            dx, dy = self._extent(pred, row, col)
            cx, cy = col * self.stride + ox * dx, row * self.stride + oy * dy
            rw, rh = (self.stride * math.exp(min(v, 20)) / 2 for v in (lw, lh))
            box = (max(0., cx - rw), max(0., cy - rh),
                   min(pred.width, cx + rw), min(pred.height, cy + rh))
            if box[2] > box[0] and box[3] > box[1]:
                result.append(dict(category_id=self.category_ids[category], score=score, xyxy=box))
        return result

    def save(self, path):
        config = dict(category_ids=self.category_ids, category_names=self.category_names,
                      tile_size=self.tile_size, width=self.width)
        with Path(path).open("xb") as f:
            torch.save(dict(format="vv-detail/1", config=config, state=self.state_dict()), f)

    @classmethod
    def load(cls, path, map_location="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != "vv-detail/1":
            raise ValueError("Unknown DetailNet checkpoint")
        model = cls(**checkpoint["config"])
        dtype = checkpoint["state"]["head.weight"].dtype
        if not dtype.is_floating_point or any(t.dtype != dtype for t in checkpoint["state"].values()):
            raise ValueError("Expected homogeneous floating-point weights")
        if any(not torch.isfinite(t).all() for t in checkpoint["state"].values()):
            raise ValueError("Non-finite DetailNet checkpoint")
        model.to(dtype=dtype)
        model.load_state_dict(checkpoint["state"], strict=True)
        return model.to(map_location).eval()
