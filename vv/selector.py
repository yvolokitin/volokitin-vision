"""Small car-centre heatmap used to rank windows before running the detector."""
import argparse
import json
from time import perf_counter

import numpy as np
from PIL import Image

from .paths import DATA
from .train import _name

# 3840 x 2160 -> 960 x 544. A heatmap cell describes about 32 x 32 source pixels.
W, H = 120, 68


def training_rows(sources, gap=0):
    """Optionally impose an extra numeric ID buffer, not a flight identifier."""
    if gap < 0:
        raise ValueError("gap must be non-negative")
    valid = [s for s in sources if s["split"] == "valid"]
    ids = {s["id"] for s in valid}
    scenes = {s["scene"] for s in valid}
    rows = []
    for s in sources:
        if s["split"] != "train":
            continue
        if s["id"] in ids or s["scene"] in scenes:
            raise ValueError("Overlapping train/valid sources or scenes")
        if not any(abs(s["id"] - v) <= gap for v in ids):
            rows.append(s)
    if not valid or not rows:
        raise ValueError("Need both validation and training images after the ID buffer")
    return rows


def labels(source):
    mask = np.zeros((1, H, W), dtype=np.float32)
    for x, y, w, h in source["boxes"]:
        row = min(H-1, int((y + h/2) * H / source["height"]))
        col = min(W-1, int((x + w/2) * W / source["width"]))
        mask[0, row, col] = 1
    return mask


def thumbnail(image, *, portrait=False):
    size = (H*8, W*8) if portrait else (W*8, H*8)
    small = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=1.5)
    return (np.asarray(small, dtype=np.float32).transpose(2, 0, 1) - 128) / 64


def network():
    from torch import nn
    layers = []
    for cin, cout, stride in [(3, 12, 2), (12, 24, 2), (24, 32, 2), (32, 32, 1)]:
        layers += [nn.Conv2d(cin, cout, 2 + stride, stride, 1, bias=False),
                   nn.BatchNorm2d(cout), nn.SiLU()]
    return nn.Sequential(*layers, nn.Conv2d(32, 1, 1))


def load_weights(path):
    """Load a trusted selector checkpoint for inference without a dataset."""
    import torch
    net = network()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().to(memory_format=torch.channels_last)


def rank_windows(heat, grid, side, width, height, budget):
    """Cover new predicted mass. Downweight centres near internal crop edges."""
    if not 1 <= budget <= len(grid) or len(set(grid)) != len(grid):
        raise ValueError("Expected a non-empty grid with unique windows and a valid budget")
    if heat.ndim != 2 or not np.isfinite(heat).all() or heat.min() < 0:
        raise ValueError("Expected a finite nonnegative 2D heatmap")
    cy, cx = np.indices(heat.shape)
    cx = (cx + .5) * width / heat.shape[1]
    cy = (cy + .5) * height / heat.shape[0]
    masks = []
    for x, y in grid:
        # At a true frame boundary there is no adjacent window to prefer.
        dx = np.minimum(cx-x if x > 0 else side, x+side-cx if x+side < width else side)
        dy = np.minimum(cy-y if y > 0 else side, y+side-cy if y+side < height else side)
        masks.append(np.broadcast_to(np.minimum(dx, dy), heat.shape))
    weights = np.clip(np.array(masks, dtype=np.float32) / 48, 0, 1)
    covered = np.zeros_like(heat, dtype=np.float32)
    chosen = []
    for _ in range(budget):
        gain = (np.maximum(weights - covered, 0) * heat).sum(axis=(1, 2))
        gain[chosen] = -1
        i = int(gain.argmax())
        chosen.append(i)
        np.maximum(covered, weights[i], out=covered)
    return [grid[i] for i in chosen]


def fit(rows, folder, epochs, seed):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    images = []
    for s in rows:
        with Image.open(folder / s["file_name"]) as im:
            images.append(thumbnail(im.convert("RGB")))
    x = torch.from_numpy(np.stack(images))
    y = torch.from_numpy(np.stack([labels(s) for s in rows]))
    if not y.any():
        raise ValueError("No positive examples")
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.
        for ix in torch.randperm(len(x)).split(4):
            batch, target = x[ix], y[ix]
            axes = [dim for dim in (2, 3) if torch.rand(()) < .5]
            batch, target = batch.flip(axes), target.flip(axes)
            if torch.rand(()) < .5:
                batch, target = batch.transpose(2, 3), target.transpose(2, 3)
            batch = batch * (torch.rand(len(ix), 1, 1, 1)*.4 + .8) + torch.randn(len(ix), 1, 1, 1)*.15
            logits = net(batch.contiguous(memory_format=torch.channels_last))
            # Focal weighting for sparse centre cells.
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            loss = (bce * (1 - (-bce).exp()).square() * (1 + 8*target)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(ix)
        schedule.step()
        losses.append(epoch_loss / len(rows))
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{epochs}, train loss {losses[-1]:.6f}", flush=True)
    return net.eval(), losses


def heatmap(model, image):
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(thumbnail(image, portrait=image.height > image.width)).unsqueeze(0)
        # Relative priority, not a calibrated probability of presence.
        return model(x)[0, 0].sigmoid().pow(4).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=_name, default="pilot1024")
    parser.add_argument("--run", type=_name, required=True)
    parser.add_argument("--gap", type=int, default=0, help="Exclude train IDs within this distance of valid")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    import torch
    torch.set_num_threads(min(3, torch.get_num_threads()))
    data = json.loads((DATA / "prepared" / args.dataset / "manifest.json").read_bytes())
    rows = training_rows(data["sources"], args.gap)
    out = DATA / "runs" / args.run
    if out.exists():
        parser.error(f"Run already exists: {out}")
    start = perf_counter()
    model, losses = fit(rows, DATA / "songdo-v2/train/images", args.epochs, args.seed)
    meta = dict(version=1, **vars(args), source_sha256=data["source_sha256"],
                ids=[s["id"] for s in rows], scenes=sorted({s["scene"] for s in rows}),
                boxes=sum(len(s["boxes"]) for s in rows), loss=losses,
                seconds=perf_counter()-start, parameters=sum(p.numel() for p in model.parameters()))
    out.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), out / "selector.pt")
    (out / "selector.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(out, len(rows), "train frames,", meta["boxes"], "cars,", meta["parameters"], "parameters")


if __name__ == "__main__":
    main()
