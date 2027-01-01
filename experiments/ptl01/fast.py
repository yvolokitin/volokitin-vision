"""OpenVINO execution of the v0.4.0 graph for screening and device timing.

The network output is unchanged. Decoding stays in PyTorch on the CPU.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openvino as ov
import torch
from torch import nn
from torch.nn import functional as F

from volokitin_vision.detectors.field.v04.learn import decode, flat, project
from volokitin_vision.detectors.field.v04.model import K, S

from . import lab
from .splits import split

CORE = ov.Core()
CORE.set_property({"CACHE_DIR": str(lab.DATA / "ovcache")})


class FiniteStem(nn.Module):
    """The HGNetv2 stem without its infinite padding.

    The original pads the right and bottom edge with -inf before a 2x2 stride-one
    maximum. Repeating the edge pixel gives the same maximum for every window. It
    keeps infinities out of FP16 NPU graphs and out of the INT8 range estimates.
    """

    def __init__(self, stem):
        super().__init__()
        self.inner = stem

    def forward(self, x):
        s = self.inner
        a = s.stem1(x)
        pad = (0, 1, 0, 1)
        # The NPU compiler miscomputes this overlapping pool, so spell out the maximum.
        wide = F.pad(a, pad, mode="replicate")
        rows = torch.maximum(wide[:, :, :-1], wide[:, :, 1:])
        peak = torch.maximum(rows[:, :, :, :-1], rows[:, :, :, 1:])
        b =s.stem2b(F.pad(s.stem2a(F.pad(a, pad)), pad))
        return s.stem4(s.stem3(torch.cat((peak, b), 1)))


class Flat(nn.Module):
    """Accept NHWC uint8 canvases and return the eight raw maps."""

    def __init__(self, net, finite=True):
        super().__init__()
        self.net = net
        if finite and not isinstance(net.trunk["stem"], FiniteStem):
            net.trunk["stem"] = FiniteStem(net.trunk["stem"])

    def forward(self, x):
        out = self.net(x.permute(0, 3, 1, 2).float())
        return tuple(t for pair in out for t in pair)


class Slim(Flat):
    """Select the first 800 location-class pairs inside the graph.

    A pair among the best 800 always sits in one of the 800 cells with the highest
    class maximum, so two small selections replace one over 2.7 million scores. Pairs
    with the same score as the last place can differ from the release decoder. The
    outputs are cell, class, score logit and the 68 raw distance logits per pair.
    Boxes are decoded by the host in FP32, because FP16 pixels are too coarse.
    """

    def __init__(self, net, side=640, limit=800):
        super().__init__(net)
        self.limit = limit
        xy = []
        for s in S:
            a = torch.arange((side // s) ** 2)
            xy.append(torch.stack([a % (side // s), a // (side // s)], 1).float().add(0.5) * s)
        self.register_buffer("xy", torch.cat(xy)[None])

    def forward(self, x, size):
        raw, box = flat(self.net(x.permute(0, 3, 1, 2).float()))
        valid = (self.xy < size[:, None, :]).all(-1)
        best = raw.amax(-1).masked_fill(~valid, -100.0)
        cell = best.topk(self.limit, sorted=False).indices
        c = raw.shape[-1]
        rows = raw.gather(1, cell[..., None].expand(-1, -1, c))
        # With fewer valid cells than places the first selection also returns padding.
        rows = rows.masked_fill(~valid.gather(1, cell)[..., None], -100.0).flatten(1)
        score, pair = rows.topk(self.limit)
        where = cell.gather(1, pair // c)
        geo = box.gather(1, where[..., None].expand(-1, -1, box.shape[-1]))
        return where, pair % c, score, geo


def finish(cell, cls, score, geo, size, side=640):
    """Host half of `Slim`. The same arithmetic as the release decoder, in FP32."""
    step = np.concatenate([np.full((side // s) ** 2, s) for s in S])[cell]
    first = np.concatenate([np.full((side // s) ** 2, sum((side // q) ** 2 for q in S if q < s)) for s in S])[cell]
    width = side // step
    xy = np.stack([(cell - first) % width, (cell - first) // width], 1).astype(np.float32) + 0.5
    xy = torch.from_numpy(xy * step[:, None].astype(np.float32))
    d = project(torch.from_numpy(geo).float().reshape(-1, 4, K)) * torch.from_numpy(step).float()[:, None]
    bound = torch.tensor(size, dtype=torch.float32).repeat(2)
    box = torch.minimum(torch.cat([xy - d[:, :2], xy + d[:, 2:]], 1).clamp_min(0), bound)
    good = (box[:, 2:] > box[:, :2]).all(1)
    p = torch.from_numpy(score).float().masked_fill(~good, -float("inf")).sigmoid()
    return torch.cat([box, torch.from_numpy(cls).float()[:, None], p[:, None]], 1).numpy()


def convert(weights, batch=1, side=640, slim=False, build=None):
    net = (build or lab.network)(weights, "cpu").to(memory_format=torch.contiguous_format)
    x = torch.zeros(batch, side, side, 3, dtype=torch.uint8)
    args = (x, torch.full((batch, 2), float(side))) if slim else (x,)
    with torch.no_grad():
        model = ov.convert_model(torch.export.export(Slim(net, side) if slim else Flat(net), args))
    shapes = [[batch, side, side, 3], [batch, 2]]
    model.reshape({i: ov.PartialShape(s) for i, s in enumerate(shapes[: len(args)])})
    return model


def compiled(model, device="GPU", precision="f16", hint="THROUGHPUT"):
    config = {"PERFORMANCE_HINT": hint}
    if device in ("GPU", "CPU"):
        config["INFERENCE_PRECISION_HINT"] = precision
    return CORE.compile_model(model, device, config)


def positions(name, part):
    """Row numbers of a sublist, for example `search` inside `holdout`."""
    keep = set(split(part))
    return [i for i, k in enumerate(split(name)) if k in keep]


def proposals(program, name, geometry="letterbox", limit=800, count=None, index=None):
    """Same contract as lab.proposals, using asynchronous requests.

    With `index`, only those images run and all other rows stay zero.
    """
    images, sizes, ids = lab.inputs(name, geometry)
    n = len(ids) if count is None else count
    todo = range(n) if index is None else index
    out = np.zeros((n, limit, 6), np.float32)
    batch = program.input(0).shape[0]
    if batch != 1:
        raise ValueError("Expected a batch-one program")
    torch.set_num_threads(1)

    slim = len(program.inputs) == 2

    def store(i, maps):
        if slim:
            out[i] = finish(*(m[0] for m in maps), sizes[i, :2].tolist())
            return
        maps = [torch.from_numpy(m).float() for m in maps]
        pairs = list(zip(maps[::2], maps[1::2], strict=True))
        out[i] = decode(pairs, [sizes[i, :2].tolist()], limit)[0].numpy()

    with ThreadPoolExecutor(8) as pool:
        jobs = []
        queue = ov.AsyncInferQueue(program)

        def done(request, i):
            maps = [np.array(request.get_output_tensor(k).data) for k in range(len(program.outputs))]
            jobs.append(pool.submit(store, i, maps))

        queue.set_callback(done)
        for i in todo:
            feed = {0: np.ascontiguousarray(images[i : i + 1])}
            if slim:
                feed[1] = sizes[i : i + 1, :2].astype(np.float32)
            queue.start_async(feed, i)
            while sum(not j.done() for j in jobs[-64:]) > 24:
                time.sleep(0.002)
        queue.wait_all()
        for j in jobs:
            j.result()
    if len(jobs) != len(todo) or not np.isfinite(out).all():
        raise ValueError("Incomplete or nonfinite proposals")
    return out
