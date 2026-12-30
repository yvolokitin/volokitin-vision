"""PTL01-E control: is a better box in the group real information or the luck of many draws?

usage: python -m experiments.ptl01.luck NAME.npy   (val2017 proposals, letterbox)
For every object matched by a final winner at IoU >= 0.5, compare its winner, the best member of the
winner's own group, and the best of the same winner moved by the shifts of an unrelated group with the
same member count and a similar box size. Shifts are relative to width and height.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torchvision.ops import box_iou

from . import lab

T = np.linspace(0.5, 0.95, 10)


def iou(a, b):
    return box_iou(torch.from_numpy(np.asarray(a, np.float64)), torch.from_numpy(np.asarray(b, np.float64))).numpy()


def work(job):
    file, lo, hi = job
    torch.set_num_threads(1)
    gt = lab.truth("val2017")
    cats = {int(c): i for i, c in enumerate(lab.categories())}
    ids, sizes = lab.split("val2017"), lab.inputs("val2017")[1]
    tops = np.load(lab.CACHE / file, mmap_mode="r")
    cases = []
    for i in range(lo, hi):
        ann = [a for a in gt.imgToAnns[ids[i]] if not a["iscrowd"]]
        if not ann:
            continue
        w, h, ow, oh = sizes[i]
        scale = np.array([ow / w, oh / h] * 2)
        g = np.array([a["bbox"] for a in ann], float)
        g[:, 2:] += g[:, :2]
        c = np.array([cats[a["category_id"]] for a in ann])
        rows = np.array(tops[i], np.float64)
        rows = rows[rows[:, 5] > 0]
        rows[:, :4] *= scale
        win = lab.suppress(np.array(tops[i])).astype(np.float64)
        win[:, :4] *= scale
        cross = iou(g, win[:, :4]) * (c[:, None] == win[None, :, 4])
        for k in np.flatnonzero(cross.max(1) >= 0.5):
            leader = win[cross[k].argmax()]
            same = rows[rows[:, 4] == leader[4]]
            group = same[iou(leader[None, :4], same[:, :4])[0] >= 0.55, :4]
            wh = np.tile(leader[2:4] - leader[:2], 2)
            cases.append((g[k], leader[:4], (group - leader[:4]) / wh, ann[k]["area"]))
    rng = np.random.default_rng(lo)
    size = np.array([len(x[2]) for x in cases])
    span = np.log2(np.array([np.sqrt((x[1][2] - x[1][0]) * (x[1][3] - x[1][1])) for x in cases]))
    out = []
    for k, (truth, leader, shift, area) in enumerate(cases):
        near = np.flatnonzero((np.abs(np.log2(size / size[k])) < 0.35) & (np.abs(span - span[k]) < 0.7))
        near = near[near != k]
        if not len(near):
            continue
        wh = np.tile(leader[2:4] - leader[:2], 2)
        own = iou(truth[None], leader + shift * wh)[0].max()
        fake = np.mean([iou(truth[None], np.vstack([leader, leader + cases[j][2] * wh]))[0].max()
                        for j in rng.choice(near, 5)])
        fakes = [iou(truth[None], np.vstack([leader, leader + cases[j][2] * wh]))[0].max() for j in rng.choice(near, 5)]
        out.append([area, iou(truth[None], leader[None])[0, 0], own, fake,
                    np.mean([(f >= T).mean() for f in fakes]), size[k]])
    return np.array(out)


if __name__ == "__main__":
    file = sys.argv[1]
    cuts = np.linspace(0, 5000, 13).astype(int)
    lab.inputs("val2017")
    with ProcessPoolExecutor(6) as pool:
        r = np.concatenate(list(pool.map(work, [(file, a, b) for a, b in zip(cuts, cuts[1:])])))
    for area, lo, hi in (("all", 0, 1e10), ("S", 0, 1024), ("M", 1024, 9216), ("L", 9216, 1e10)):
        q = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
        lab.record("luck", file=file, area=area, n=len(q), members=float(np.median(q[:, 5])),
                   winner=round(100 * float((q[:, 1, None] >= T).mean()), 2),
                   own_group=round(100 * float((q[:, 2, None] >= T).mean()), 2),
                   shuffled=round(100 * float(q[:, 4].mean()), 2),
                   iou=[round(float(v), 4) for v in q[:, 1:4].mean(0)])
