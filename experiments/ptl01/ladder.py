"""PTL01-E: where objects are lost. Best IoU of every val2017 object at each stage of the output path.

usage: python -m experiments.ptl01.ladder NAME.npy ...   (proposal caches in canvas coordinates, val2017, letterbox)
Recall is averaged over IoU 0.50:0.95. It ignores score order and one-to-one matching, so it is a ceiling.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torchvision.ops import box_iou

from . import lab

T = np.linspace(0.5, 0.95, 10)


def best(gt, boxes, same):
    if not len(boxes):
        return np.zeros(len(gt))
    iou = box_iou(torch.from_numpy(gt), torch.from_numpy(np.asarray(boxes, np.float64))).numpy()
    return np.where(same, iou, 0).max(1)


def work(job):
    file, lo, hi = job
    torch.set_num_threads(1)
    gt = lab.truth("val2017")
    cats = {int(c): i for i, c in enumerate(lab.categories())}
    ids = lab.split("val2017")
    tops = np.load(lab.CACHE / file, mmap_mode="r")
    outer = tops.shape[-1] == 7
    sizes = None if outer else lab.inputs("val2017")[1]
    out = []
    for i in range(lo, hi):
        ann = [a for a in gt.imgToAnns[ids[i]] if not a["iscrowd"]]
        if not ann:
            continue
        g = np.array([a["bbox"] for a in ann], float)
        g[:, 2:] += g[:, :2]
        c = np.array([cats[a["category_id"]] for a in ann])[:, None]
        rows = np.array(tops[i])
        if outer:
            box = np.column_stack([rows[:, 1], rows[:, 2], rows[:, 1] + rows[:, 3], rows[:, 2] + rows[:, 4]])
            cls = np.array([cats[int(k)] for k in rows[:, 6]])[None]
            stages = [best(g, box, True), best(g, box, c == cls), best(g, box[:100], c == cls[:, :100])]
        else:
            w, h, ow, oh = sizes[i]
            scale = np.array([ow / w, oh / h] * 2)
            rows = rows[rows[:, 5] > 0]
            stages = [best(g, rows[:, :4] * scale, True), best(g, rows[:, :4] * scale, c == rows[None, :, 4])]
            wide = lab.suppress(rows, cap=800)
            stages.append(best(g, wide[:, :4] * scale, c == wide[None, :, 4]))
            for kept in (wide[:100], lab.vote(rows)):
                stages.append(best(g, kept[:, :4] * scale, c == kept[None, :, 4]))
        out.append(np.column_stack([[a["area"] for a in ann], *stages]))
    return np.concatenate(out)


if __name__ == "__main__":
    names = sys.argv[1:]
    cuts = np.linspace(0, 5000, 13).astype(int)
    lab.inputs("val2017")
    with ProcessPoolExecutor(6) as pool:
        for file in names:
            r = np.concatenate(list(pool.map(work, [(file, a, b) for a, b in zip(cuts, cuts[1:])])))
            stage = ["any class, all pairs", "right class, all pairs", "right class, final 100"]
            if r.shape[1] == 6:
                stage = stage[:2] + ["after NMS, no cap", "after NMS, cap 100", "vote, cap 100"]
            for area, lo, hi in (("all", 0, 1e10), ("S", 0, 1024), ("M", 1024, 9216), ("L", 9216, 1e10)):
                q = r[(r[:, 0] >= lo) & (r[:, 0] < hi), 1:]
                for k, name in enumerate(stage):
                    lab.record("ladder", file=file, area=area, stage=name, n=len(q),
                               mean=round(100 * float((q[:, k, None] >= T).mean()), 2),
                               r50=round(100 * float((q[:, k] >= 0.5).mean()), 2),
                               r75=round(100 * float((q[:, k] >= 0.75).mean()), 2))
