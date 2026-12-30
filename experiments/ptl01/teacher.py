"""PTL01-F: one D-FINE-L pass per source image. usage: python -m experiments.ptl01.teacher val|fit|extra COUNT [START]

Saves [n, 100, 6] rows: class index, x0, y0, x1, y1 in original pixels, probability.
`val` scores the FP16 teacher on the first COUNT val2017 images as a sanity check.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openvino as ov
import torch
from PIL import Image
from torch import nn

from . import fast, lab
from .splits import image_path, split

part, count = sys.argv[1], int(sys.argv[2])
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
name = "val2017" if part == "val" else part
path = lab.DATA / "ir" / "dfine-large.xml"


class Flat(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(pixel_values=x.permute(0, 3, 1, 2).float() / 255)
        return out.logits, out.pred_boxes


if not path.exists():
    from transformers import DFineForObjectDetection

    net = DFineForObjectDetection.from_pretrained(lab.DATA / "dl" / "dfine-large", use_safetensors=True).eval()
    with torch.no_grad():
        model = ov.convert_model(torch.export.export(Flat(net), (torch.zeros(1, 640, 640, 3, dtype=torch.uint8),)))
    model.reshape([1, 640, 640, 3])
    ov.save_model(model, path, compress_to_fp16=False)
program = fast.compiled(fast.CORE.read_model(path), "GPU", "f16")
ids = split(name)[start : start + count]
out = np.zeros((len(ids), 100, 6), np.float32)


def load(i):
    with Image.open(image_path(name, ids[i])) as im:
        rgb = im.convert("RGB")
    return i, rgb.size, np.asarray(rgb.resize((640, 640), Image.Resampling.BILINEAR))[None]


def done(request, item):
    i, (w, h) = item
    prob = 1 / (1 + np.exp(-np.array(request.get_output_tensor(0).data[0], np.float64)))
    box = np.array(request.get_output_tensor(1).data[0], np.float64)
    top = np.argsort(-prob.ravel(), kind="stable")[:100]
    q, c = np.divmod(top, prob.shape[1])
    b = box[q]
    out[i] = np.column_stack([c, (b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h,
                              (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h, prob.ravel()[top]])


queue = ov.AsyncInferQueue(program)
queue.set_callback(done)
t = time.time()
with ThreadPoolExecutor(8) as pool:
    for a in range(0, len(ids), 64):
        for i, wh, px in pool.map(load, range(a, min(a + 64, len(ids)))):
            queue.start_async({0: px}, (i, wh))
        if a % 6400 == 0 and a:
            print(a, round(a / (time.time() - t), 1), "img/s", flush=True)
queue.wait_all()
print("rate", round(len(ids) / (time.time() - t), 1), "finite", np.isfinite(out).all(), flush=True)
if part == "val":
    rows = np.column_stack([np.repeat(ids, 100), out[:, :, 1:3].reshape(-1, 2),
                            (out[:, :, 3:5] - out[:, :, 1:3]).reshape(-1, 2), out[:, :, 5].reshape(-1),
                            lab.categories()[out[:, :, 0].reshape(-1).astype(int)]])
    m, _ = lab.evaluate(rows, "val2017", ids)
    lab.record("dfine-large", split=f"val2017[:{count}]", precision="f16", cap=100, metrics=m)
else:
    np.savez(lab.CACHE / f"teacher-large-{part}-{start}-{count}.npz", ids=np.array(ids), rows=out)
