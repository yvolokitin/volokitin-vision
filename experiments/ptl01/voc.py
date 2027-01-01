"""An outside check on PASCAL VOC 2007: photographs that no training list contains.

python -m experiments.ptl01.voc prepare                 build COCO-style labels from the XML files
python -m experiments.ptl01.voc copies ITEM ...         VOC images close to training images. ITEM is a list
                                                        such as fit or extra:96000, or a teacher file
python -m experiments.ptl01.voc score NAME=weights.pt [...]    one FP32 pass per set of weights
python -m experiments.ptl01.voc pair FIRST SECOND [nms|vote] [DRAWS]   paired bootstrap, copies left out.
                                                        Default: vote and 1,000 resamples

NAME:stretch uses the input shape of E60, in both commands. That pass runs in PyTorch, the others in OpenVINO.
A weights file may be a bare state or a release checkpoint. OpenVINO is needed for `score` without :stretch only.
All 20 classes exist in COCO. Objects marked `difficult` are ignored, neither hit nor miss.
"""

import json
import sys
import xml.etree.ElementTree as ET

import numpy as np

from . import lab, stats
from .splits import DATA, labels, split

ROOT = DATA / "data" / "voc"
RENAMED = {"aeroplane": "airplane", "motorbike": "motorcycle", "sofa": "couch", "pottedplant": "potted plant",
           "diningtable": "dining table", "tvmonitor": "tv"}


def prepare():
    known = {c["name"]: c for c in labels("val2017")["categories"]}
    images, rows, used = [], [], set()
    for path in sorted((ROOT / "VOCdevkit/VOC2007/Annotations").glob("*.xml")):
        tree = ET.parse(path).getroot()
        key, size = int(path.stem), tree.find("size")
        images.append(dict(id=key, width=int(size.find("width").text), height=int(size.find("height").text)))
        for item in tree.findall("object"):
            name = item.find("name").text
            c = known[RENAMED.get(name, name)]["id"]
            used.add(c)
            # VOC corners are one-based and inclusive.
            x, y, a, b = (float(item.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            w, h = a - x + 1, b - y + 1
            rows.append(dict(id=len(rows) + 1, image_id=key, category_id=c, bbox=[x - 1, y - 1, w, h], area=w * h,
                             iscrowd=int(item.find("difficult").text)))
    kept = [c for c in labels("val2017")["categories"] if c["id"] in used]
    (ROOT / "instances_voc2007.json").write_text(json.dumps(dict(images=images, annotations=rows, categories=kept)))
    print(len(images), "images,", len(rows), "objects,", sum(r["iscrowd"] for r in rows), "difficult,", len(kept), "classes")


def copies(files):
    from .overlap import near

    known = []
    for f in files:
        name, _, count = f.partition(":")
        if name in ("fit", "bn", "scores", "extra"):
            known += [(name, k) for k in split(name)[: int(count or 0) or None]]
        else:
            known += [("extra" if "extra" in f else "fit", k) for k in np.load(lab.CACHE / f)["ids"].tolist()]
    found = near([("voc", k) for k in split("voc")], known)
    (lab.CACHE / "overlap-voc.json").write_text(json.dumps(dict(files=files, count=len(known), pairs=found)))
    print(len(known), "training images,", len({q[0] for q in found}), "VOC images are near copies", found[:12])


def score(items):
    for item in items:
        name, file = item.split("=")
        path = cache(name)
        if not path.exists():
            state = lab.state(DATA / file)
            if name.endswith(":stretch"):
                tops = lab.proposals(lab.network(state), "voc", "stretch")
            else:
                from . import fast

                tops = fast.proposals(fast.compiled(fast.convert(state, slim=True), "GPU", "f32"), "voc")
            np.save(path, tops)
        print(name, "done", flush=True)


def cache(name):
    """The shape is part of the file name, so one set of weights can hold both."""
    return lab.CACHE / f"{name.replace(':', '-')}-voc-f32.npy"


def pair(first, second, post="vote", draws=1000):
    known = json.loads((lab.CACHE / "overlap-voc.json").read_text())
    ids = sorted(set(split("voc")) - {q[0] for q in known["pairs"]})
    out = []
    for name in (first, second):
        shape = "stretch" if name.endswith(":stretch") else "letterbox"
        rows = lab.detections(np.load(cache(name)), "voc", shape, lab.vote if post == "vote" else lab.suppress)
        out.append(lab.evaluate(rows, "voc", ids))
    (m, x), (n, y) = out
    r = stats.paired(x, y, draws=int(draws), workers=6)
    lab.record("voc", first=first, second=second, post=post, images=len(ids),
               **{k: [round(m[k], 3), round(n[k], 3)] for k in ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")},
               **{k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    job, rest = sys.argv[1], sys.argv[2:]
    if job == "prepare":
        prepare()
    elif job == "pair":
        pair(*rest)
    else:
        {"copies": copies, "score": score}[job](rest)
