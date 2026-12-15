"""One fixed input side per run, with unchanged VV Field weights and decoder."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import field_decoder as architecture
from . import field_decoder_bundle as bundle
from . import field_decoder_data as data
from . import field_decoder_score as score
from .field32_bootstrap import require
from .field_decoder_study import PARENT
from .field_edge import EdgeDecoder

PLAN = "db7baf6f4a8aee69eb25c943351bb29cb7e29182bf2bd28299b5fe8ab218c087"
SIDES = (512, 640, 768, 896, 1024)


def pick(metrics):
    return min(metrics, key=lambda s: (-metrics[s]["AP"], s))


def qualifies(candidate, baseline, part):
    gain = candidate["AP"] - baseline["AP"]
    return gain >= 0.2 and (
        part == "dev" or candidate["AP_S"] - baseline["AP_S"] >= -0.2
    )


@torch.inference_mode()
def stream(model, frames, images, side, batch):
    passes = 0

    def track(module, ins, out):
        nonlocal passes
        passes += len(ins[0])

    hook = model.parent.net.stem.register_forward_hook(track)
    try:
        for i in range(0, len(frames), batch):
            keys = frames[i : i + batch]
            sizes = [(w, h) for _, w, h in keys]
            inputs = []
            for k, w, h in keys:
                with Image.open(images / f"{k:012d}.jpg") as frame:
                    require(frame.size == (w, h), "Mismatched COCO dimensions")
                    inputs.append(data.rgb_tensor(frame.convert("RGB"), side))
            rows, visual = data.extract(model.parent, sizes, inputs, side)
            require(passes == i + len(keys), "Unexpected forward image count")
            q = torch.from_numpy(rows)
            raw = model.head(q, torch.from_numpy(visual).float())
            boxes = architecture.results(q, raw, sizes, model.mode)
            for (k, _, _), d in zip(keys, boxes, strict=True):
                yield k, d
        require(passes == len(frames), "Missing images")
    finally:
        hook.remove()


def run(args):
    out = args.work
    require(sha(out / "plan.txt") == PLAN, "Expected resolution plan")
    digest = sha(args.checkpoint)
    model = bundle.load(args.checkpoint, args.device)
    require(
        isinstance(model.head, EdgeDecoder)
        and model.head.rule == "mean"
        and model.mode == "joint"
        and model.parent.weights_sha256 == PARENT,
        "Expected fixed edge decoder",
    )
    chosen = None
    for part in ("dev", "reserve", "val2017"):
        ds, _ = score._dataset(args.root, part)
        frames = [(k, ds.gt.imgs[k]["width"], ds.gt.imgs[k]["height"]) for k in ds.ids]
        images = args.train if part != "val2017" else args.root / "val2017"
        batch = 8 if part != "val2017" else 1
        sides = (
            SIDES
            if part == "dev"
            else (640, chosen)
            if part == "reserve"
            else (chosen,)
        )
        results = {}
        for side in sides:
            info = {
                "parent_sha256": PARENT,
                "checkpoint_sha256": digest,
                "parameters": model.params,
                "input_side": side,
                "batch": batch,
                "plan_sha256": PLAN,
                "device": args.device,
                "forward_images": len(frames),
            }
            report = score.evaluate(
                args.root,
                part,
                stream(model, frames, images, side, batch),
                out / part / str(side),
                info,
            )
            require(sha(args.checkpoint) == digest, "Changed archive")
            results[side] = report["metrics"]
            print(part, side, results[side], flush=True)
        if part == "val2017":
            return
        if part == "dev":
            chosen = pick(results)
        passed = qualifies(results[chosen], results[640], part)
        write_json(
            out / (part + ".json"),
            {
                "winner": chosen,
                "eligible": passed,
                "metrics": results,
                "plan": PLAN,
                "checkpoint": digest,
            },
        )
        print(chosen, passed, flush=True)
        if not passed:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "root", "train", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    torch.set_num_threads(3)
    run(parser.parse_args())
