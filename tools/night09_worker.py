"""Entrypoint extracted from the private kit. No installation or inherited PYTHONPATH."""
from pathlib import Path
import json
import os
import platform
import runpy
import sys

ROOT = Path(__file__).resolve().parent


def probe(device):
    import torch
    import torchvision
    import numpy
    import PIL
    import rfdetr
    import torch_linear_assignment as solver
    import volokitin_vision
    from importlib.metadata import version

    if not Path(volokitin_vision.__file__).is_relative_to(ROOT / "src"):
        raise RuntimeError("Unexpected VV installation")
    if not Path(solver.__file__).is_relative_to(ROOT / "vendor"):
        raise RuntimeError("Unexpected solver installation")
    if version("rfdetr") != "1.13.2":
        raise RuntimeError("Use the existing rfdetr==1.13.2 environment")
    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected exactly one visible CUDA device per worker")
    torch.set_num_threads(2)
    # Check the solver actually runs, including the CUDA kernel on the target.
    cost = torch.ones((2, 300, 3), device=device)
    cost[:, 7, 2] = cost[:, 103, 0] = cost[:, 290, 1] = 0
    hits = solver.batch_linear_assignment(cost).cpu()
    if (hits >= 0).sum().item() != 6 or hits[:, [7, 103, 290]].tolist() != [[2, 0, 1]] * 2:
        raise RuntimeError("Linear assignment self-test failed")
    out = dict(device=device, python=platform.python_version(), system=platform.system(),
               packages={name: version(name) for name in
                         ("torch", "torchvision", "Pillow", "numpy", "rfdetr", "torch-hungarian")},
               assignment=True)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        out.update(gpu=props.name, bytes=props.total_memory, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version())
    print(json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "vendor")]
    task = sys.argv.pop(1)
    if task == "probe":
        probe(sys.argv[1])
    elif task in {"detail09", "reference09", "transfer09"}:
        runpy.run_module(f"benchmarks.{task}", run_name="__main__", alter_sys=True)
    else:
        raise ValueError("Unexpected task")
