"""Build the offline Edge app from pinned local data and repository inference code."""

from __future__ import annotations

import argparse
import ast
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from tools import field_edge_app as app
from tools.pack_field32 import LIMIT, extract

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SHA = "24e6f95937aec7e9f69d16607e1432faa9e8151aa015c59a62d36cfcdce953c0"
# Keep the application's local import closure. Only inference definitions are
# needed from mixed research scripts, never their dataset or training drivers.
INFERENCE = {
    "tools/pack_field32": "extract",
    "benchmarks/field32_bootstrap": "require",
    "benchmarks/field51": "KEPT prepare",
    "benchmarks/field51_head": "WIDTH features",
    "benchmarks/field_resize": "CORE",
    "benchmarks/field_dev": "VOCAB",
    "benchmarks/field_decoder": "Decoder KINDS MODES results count",
    "benchmarks/field_decoder_data": "adapter_for extract rgb_tensor SIZE WIDTH",
    "benchmarks/field_decoder_bundle": "Candidate",
    "benchmarks/field_decoder_fit": "restore",
    "benchmarks/field_edge": "EdgeDecoder",
    "benchmarks/field_edge_study": "PLAN",
    "benchmarks/field_decoder_tiled": "Adapter predict MAX_BATCH SCORE",
    "src/volokitin_vision/detectors/field/net": "build load_record digest STRIDE conv",
    "src/volokitin_vision/detectors/field/multi": "Wide FORMAT WIDE_FORMAT",
}
PACKAGE = [
    "__init__",
    "registry",
    "images",
    "detectors/__init__",
    "detectors/device",
    "detectors/field/__init__",
    "detectors/field/decode",
    "detectors/rfdetr/classes",
    "models/__init__",
    "models/hires/__init__",
    "inference/__init__",
    "export/__init__",
    "export/files",
    "tiling/__init__",
    "tiling/seams",
]


def inference_source(path, symbols):
    """Keep local functions, classes and constants with their referenced imports."""
    tree = ast.parse(path.read_bytes())
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            definitions[node.targets[0].id] = node
    needed = set(symbols.split())
    pending = list(needed)
    while pending:
        name = pending.pop()
        if name in definitions:
            names = {
                n.id for n in ast.walk(definitions[name]) if isinstance(n, ast.Name)
            }
            pending.extend(names - needed)
            needed.update(names)
    keep = {node for name, node in definitions.items() if name in needed}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "module", None) != "__future__":
                node.names = [n for n in node.names if (n.asname or n.name) in needed]
            if node.names:
                keep.add(node)
    tree.body = [node for node in tree.body if node in keep]
    return (ast.unparse(tree) + "\n").encode()


def sources():
    files = {
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "__main__.py": b"from tools.field_edge_app import main\nmain()\n",
        "tools/__init__.py": b"",
        "tools/field_edge_app.py": (ROOT / "tools/field_edge_app.py").read_bytes(),
        "benchmarks/__init__.py": (ROOT / "benchmarks/__init__.py").read_bytes(),
        "volokitin_vision/detectors/rfdetr/__init__.py": b"",
    }
    for module in PACKAGE:
        key = f"volokitin_vision/{module}.py"
        files[key] = (ROOT / "src" / key).read_bytes()
    for module, names in INFERENCE.items():
        key = module + ".py"
        files[key.removeprefix("src/")] = inference_source(ROOT / key, names)
    return files


def verify_parent(record, reference):
    one, two = (x["state"] for x in (record, reference))
    if (
        record.keys() != reference.keys()
        or any(record[k] != reference[k] for k in record if k != "state")
        or one.keys() != two.keys()
        or any(
            t.dtype != two[k].dtype or not torch.equal(t, two[k])
            for k, t in one.items()
        )
    ):
        raise ValueError("Transport record does not reproduce the Edge parent")


def pinned(path, digest):
    with path.open("rb") as stream:
        raw = stream.read(48 * 2**20 + 1)
    if len(raw) > 48 * 2**20 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unrecognized archive: {path}")
    return ZipFile(BytesIO(raw))


def archive_data(public, edge):
    with pinned(public, PUBLIC_SHA) as z:
        payload = app.verified(z, "weights.bin", app.PAYLOAD_SHA)
    with pinned(edge, app.EDGE_SHA) as z:
        head = app.verified(z, "head.pt", app.HEAD_SHA)
        raw = z.read("parent.pt")
    if hashlib.sha256(raw).hexdigest() != app.PARENT_SHA:
        raise ValueError("Unexpected Edge parent")
    parent = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    verify_parent(extract(payload, "fast", False), parent)
    return {"weights.bin": payload, "head.pt": head}


def build(public, edge, output):
    if output.suffix != ".pyz" or output.exists() or output.is_symlink():
        raise ValueError("Expected a new .pyz")
    files = sources() | archive_data(public, edge)
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for name, content in sorted(files.items()):
            archive.writestr(
                ZipInfo(name), content, compress_type=ZIP_DEFLATED, compresslevel=9
            )
    if out.tell() > LIMIT:
        raise ValueError("Edge app exceeds 15 MiB")
    with output.open("xb") as stream:
        stream.write(out.getbuffer())
    return out.tell(), hashlib.sha256(out.getvalue()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "edge", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(*build(**vars(parser.parse_args())))
