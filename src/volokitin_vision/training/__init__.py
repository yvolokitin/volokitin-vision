"""Validate splits and publish a complete training run from a trainable adapter."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..datasets import load_dataset


@dataclass
class Run:
    checkpoint: Path
    report: Path
    model: object


def fine_tune(adapter, dataset, epochs, output_dir, *, batch_size=2, tile_size=1024, overlap=192,
              lr=None, seed=42, input_size=None, min_side=1.0, min_visibility=0.25, require_groups=False):
    """Run adapter.fit on validated full frames in a private staging directory.

    The adapter owns preprocessing, optimization and the format of model.pt.
    It returns an independent trained adapter, configuration and report fields.
    The public directory only appears when all outputs are ready.
    """
    from ..models.hires import Model

    if not callable(getattr(adapter, "fit", None)):
        raise ValueError("This detector does not support training. Select a trainable adapter.")
    if lr is None:
        lr = getattr(adapter, "default_lr", 0.0001)
    if (any(type(n) is not int or n < 1 for n in (epochs, batch_size))
            or type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0):
        raise ValueError("epochs and batch_size must be positive integers, lr must be finite and positive")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    settings = dict(epochs=epochs, batch_size=batch_size, tile_size=tile_size, overlap=overlap,
                    lr=lr, seed=seed, input_size=input_size, min_side=min_side,
                    min_visibility=min_visibility, require_groups=require_groups)
    out = Path(output_dir).expanduser().absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Expected a new training directory: {out}")
    data = load_dataset(dataset, require_groups=require_groups,
                        allow_crowd=getattr(adapter, "supports_crowd", False))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        trained, metadata, history = adapter.fit(data, stage, settings)
        if tuple(trained.categories) != data.categories:
            raise ValueError("Trained adapter categories differ from the dataset")
        checkpoint = stage / "model.pt"
        if checkpoint.is_symlink() or not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise ValueError("Training adapter must save a standalone model.pt")
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # The private directory is published atomically below. No hard link
        # is required for either file, even on filesystems such as exFAT.
        report = {**metadata, **history, "checkpoint_sha256": digest}
        for name, body in (("config.json", metadata), ("report.json", report)):
            with (stage / name).open("x", encoding="utf-8") as stream:
                json.dump(body, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
        model = Model(trained)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Expected a new training directory: {out}")
        stage.rename(out)
    return Run(out / "model.pt", out / "report.json", model)
