"""Single-device supervised fine-tuning on traceable COCO tiles."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
import math
import platform

from ..datasets import load_dataset, prepare
from ..detectors.rfdetr import sha256
from ..export import write_json


@dataclass
class Run:
    checkpoint: Path
    report: Path
    model: object


def fine_tune(adapter, dataset, epochs, output_dir, *, batch_size=2, tile_size=1024, overlap=192,
              lr=0.0001, seed=42):
    """Fit decoder and heads, preserve the original model and save a standalone snapshot."""
    from ..models.hires import VVHiResSmall
    from ..detectors.rfdetr.fit import fit

    if any(type(n) is not int or n < 1 for n in (epochs, batch_size)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs and batch_size must be positive integers, lr must be finite and positive")
    data = load_dataset(dataset)
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    prepared = prepare(data, out / "tiles", tile_size=tile_size, overlap=overlap)
    settings = dict(epochs=epochs, batch_size=batch_size, tile_size=tile_size, overlap=overlap,
                    lr=lr, seed=seed, input_size=512, optimizer="AdamW", weight_decay=0.0001,
                    backbone="frozen", classification="new", device=adapter.device)
    metadata = dict(format="vv-hires/1", backend=adapter.backend, rfdetr=adapter.version,
                    python=platform.python_version(), torch=version("torch"), torchvision=version("torchvision"),
                    base_sha256=adapter.weights_sha256, manifest_sha256=sha256(prepared / "manifest.json"),
                    categories=[asdict(c) for c in data.categories], settings=settings)
    write_json(out / "config.json", metadata)
    checkpoint = out / "model.pt"
    trained, history = fit(adapter, prepared / "train", data.categories, metadata, checkpoint)
    model = VVHiResSmall._from_adapter(trained)
    report = out / "report.json"
    write_json(report, {**metadata, **history, "checkpoint_sha256": trained.weights_sha256})
    return Run(checkpoint, report, model)
