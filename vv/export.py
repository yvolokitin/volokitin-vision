"""Экспорт RF-DETR Small с весами COCO или с собственным checkpoint."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from .paths import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["coreml", "coreml-fp16", "onnx", "litert"], required=True)
    parser.add_argument("--checkpoint", type=Path, help="Например, checkpoint_best_total.pth")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Нет файла {args.checkpoint}")

    from rfdetr import RFDETRSmall

    if args.checkpoint:
        model = RFDETRSmall.from_checkpoint(str(args.checkpoint.resolve()), device="cpu")
    else:
        model = RFDETRSmall(device="cpu")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    out = DATA / "exports" / args.target / stamp
    out.mkdir(parents=True, exist_ok=False)
    options = {"format": args.target}
    if args.target == "coreml-fp16":
        options = dict(format="coreml", coreml_precision="float16", coreml_neural_engine=True)
    result = model.export(output_dir=str(out), batch_size=1, **options)
    print(result)


if __name__ == "__main__":
    main()
