"""Дообучение RF-DETR Small на подготовленных COCO-выборках."""

import argparse
import os
import re
import sys
import time

from .paths import DATA


def _name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Укажите имя из букв A-Z, цифр, '-' и '_', без пути")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=_name, default="pilot")
    parser.add_argument("--run", type=_name, required=True)
    parser.add_argument("--device", choices=["mps", "cuda"], required=True)
    parser.add_argument("--gpus", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4, help="На одну видеокарту")
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--workers", type=int, help="По умолчанию MPS 0, CUDA 2")
    args = parser.parse_args()
    mps = args.device == "mps"
    if args.workers is None:
        args.workers = 0 if mps else 2
    if min(args.epochs, args.batch, args.accum) < 1 or args.workers < 0:
        parser.error("Нужны epochs, batch, accum >= 1 и workers >= 0")

    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    launch_id = os.getenv("TORCHELASTIC_RUN_ID", "")
    if args.gpus > 1 and (mps or sys.platform != "linux"):
        parser.error("Для нескольких GPU этот скрипт поддерживает Linux + CUDA")
    if (world != args.gpus or not 0 <= rank == local_rank < world
            or (world > 1 and launch_id in ("", "none"))):
        parser.error("Для DDP используйте torchrun --standalone --nproc_per_node=N -m vv.train с --gpus N")

    dataset = DATA / "prepared" / args.dataset
    for split in ("train", "valid"):
        labels = dataset / split / "_annotations.coco.json"
        if not labels.is_file():
            parser.error(f"Нет разметки {labels}")

    if mps:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    if mps:
        if not torch.backends.mps.is_available():
            parser.error("PyTorch не видит MPS")
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() < args.gpus:
            parser.error("Проверьте CUDA-сборку PyTorch и число видимых NVIDIA GPU")
        torch.cuda.set_device(local_rank)

    from rfdetr import RFDETRSmall

    out = DATA / "runs" / args.run
    marker = out / ".launch"
    # Только нулевой процесс создаёт каталог и первым загружает стартовые веса.
    if rank == 0:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Путь уже занят {out}. Выберите новый --run")
    else:
        deadline = time.monotonic() + 900
        while not marker.is_file() or marker.read_text(encoding="utf-8") != launch_id:
            if time.monotonic() > deadline:
                parser.error("Истекло время ожидания процесса 0")
            time.sleep(0.25)

    model = RFDETRSmall(device=args.device)
    if rank == 0:
        if world > 1:
            marker.write_text(launch_id, encoding="utf-8")
        print(f"{out} | effective batch = {args.batch * args.accum * world}", flush=True)

    model.train(
        dataset_dir=str(dataset), output_dir=str(out), seed=42,
        device=args.device, devices=args.gpus, amp_dtype=None if mps else "auto",
        resolution=512, multi_scale=False, epochs=args.epochs,
        batch_size=args.batch, grad_accum_steps=args.accum, num_workers=args.workers,
        tensorboard=False, run_test=False,
    )


if __name__ == "__main__":
    main()
