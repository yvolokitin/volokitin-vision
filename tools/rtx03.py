"""Подготовить окружение Pilot 03 или проверить CUDA на одном обучающем кадре."""
# The launcher runs on Ubuntu 20.04's Python 3.8. Third-party imports run only in the 3.12 venv.
import argparse
import hashlib
from http.client import HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-rtx"
PYTHON = ENV / "bin/python"
DATA = Path(os.environ.get("VV_DATA") or ROOT / "data").expanduser().resolve()
WEIGHTS = DATA / "weights/rf-detr-small.pth"
WEIGHT_URL = "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth"
WEIGHT_SHA = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"
UV_URL = ("https://files.pythonhosted.org/packages/3c/02/3b4eb5ec9e7fa1dc7d195a09e46dbc828ba671f728d7fe257ae6ec77c7b5/"
          "uv-0.13.15-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
UV_SHA = "58264a947daa2a6da71cd7d63542c0cb3369e70aec905fa13d936d7c67c93b28"


def verify(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Нет обычного файла {path}")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"Не совпала SHA-256 файла {path}")


def prepare_weights():
    if WEIGHTS.parent.is_symlink() or WEIGHTS.is_symlink():
        raise ValueError("Недопустимая ссылка в пути к весам")
    if not WEIGHTS.exists():
        print("Загрузка RF-DETR Small COCO", flush=True)
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
            work = Path(tmp) / WEIGHTS.name
            with urlopen(WEIGHT_URL, timeout=120) as response, work.open("xb") as file:
                shutil.copyfileobj(response, file, length=1024 ** 2)
            verify(work, WEIGHT_SHA)
            os.link(work, WEIGHTS)  # Atomic, never overwrite a concurrent download.
    verify(WEIGHTS, WEIGHT_SHA)
    print(f"RF-DETR Small, SHA-256 OK — {WEIGHTS}")


def bootstrap(env):
    """Use a suitable existing Python or install a private runtime via a verified uv binary."""
    for exe in dict.fromkeys((sys.executable, shutil.which("python3.12"))):
        check = "import sys, venv, ensurepip; sys.exit(sys.version_info[:2] != (3, 12))"
        if exe and not subprocess.run([exe, "-I", "-B", "-c", check], env=env,
                                      stderr=subprocess.DEVNULL).returncode:
            return exe
    store = ENV / "runtime"
    python = store / "cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
    if store.is_symlink():
        raise ValueError(f"Недопустимая ссылка {store}")
    if not python.is_file():
        print("Подготовка локального CPython 3.12.16 через uv 0.13.15", flush=True)
        with urlopen(UV_URL, timeout=120) as response:
            data = response.read(20_000_000)
        if hashlib.sha256(data).hexdigest() != UV_SHA:
            raise ValueError("Не совпала SHA-256 uv")
        with tempfile.TemporaryDirectory(dir=ENV) as tmp, ZipFile(BytesIO(data)) as archive:
            uv = Path(tmp) / "uv"
            uv.write_bytes(archive.read("uv-0.13.15.data/scripts/uv"))
            uv.chmod(0o700)
            subprocess.run([str(uv), "--no-config", "python", "install", "--no-bin", "3.12.16"],
                           env=dict(env, UV_PYTHON_INSTALL_DIR=str(store), UV_CACHE_DIR=tmp), check=True)
    if not python.is_file() or store not in python.resolve().parents:
        raise ValueError(f"Не найден локальный CPython 3.12 в {store}")
    return str(python)


def environment():
    env = dict(os.environ, VV_DATA=str(DATA), RF_HOME=str(WEIGHTS.parent),
               PIP_CONFIG_FILE=os.devnull, MPLCONFIGDIR=str(ENV / "matplotlib"))
    for name in ("PYTHONHOME", "PYTHONPATH", "ROBOFLOW_HOME", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    return env


def prepare():
    env = dict(environment(), CUDA_VISIBLE_DEVICES="")
    if not PYTHON.is_file():
        exe = bootstrap(env)
        subprocess.run([exe, "-I", "-B", "-m", "venv", str(ENV)], env=env, check=True)

    def call(*args):
        subprocess.run([str(PYTHON), "-I", "-B", *args], env=env, cwd=ROOT, check=True)

    call("-c", "import pathlib, sys; sys.exit(sys.version_info[:2] != (3, 12) or "
         "pathlib.Path(sys.prefix).resolve() != pathlib.Path('.venv-rtx').resolve())")
    pip = ("-m", "pip", "--isolated", "--require-virtualenv", "--cache-dir", str(ENV / "cache"),
           "--disable-pip-version-check")
    call(*pip, "install", "--only-binary=:all:", "pip==26.3.1")
    call(*pip, "install", "--only-binary=:all:", "-r", "requirements-rtx03.txt")
    call(*pip, "check")
    call("-c", "import torch, torchvision; from rfdetr import RFDETRSmall; "
         "print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'CUDA', torch.version.cuda); "
         "raise SystemExit(torch.version.cuda != '12.6')")
    prepare_weights()
    print("Окружение готово. Для активации из корня проекта в bash выполните")
    print("source .venv-rtx/bin/activate")
    print("export VV_DATA=" + shlex.quote(str(DATA)))
    print('export RF_HOME="$VV_DATA/weights"')


def smoke():
    # Pilot 01 training frame, excluded from Pilot 03 evaluation. No annotations needed.
    name = "01204.jpg"
    index = json.loads((ROOT / "vv/songdo40.json").read_bytes())
    row, = [r for r in index if r["file"] == name]
    photo = DATA / "songdo-v2/train/images" / name
    verify(photo, row["jpeg_sha256"])
    verify(WEIGHTS, WEIGHT_SHA)
    os.environ["RF_HOME"] = str(WEIGHTS.parent)
    os.environ["VV_DATA"] = str(DATA)
    sys.path.insert(0, str(ROOT))
    import torch
    from PIL import Image
    from vv.compare import predict
    from vv.prepare import windows
    from vv.seams import filter_seams
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Проверьте драйвер, nvidia-smi и CUDA_VISIBLE_DEVICES.")
    print("CUDA", torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
    from rfdetr import RFDETRSmall
    model = RFDETRSmall(device="cuda")
    with Image.open(photo) as image:
        rgb = image.convert("RGB")
    grid = windows(*rgb.size, 1024, 832)
    preds, calls = predict(model, rgb, 3, .25, 1024, 832, origins=grid)
    preds = filter_seams(preds, grid, 1024, *rgb.size)
    torch.cuda.synchronize()
    if calls != 15 or not len(preds):
        raise RuntimeError(f"Неожиданный результат для {name} — окон {calls}, машин {len(preds)}")
    print(f"Smoke OK — {name}, окон {calls}, найдено машин {len(preds)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke"))
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("Нужен Linux x86_64 с Python 3.8 или новее")
    marker = ENV / ".vv-rtx03"
    if ENV.is_symlink() or marker.is_symlink():
        parser.error(f"Недопустимая ссылка в {ENV}")
    if args.action == "prepare":
        ENV.mkdir(exist_ok=True)
        if not marker.exists() and not any(ENV.iterdir()):
            marker.touch(exist_ok=False)
    if not marker.is_file():
        parser.error(f"Не найдено окружение Pilot 03 в {ENV}. Для prepare нужен свободный путь.")
    if args.action == "prepare":
        prepare()
    elif not PYTHON.is_file():
        parser.error("Сначала выполните prepare")
    elif Path(sys.prefix).resolve() != ENV or not sys.flags.isolated:
        if os.environ.get("_VV_RTX03_SMOKE"):
            parser.error("Не удалось запустить Python из .venv-rtx")
        os.execve(str(PYTHON), [str(PYTHON), "-I", "-B", str(Path(__file__).resolve()), "smoke"],
                  dict(environment(), _VV_RTX03_SMOKE="1"))
    else:
        smoke()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, HTTPException, BadZipFile) as exc:
        sys.exit(f"Остановлено. {exc}")
