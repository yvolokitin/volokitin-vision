import os
from pathlib import Path

DATA = Path(os.environ.get("VV_DATA") or (Path.home() / "vision-data")).expanduser().resolve()
# Эта переменная влияет только на дочерний Python-процесс и учитывает внешние настройки.
if not os.environ.get("RF_HOME") and not os.environ.get("ROBOFLOW_HOME"):
    os.environ["RF_HOME"] = str(DATA / "weights")
