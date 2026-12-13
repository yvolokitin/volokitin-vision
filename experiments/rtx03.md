# VV Pilot 03 · RTX 3090

Используйте Linux x86_64 с драйвером NVIDIA, совместимым с CUDA 12.6, доступом к одной свободной GPU и интернетом. Скрипт рассчитан на Ubuntu 20.04 и CPython 3.12. На Mac проверены код эксперимента, распаковка, контрольные суммы и тесты. Исторический запуск RTX 3090 выполнен на 175 кадрах Songdo. При одном окне за вызов получено 1,56× для Dynamic (201,56 / 128,99 мс), 1,58× для Pilot 02 (203,04 / 128,86 мс) и 1,56× для Peaks (203,34 / 130,57 мс). Ни один вариант не достиг цели 2×. SHA-256 исходного VV-RTX03-results.zip — `d2f536a3af0e8eb4ccacad171a383c9d0af3a161602786c30acbd165fd9dd83a`. Ниже приведены команды для нового прогона.

## Подготовка

Распакуйте архив в новый каталог. Сначала проверьте его контрольную сумму из файла рядом с ZIP, если этот файл перенесён на станцию.

```bash
sha256sum -c VV-Pilot03-RTX.zip.sha256
unzip VV-Pilot03-RTX.zip
cd VV-Pilot03-RTX
sha256sum -c SHA256SUMS
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
export VV_DATA="$PWD/data"
export RF_HOME="$VV_DATA/weights"
python3 tools/rtx03.py prepare
source .venv-rtx/bin/activate
python -m unittest discover -s tests
python -m vv.data03 --index inputs/index1000.json --fetch --workers 4
python3 tools/rtx03.py smoke
```

Можно задать другой абсолютный путь в `VV_DATA` до запуска prepare. При повторном входе в оболочку восстановите те же переменные и активируйте окружение. Нужен системный Python ≥3.8 для загрузчика. Если нет CPython 3.12 с venv, загрузчик установит его локально через проверенный uv. Команда prepare устанавливает в отдельное окружение `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126` и `rfdetr 1.13.2`, скачивает исходный RF-DETR Small COCO и проверяет SHA-256. Системные драйверы и Python остаются без изменений. Предусмотрите около 25 ГБ с учётом временных файлов и кэша пакетов.

`vv.data03` проверяет уже имеющиеся файлы и извлекает только недостающие JPEG из локального `$VV_DATA/songdo-v2/train.zip`, его начала `train.zip.part` или через HTTP Range из train на Zenodo. Для пустого каталога понадобится около 3 ГБ трафика на снимки. Проверяются SHA-256 сжатых данных, CRC-32 и SHA-256 JPEG. При обрыве повторите ту же команду, при нестабильном соединении можно уменьшить число потоков. Без `--fetch` сетевых запросов к датасету нет. Разметка 1000 кадров уже находится в `inputs/manifest.json`. Официальная выборка test не нужна. Smoke использует один заведомо исключённый обучающий кадр селектора Pilot 01.

## Повтор с порогами Mac

```bash
python -m vv.pilot03 --inputs inputs --device cuda --out runs/rtx03 --lock reference/thresholds.json
python -m vv.check03 --inputs inputs --run runs/rtx03 --export
python -m vv.gates03 --inputs inputs --run runs/rtx03
python -m vv.controls03 --inputs inputs --run runs/rtx03
python -m pip freeze > runs/rtx03/packages-linux.txt
```

Откройте `runs/rtx03/dashboard.html` для просмотра всех трёх сравнений. Базовый отчёт `index.html` доступен уже после первой команды. В `summary.csv` находятся итоговые показатели, в `timings.csv` — время каждого измерения, в `replay02.json` — проверка совпадения исходной версии. Точное совпадение всех координат на разных устройствах не гарантируется. Начинайте каждый новый замер в свободном выходном каталоге. Процесс сначала собирает кандидатов для аудита по 1000 кадрам, затем выполняет отдельный прогретый проход по отложенным кадрам для измерения скорости. На время замеров оставьте GPU свободной от других задач.

Для проверки с локальной калибровкой на той же validation запустите отдельно

```bash
python -m vv.pilot03 --inputs inputs --device cuda --out runs/rtx03-local
python -m vv.check03 --inputs inputs --run runs/rtx03-local --export
python -m vv.controls03 --inputs inputs --run runs/rtx03-local
```

Первый режим сохраняет также локальную калибровку в `local_validation.json`. Второй использует её как рабочую. В обоих случаях конфигурация зафиксирована в `experiments/pilot03.json`. Пересчитывать группы не требуется. Для дополнительной проверки на таком же OpenCV используйте `python -m vv.split03 --index inputs/index1000.json --out runs/split-recheck --workers 6`. Межплатформенные различия в OpenCV могут влиять на пограничные совпадения. Основной прогон всегда читает исходный манифест.

В `inputs/baseline02` находятся исходники, версии пакетов Mac, разбиения, веса и результаты предыдущего этапа. `reference` содержит компактные результаты Pilot 03 на MPS. Описание методов находится в [songdo-03.md](songdo-03.md). Команды эксперимента выполняют только инференс. JPEG и веса детектора в архив не входят.

Источник разметки и кадров — [Songdo Vision v2](https://doi.org/10.5281/zenodo.21728430), Robert Fonod, Haechan Cho, Hwasoo Yeo, Nikolas Geroliminis, лицензия [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). В манифесте оставлены рамки car, ограниченные краями изображения. См. [DATASETS.md](../DATASETS.md) для информации об источниках и лицензиях.
