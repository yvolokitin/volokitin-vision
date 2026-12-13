# volokitin-vision

Первая задача — найти автомобили на 4К-кадре с дрона и измерить, сколько теряется при уменьшении всего кадра. Начинаем с RF-DETR Small, предобученного на COCO, и одного класса Songdo `car`. Размер входа сети 512×512. Учимся из предобученных весов. Меняем подготовку данных и способ обработки кадра, архитектуру пока сохраняем.

**Первый результат** — картинка с двумя вариантами предсказаний на исходном кадре и таблица precision, recall, времени. Для этого обучение не требуется.

## Songdo 03 · проверка на независимых сценах

[Результаты и методика](experiments/songdo-03.md) · [Сводка CSV](experiments/songdo-03.csv) · [Конфигурация](experiments/pilot03.json) · [Запуск на RTX 3090](experiments/rtx03.md)

Для повторения нужны файлы Pilot 03 из каталога `$VV_DATA/pilot03` или папки `inputs` в архиве `VV-Pilot03-RTX.zip`. Сначала `vv.data03` сверяет изображения, затем `vv.pilot03` сравнивает сетки и селекторы на одних и тех же кадрах. Отчёт `index.html` открывается без сервера. Там можно переключать методы, смотреть окна и карты селекторов, фильтровать пропуски по причинам и сравнивать кривые Precision–Recall.

## Songdo 02 · динамические окна на M4 Max

[Результаты, контрольные сравнения и воспроизведение](experiments/songdo-02.md) · [Сводка запусков](experiments/songdo-02.csv)

Селектор выбирает 4–8 окон по уменьшенному кадру. На слабой карте шесть более крупных окон покрывают весь кадр. RF-DETR Small использует прежние веса COCO. Селектор также проверяет часть слабых предсказаний. Флаг `--strict` отключает эту проверку и оставляет только исходную уверенность выше 0,25. Экспериментальный `--revisit` разрешает до четырёх дополнительных окон, когда детектор и карта сильно расходятся.

Для одного 4К-кадра без разметки нужны окружение с RF-DETR и обученный селектор. Пример для локального запуска после Songdo 02, из корня проекта.

```bash
export VV_DATA="/Volumes/Development/vision-data"
.venv/bin/python -m vv.infer "$VV_DATA/songdo-v2/train/images/04785.jpg" \
  --selector m4-selector108 --device mps --output "$VV_DATA/comparisons/frame-04785.json"
```

Команда сохраняет координаты окон и рамки `[x1, y1, x2, y2, score]` в пикселях исходного снимка. Нужен свободный путь для JSON. Поддерживаются 3840 × 2160 и 2160 × 3840.

## Пилот 01 · Songdo

Пилот выполнен на 40 исходных кадрах. [Результаты, ограничения и команды](experiments/songdo-01.md). В комплекте с кодом есть отдельный отчёт. В нём можно выбрать кадр, режим детекции и порог уверенности, проверить отдельные пропуски и показать границы окон.

Для подготовки достаточно начала архива и оригинальной разметки из комплекта. Ниже пример для распакованного комплекта с рабочим каталогом в папке этого README. Сначала установи зависимости из раздела 1.

```bash
export VV_DATA="/Volumes/Development/vision-data"
python -m vv.pilot --tile 1024 --annotations ../coco_annotations.json --fetch-prefix
python -m vv.compare --dataset pilot1024 --device mps --limit 0 --run first-1024 --seams
```

Если есть train.zip.part от прерванной загрузки, код проверит первые 119 812 287 байт и прочитает их без изменения исходника. При отсутствии архива ключ --fetch-prefix запрашивает только этот диапазон. При повторном запуске достаточно проверенных JPEG и локальной разметки. Нужны первые 40 JPEG по расположению в ZIP. Команда vv.prepare --limit 40 из полного сценария выбирает другие кадры по имени.

Для автоматического повтора всех экспериментов используй инструкцию в корне комплекта. Ниже сохранён полный сценарий работы с train.zip, включая обучение самого детектора.

## 1. Mac с Apple Silicon

Нужны Git, curl и Python 3.12 arm64. Команды рассчитаны на Terminal и архив в Downloads. Если проект уже клонирован через Git, начни с создания окружения в корне проекта.

```bash
mkdir -p "$HOME/repos"
ditto -x -k "$HOME/Downloads/volokitin-vision.zip" "$HOME/repos"
cd "$HOME/repos/volokitin-vision"
git init -b main
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Эти тесты работают на CPU, сами создают изображения и временный архив. Все следующие команды выполняй из корня проекта в активированном окружении. Для переноса данных на внешний SSD можно заранее задать `export VV_DATA="/Volumes/SSD/vision-data"` и повторять при открытии Terminal. Далее примеры для стандартного пути.

```bash
export VV_DATA="$HOME/vision-data"
python -m vv.download --limit 40
python -m vv.prepare --limit 40 --dataset pilot --budget 12
open "$VV_DATA/prepared/pilot/preview-train.jpg"
```

Скачивается весь train.zip, примерно 12,9 ГБ. Ключ `--limit` ограничивает распаковку JPEG. Полный JSON нужен и при частичной распаковке. Для пилота заложи место под окружение, ZIP, кадры, окна и модели. Если ZIP уже есть, просто положи его в `$VV_DATA/songdo-v2/train.zip` и запусти загрузчик. При обрыве, включая curl 18, загрузчик автоматически продолжит с размера файла .part. Максимум 25 запусков curl, остановка после пяти неудач подряд без прогресса. После остановки можно повторить команду. Проверка MD5 обязательна перед распаковкой. Если сервер не принял продолжение скачивания, перенеси файл .part в другое место и повтори. При повторном запуске без лимита извлекутся остальные кадры. Обе команды с лимитом должны обращаться к одному числу кадров либо извлеки больше, чем используешь.

Проверь, что рамки охватывают все видимые автомобили. Видимые фрагменты на границе тоже размечены, в том числе очень маленькие. Если они дают шум, сравни это правило с другой обработкой краёв в отдельном эксперименте. Файлы `preview-*.jpg` показывают первые четыре окна. В `manifest.json` лежат границы окон, исходные рамки, статистика и состав разбиения.

### Первое измерение без обучения

```bash
python -m pip install -r requirements-train.txt
python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
python -m vv.compare --dataset pilot --device mps --limit 3 --run before
open "$VV_DATA/comparisons/before/preview.jpg"
```

Ожидаем arm64 и True. При первом запуске RF-DETR скачает стартовые веса. Если MPS недоступен, для сравнения годится `--device cpu` с другим именем запуска. Включено разрешение отката неподдерживаемых MPS-операций на CPU. Это может влиять на скорость.

В `comparisons/before/report.json` смотри `summary` и предсказания `xyxy_score` в пикселях исходного кадра. Для каждого оригинала режим whole делает один вызов, grid — все окна. У grid применяется NMS по классу car с IoU 0,5. При подсчёте метрик у каждого объекта максимум одно совпадение при IoU ≥ 0,5. Порог уверенности по умолчанию 0,25. Среднее время измеряется после прогрева и включает нарезку, последовательные вызовы predict и слияние. Чтение исходных JPEG, оценка и запись файлов исключены. Это диагностическое сравнение без батчинга. Оно не вычисляет COCO mAP. По трём кадрам решение о качестве не принимай.

### Необязательная проверка обучения на Mac

```bash
python -m vv.train --dataset pilot --device mps --run mac-smoke --epochs 2 --batch 2 --workers 0
```

Этот запуск проверяет, что проходит цикл обучения и сохраняется checkpoint. При нехватке памяти уменьши batch до 1. Если на MPS встретится неподдерживаемая операция, перенеси эту проверку на CUDA. Для повторов всегда выбирай новые имена `--run` и `--dataset` при создании наборов.

## 2. Что положить в Git

| В проекте | Внешнее хранилище VV_DATA |
| --- | --- |
| vv/ — загрузка, подготовка, обучение, сравнение, экспорт | songdo-v2/ — оригиналы, архивы, разметка |
| tools/ — оценка геометрии окон | prepared/ — подготовленные COCO и манифесты |
| tests/, requirements*.txt, DATASETS.md | weights/ — кэш RF-DETR, если не переопределён RF_HOME или ROBOFLOW_HOME |
| experiments/ — CSV сцен, команды, параметры, SHA, сводные метрики | runs/, comparisons/, exports/, scenes/ — полные отчёты, картинки и модели |

Клонировать исходники Roboflow для этого проекта не нужно. Нужная версия установится из PyPI. При изменении архитектуры создай отдельный форк [rf-detr](https://github.com/roboflow/rf-detr) и привяжи зависимость к конкретному commit. Не добавляй токены, .venv, картинки, архивы и веса в коммит. Не публикуй дамп окружения без проверки приватных URL.

Сначала создай пустой приватный репозиторий у выбранного Git-хостинга. Ниже пример для GitHub. Замени YOUR_LOGIN своим логином.

```bash
git add .gitignore .gitattributes README.md DATASETS.md requirements*.txt vv tests tools experiments
git status --short
git commit -m "Start aerial car detection experiments with RF-DETR Small"
git remote add origin https://github.com/YOUR_LOGIN/volokitin-vision.git
git push -u origin main
```

На другой машине клонируй только собственный репозиторий и используй такую же версию кода. Окружение создай заново. Большой ZIP можно один раз скопировать через SSD или локальную сеть, затем запустить тот же загрузчик. Для переноса модели на Mac достаточно файла checkpoint, сведений об эксперименте и совпадающей версии проекта.

## 3. NVIDIA

**Одна карта на Windows**. Пример для PowerShell. Если каталог уже клонирован, перейди в него. Активация окружения нужна один раз на сессию. При ограничениях PowerShell используй путь `.\.venv\Scripts\python.exe` вместо python.

```powershell
git clone https://github.com/YOUR_LOGIN/volokitin-vision.git C:\repos\volokitin-vision
Set-Location C:\repos\volokitin-vision
$env:VV_DATA = 'C:\vision-data'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
nvidia-smi
```

**Linux или WSL2 для нескольких карт**. Выбери один рабочий каталог. Для WSL используй файловую систему Linux под большим числом мелких JPEG. В WSL сначала проверь, что нужные устройства видны из Linux. Пример ниже подходит и для обычного Linux.

```bash
mkdir -p ~/repos
git clone https://github.com/YOUR_LOGIN/volokitin-vision.git ~/repos/volokitin-vision
cd ~/repos/volokitin-vision
export VV_DATA="$HOME/vision-data"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
nvidia-smi
```

**Обе системы**. Сначала установи PyTorch и torchvision с CUDA в созданное окружение командой из [официального селектора](https://pytorch.org/get-started/locally/) с учётом ОС и версии драйвера. Затем выполни команды ниже. Убедись, что список содержит ожидаемые GPU.

```bash
python -m pip install -r requirements-train.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available()"
python -m unittest discover -s tests -v
python -m vv.download --limit 40
python -m vv.prepare --limit 40 --dataset pilot --budget 12
python -m vv.compare --dataset pilot --device cuda --limit 3 --run cuda-before
python -m vv.train --dataset pilot --device cuda --run cuda-smoke --epochs 2 --batch 4 --workers 0
```

### Содержательный пилот на 400 исходных кадрах

Первые 40 кадров годятся для проверки кода. По умолчанию пилот делится случайно по исходным кадрам с seed 42. Один оригинал всегда попадает только в одну часть. Соседние кадры могут показывать один и тот же перекрёсток. Для сравнения экспериментов сгруппируй ракурсы **до** подготовки окон.

```bash
python -m vv.download --limit 400
python -m vv.scenes --name s400 --limit 400
```

Открой листы из `VV_DATA/scenes/s400/`. Скопируй `groups.csv` в `experiments/s400.csv`. Оставь заголовок `image_id,scene`, заполни колонку scene по миниатюрам. У похожих ракурсов одной локации должно быть одно значение, например intersection_A. Используй идентификаторы из файла. Индекс JPEG сам по себе не доказывает принадлежность к вылету. Если ракурс один, расширь выборку. Нужно минимум две группы, желательно значительно больше. Скрипт отложит около 20% **групп** в valid. Проверь пропорции кадров и машин. Зафиксируй этот CSV, seed, версию данных и SHA в Git.

```bash
python -m vv.prepare --limit 400 --groups experiments/s400.csv --budget 12 --dataset s400
python -m vv.compare --dataset s400 --device cuda --limit 0 --run s400-before
python -m vv.train --dataset s400 --device cuda --run s400-k12 --epochs 20 --batch 4 --accum 4 --workers 2
```

Для сравнения с полной сеткой создай отдельный набор той же командой prepare с `--budget 0 --dataset s400-full`. Место на диске и время сначала оцени по пилоту. Одинаковое количество эпох для разных размеров наборов даёт разное число шагов. Для честного вывода фиксируй и число обновлений, и затраченное время.

#### После обучения

Linux или Mac, при необходимости подставь путь к перенесённому checkpoint и `--device mps`. Для сравнения скорости до и после бери одно устройство.

```bash
CKPT="$VV_DATA/runs/s400-k12/checkpoint_best_total.pth"
python -m vv.compare --dataset s400 --device cuda --limit 0 --run s400-after --checkpoint "$CKPT"
```

PowerShell

```powershell
$ckpt = Join-Path $env:VV_DATA 'runs\s400-k12\checkpoint_best_total.pth'
python -m vv.compare --dataset s400 --device cuda --limit 0 --run s400-after --checkpoint $ckpt
```

Сравни `summary` и визуально проверь случаи пропусков. Стартовый COCO и Songdo по-разному трактуют часть фургонов. Для вывода о модели сравнивай точность при одинаковой полноте или полноту при одинаковой точности, подбирая порог на valid. Метрики тренера на отдельных окнах могут отличаться от результата на полном кадре.

#### Несколько GPU на одном Linux-хосте

Вместо одиночной тренировки можно выполнить **одну** из команд. Для примеров предполагаются одинаковые карты 3090 с указанными индексами. Проверь `nvidia-smi -L` и выбери свои индексы. Сначала сделай пробный запуск на 1 эпоху с другим именем.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m vv.train --dataset s400 --device cuda --gpus 2 --run s400-ddp2 --batch 4 --accum 2 --epochs 20
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 -m vv.train --dataset s400 --device cuda --gpus 4 --run s400-ddp4 --batch 4 --accum 1 --epochs 20
```

Номинальный общий batch = batch на карту × число карт × накопление градиента. Здесь получается 16. DDP хранит отдельную копию модели на каждой карте. Для первых независимых экспериментов часто удобнее запустить разные настройки на разных GPU с разными именами. A6000 можно использовать отдельно для большего физического batch. Реальную пропускную способность измерь. При OOM уменьши batch и увеличь accum.

## 4. Экспорт

Проверь экспорт базовой модели заранее. Экспортированная сеть принимает одно входное изображение. Нарезка, предобработка, сдвиг координат и слияние боксов остаются в вызывающем коде. Для каждого формата заведи отдельное окружение. Эти команды рассчитаны на запуск из корня репозитория.

```bash
python3.12 -m venv .venv-coreml
.venv-coreml/bin/python -m pip install "rfdetr[coreml]==1.13.2"
.venv-coreml/bin/python -m vv.export --target coreml
```

Для своего checkpoint на Mac добавь `--checkpoint "$CKPT"` с реальным путём. Для проверки FP16 под Neural Engine есть `--target coreml-fp16`. Сравни результаты с FP32 на одних и тех же окнах и замерь на целевом устройстве.

```bash
python3.12 -m venv .venv-litert
.venv-litert/bin/python -m pip install "rfdetr[litert]==1.13.2"
.venv-litert/bin/python -m vv.export --target litert
```

Прямой экспорт LiteRT даёт .tflite для CPU XNNPACK. Ускорение GPU на телефоне требует отдельной работы. Для ONNX используй extra `onnx` и `--target onnx`. Выходной каталог — `VV_DATA/exports/<формат>/<время>`.

## 5. Следующий исследовательский шаг

1. Посчитай, сколько объектов вообще можно полностью захватить при данном лимите окон. Утилита использует все аннотации из train.zip, даже при частичной распаковке. Масштаб обзора в ней соответствует пропорциональному уменьшению длинной стороны до 512. Это геометрическая оценка при известных координатах.
2. Зафиксируй детектор. Для каждого окна train получи из разметки двоичную метку присутствия или число центров машин. Обучи небольшую сеть по уменьшенному кадру выдавать карту вероятностей. Для выбора окон важна высокая полнота. Не подавай координаты разметки в модель на инференсе.
3. На исходных кадрах valid сравни whole, grid и выбор 4, 8, 12, 16 окон по карте с тем же детектором. Считай долю объектов, покрытых окнами, затем итоговые precision, recall, AP, время с обзором и склейкой, пиковую память. Разбивай по размеру машин. При плотной сцене допускай полную сетку.
4. Пример критерия для исследования — потерять максимум 2 п.п. полноты относительно полной сетки при сравнимой точности и сократить время вдвое. Это цель, которую предстоит проверить. После выбора параметров проведи отдельное финальное испытание на test и на съёмке из другого места.

```bash
python tools/coco_crop_audit.py "$VV_DATA/songdo-v2/train/coco_annotations.json" --category car --input 512 --tiles 512 768 1024 --overlap .1875 --budget 12
```

Пилот 01 добавил обучаемый селектор, сравнение с полной сеткой, фильтрацию дублей и дополнительную проверку на кадрах, исключённых из обучения селектора. Официальный test, COCO AP и пиковая память пока не оценены. При переходе к другой съёмке проверь устойчивость селектора и отдельно измерь скорость на целевом устройстве.
