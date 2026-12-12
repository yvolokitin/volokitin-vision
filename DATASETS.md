# Источники данных и весов

## Songdo Vision v2

Robert Fonod, Haechan Cho, Hwasoo Yeo, Nikolas Geroliminis (2026). [Songdo Vision: Vehicle Annotations from High-Altitude BeV Drone Imagery in a Smart City, v2](https://doi.org/10.5281/zenodo.21728430). Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Связанная работа авторов — [Advanced computer vision for extracting georeferenced vehicle trajectories from drone imagery](https://doi.org/10.1016/j.trc.2025.105205), Transportation Research Part C, 178, 105205 (2025).

| Файл | Кадры | MD5 по каталогу |
| --- | ---: | --- |
| [train.zip](https://zenodo.org/records/21728430/files/train.zip?download=1) | 4 335 | 521fff93d9a2d0034d1133188cde8fb6 |
| [test.zip](https://zenodo.org/records/21728430/files/test.zip?download=1) | 1 084 | 4a84cebf5accd465e08e01bee6a3524e |

Команда подготовки читает только train.zip после извлечения. Официальное разбиение случайное, исходники взяты из видео. При работе с тестом учитывай сходство ракурсов. Для оценки обобщения нужна независимая съёмка.

Изменения данных при запуске кода

- Берём COCO-рамки car, включая фургоны и лёгкие автомобили по определению авторов. В исходнике id 1, в локальной выборке id 0. Для стартовой модели до обучения используется класс car из COCO.
- Исключаем bus, truck, motorcycle из целевых классов. Их изображения остаются в качестве фона для задачи car.
- Разделяем исходные кадры на train и valid. По умолчанию используем окна 512×512 и шаг 416, последнее окно выравниваем по краю. Берём до 12 окон для каждого обучающего кадра, примерно четверть по возможности отводим под фон. Остальные выбираем по числу новых целых машин. Все пересекающие окно рамки обрезаем по его границам. Кадры сохраняем в JPEG. В valid оставляем все окна.
- При распространении изображений, фрагментов или примеров разметки сохрани авторство, ссылку на источник и лицензию, а также укажи изменения. Приложи эти сведения к распространяемым файлам.

## Модель

[RF-DETR](https://github.com/roboflow/rf-detr) от Roboflow. В проекте используется [rfdetr 1.13.2](https://pypi.org/project/rfdetr/1.13.2/), вариант Small, Apache 2.0. Перед распространением сохрани применимые сведения об авторстве, LICENSE и NOTICE. У других вариантов могут быть иные лицензии.

- [Предобученные варианты](https://rfdetr.roboflow.com/latest/learn/pretrained/)
- [Обучение](https://rfdetr.roboflow.com/latest/learn/train/) и [запуск на нескольких GPU](https://rfdetr.roboflow.com/latest/learn/train/advanced/)
- [Core ML](https://rfdetr.roboflow.com/latest/exports/coreml/), [LiteRT](https://rfdetr.roboflow.com/latest/exports/litert/), [ONNX](https://rfdetr.roboflow.com/latest/exports/onnx/)

В архив проекта не входят чужие веса и датасеты. Лицензию для своего кода выбери отдельно перед публичной публикацией.
