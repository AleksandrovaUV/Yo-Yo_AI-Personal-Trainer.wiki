## In this section, I explore a variety of datasets suitable for my initial task as well as modify and cerate my own method of data annotatioin.

Datasets under examination:

* [Yoga_Poses-Dataset GitHub via Landmarks](https://github.com/Manoj-2702/Yoga_Poses-Dataset)
* [Yoga Vid Collected Kaggle](https://www.kaggle.com/datasets/pulaksarmah/yoga-videos)
* [Yoga-82 Kaggle not Annotated](https://www.kaggle.com/datasets/akashrayhan/yoga-82/data)
* [Yoga_Poses_Annotations Kaggle Annotated.txt](https://www.kaggle.com/datasets/aristotle609/yoga-poses-annotations/data)

Target poses:

* Mountain pose
* Tree pose
* Downward-facing dog
* Upward-facing dog
* Cat pose

Personal Dataset: Link

# Метод полуавтоматической разметки данных для Human Pose Estimation с использованием предварительного предсказания модели и итеративной коррекции ошибок

## Суть метода

> 1. Полуавтоматическая разметка датасета с помощью MdeiaPipe или MoveNet
> 2. Итеративная коррекция качества результата с проверкой аномалий, выбросов и подозрительных точек при помощи системы правил

Добавить:

* Мануальная редакция разметки

## Важность разметки для HPE

## Проблема разметки данных

## Существующие методы аннотации изображений и их проблемы

Утилита | Strengths | Weaknesses | Opportunities | Threats
-- | -- | -- | -- | --
CVAT | Профессиональный интерфейс, поддержка keypoints, коллаборация, автоматизация | Требует установки или сервера, ограниченный набор инструментов для бесплатного пользования (ограниченное число проектов, объем памяти) | Использование в больших промышленных проектах, интеграция с ML‑пайплайнами | Конкуренция с Label Studio, высокая сложность может отпугнуть
Label Studio | Гибкость, настраиваемые шаблоны, поддержка keypoints, интеграция с Python | Требует настройки, интерфейс неудобен для больших датасетов | Использование в научных проектах, кастомные пайплайны | Может уступить CVAT в удобстве для HPE
VGG Image Annotator (VIA) | Лёгкий, офлайн, без установки, простой интерфейс | Ограниченная функциональность, слабая поддержка больших датасетов | Быстрая разметка, обучение студентов | Устаревает, конкуренты предлагают больше возможностей
COCO Annotator | Полная совместимость с COCO, удобен для keypoints, веб‑интерфейс | Требует Docker, не самый интуитивный интерфейс | Создание COCO‑совместимых датасетов, научные проекты | Менее универсален
MakeSense.ai | Очень простой, работает в браузере, не требует установки | Ограниченные функции, нет продвинутой автоматизации | Быстрая разметка, обучение, маленькие проекты | Ненадежный, не подходит для больших датасетов
LabelMe | Офлайн, простой, поддерживает точки | Устаревший интерфейс, мало форматов экспорта | Академические проекты, офлайн‑разметка | Уступает современным инструментам, слабая поддержка


# Работа с текущим датасетом

План работы:

1. Подобрать материалы по соответствующим позам;
2. Проработать материал (исключить несоответствующие позиции, разделить набор на соответствующие директории, разделить на тестовые и тренировочные данные);
3. Аннотировать данные.

## Соответствующие ресурсы по теме

### Статьи и исследования

* [The Progress of Human Pose Estimation: A Survey and Taxonomy of Models Applied in 2D Human Pose Estimation](https://ieeexplore.ieee.org/ielx7/6287639/8948470/09144178.pdf?utm_source=consensus)
* [Neural Interactive Keypoint Detection](https://arxiv.org/pdf/[2308.10174](https://arxiv.org/pdf/2308.10174))