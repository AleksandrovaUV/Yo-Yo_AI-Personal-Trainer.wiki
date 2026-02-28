# Goal 1: Yoga pose classificator
# Deadline: 1 month

## 1. Базовые технические навыки: 8–10 ч (2–3 дня) [**DONE ✅**]

### Что освоить 

* Основы компьютерного зрения
    * свёртки, receptive field, padding/stride
    * feature pyramids (FPN)
    * keypoint detection vs. segmentation vs. detection
* Работа с изображениями
    * OpenCV (аугментации, фильтры, преобразования)
    * PIL / torchvision transforms

### Практика

* Реализовать простые фильтры (Sobel, Gaussian) вручную.
* Написать пайплайн аугментаций для изображений.

---

## 2. Теория и практика Human Pose Estimation: 18-20 ч (5-6 дней) [**DONE ✅**]

### Что изучить

* Типы подходов
    * Top-down (сначала детекция человека → keypoints)
    * Bottom-up (сразу keypoints всех людей)
* Классические модели
    * OpenPose
    * HRNet
    * DeepLabCut
    * MediaPipe BlazePose
* Современные модели
    * ViTPose
    * MMPose модели (RTMPose, MSPN, HRNet-W48)
    * Diffusion-based pose estimators (новый тренд)
* Глубокие темы
    * Heatmaps vs. regression-based keypoint prediction
    * Multi-person association (PAFs, grouping)
    * 2D vs. 3D pose estimation
    * Evaluation metrics: PCK, mAP, OKS

### Практика

* Запустить готовую модель (например, MMPose или MediaPipe) на видео.
* Визуализировать keypoints.
* Поменять backbone и сравнить качество.

---

## 3. Работа с датасетами для поз в йоге: 20-22 ч (6-7 дней) [**DONE ✅**]

### Что изучить

* Форматы аннотаций: COCO keypoints, MPII, custom JSON
* Labeling tools:
    * CVAT
    * LabelStudio
    * Makesense.ai

### Практика

* Собрать небольшой датасет поз йоги (фото/видео).
* Разметить keypoints вручную или полуавтоматически.
* Применить аугментации, учитывающие позы (rotation, perspective, flip).

---

## 4. Модели классификации поз на основе keypoints: 18-20 ч (5-6 дней)

### Что изучить

* Представление позы:
    * нормализованные координаты
    * углы между суставами
    * skeleton graphs
* ML-модели для классификации:
    * MLP на координатах
    * GCN (Graph Convolutional Networks)
    * Temporal models (LSTM/Transformer) для видео

### Практика

* Построить baseline: MLP на 17 keypoints.
* Улучшить: добавить углы, расстояния, нормализацию.
* Попробовать GCN (например, ST-GCN).

---

## 5. Инженерия и продакшн: 14-16 ч (4-5 дней)

### Что изучить

* Оптимизация моделей:
    * quantization
    * pruning
    * TensorRT / ONNX Runtime
* Реалтайм-инференс:
    * WebCam > Pose Estimation > Classification
* Мобильные фреймворки:
    * MediaPipe
    * TensorFlow Lite

### Практика

* Собрать демо: камера > keypoints > классификация > вывод позы.
* Оптимизировать модель до 30+ FPS.

---

## 6. Теоретические темы для глубокого понимания: 10-12 ч
* Темы
    * Multi-task learning (детекция + keypoints)
    * Self-supervised learning для поз
    * Diffusion models для keypoint refinement
    * Transformer-based architectures в CV
    * Geometric deep learning (графы, skeletons)
