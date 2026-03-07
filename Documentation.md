## Авторская документация

[Отчет практиканта](https://github.com/user-attachments/files/22539375/02.03.02.2.pdf)

## Текущий конспект

### Основы CV

#### 

[обучение как метод оптимизации](https://neerc.ifmo.ru/wiki/index.php?title=%D0%9E%D0%B1%D1%80%D0%B0%D1%82%D0%BD%D0%BE%D0%B5_%D1%80%D0%B0%D1%81%D0%BF%D1%80%D0%BE%D1%81%D1%82%D1%80%D0%B0%D0%BD%D0%B5%D0%BD%D0%B8%D0%B5_%D0%BE%D1%88%D0%B8%D0%B1%D0%BA%D0%B8)


#### Свёрточные сети

Основная цель **свертки** в случае сверточных нейронных сетей (СNN) - извлечь элементы из входного изображения. Каждое изображение может быть представлено в виде матрицы значений пикселей. Изображение со стандартной цифровой камеры будет иметь три канала - красный, зеленый и синий. Их можно представить как три 2d-матрицы, расположенные друг над другом (по одной для каждого цвета), каждая из которых имеет значения пикселей в диапазоне от 0 до 255. Конечное целое число этого вычисления формирует единственный элемент выходной матрицы:  

$$\begin{aligned}
S(𝑖, 𝑗) = (𝐼 ∗ 𝐾)(𝑖,𝑗) = \sum_{m}\sum_{n} 𝐼(𝑖 +𝑚,𝑗+𝑛)*𝐾(𝑚,𝑛),
\end{aligned}$$

где  I — входное изображение;  
K — ядро свёртки;  
S(i,j)— результат свёртки в точке (i,j).  

<img width="769" height="380" alt="image" src="https://github.com/user-attachments/assets/0f4ce96e-5be2-4fb5-bb6b-1ee8c11a43a0" />

Значение 1 в ядре позволяет фильтровать яркость, в то время как -1 выделяет темноту, а 0 - серое от исходного изображения, когда фильтр скользит сверху. В приведенном выше примере использовалось значение шага, равное 1, что означает, что фильтр перемещается по горизонтали и вертикали на один пиксель. В этом примере значения фильтра уже были определены в свертке. Целью сверточной нейронной сети является изучение количества фильтров. Они рассматриваются 
как  параметры,  которые  сеть  изучает  с  помощью  обратного  распространения. [Источник](https://libeldoc.bsuir.by/bitstream/123456789/37478/1/[Alekhin_Svertka](https://libeldoc.bsuir.by/bitstream/123456789/37478/1/Alekhin_Svertka.pdf).pdf)

**Слой пулинга (Pooling)** уменьшает карт признаков (feature maps), полученных после сверточных слоев, сохраняя важные признаки и уменьшая вычислительную сложность. Он «скользит» по карте признаков фильтром (обычно 2×2) и сворачивает информацию внутри окна в одно значение.

Для входа размером $𝑛_ℎ × 𝑛_𝑤 × 𝑛_𝑐$, выход имеет вид

$$\begin{aligned}
\frac{𝑛_ℎ - f}{s}+1 * \frac{𝑛_w - f}{s}+1 * n_c
\end{aligned}$$

Pooling‑слой использует:

> окно (filter/kernel) — обычно 2×2 или 3×3;  
> stride (шаг) — обычно 2;  
> padding — чаще всего не используется.  

Макс-пулинг выбирает максимальный элеменет из сетки карты признаков, покрытой фильтром. В результате получается карта признаков, состоящая из самых важных и выделяющихся черт предыдущей карты.

```python
from tensorflow.keras.layers import MaxPooling2D
import numpy as np

# Example input feature map
feature_map = np.array([
    [1, 3, 2, 9],
    [5, 6, 1, 7],
    [4, 2, 8, 6],
    [3, 5, 7, 2]
]).reshape(1, 4, 4, 1)

# Applying max pooling
max_pool = MaxPooling2D(pool_size=(2, 2), strides=2)
output = max_pool(feature_map)

print(output.numpy().reshape(2, 2))
```

<img width="769" height="300" alt="image" src="https://github.com/user-attachments/assets/ac306f20-32ef-408e-bec7-374f7d4f960d" />

Average Pooling берёт среднее значение в окне, сглаживает карту признаков; менее агрессивен и используется реже, так как max pooling лучше сохраняет важные детали.

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import AveragePooling2D

feature_map = np.array([
    [1, 3, 2, 9],
    [5, 6, 1, 7],
    [4, 2, 8, 6],
    [3, 5, 7, 2]
], dtype=np.float32).reshape(1, 4, 4, 1)  # Convert to float32

# Applying average pooling
avg_pool = AveragePooling2D(pool_size=(2, 2), strides=2)
output = avg_pool(feature_map)
print(output.numpy().reshape(2, 2))
```

Global Pooling применяется ко всему каналу целиком (Global Max Pooling или Global Average Pooling). Каждый канал сворачивается в одно число > размер становится $1 × 1 × 𝑛_𝑐$

```python
from tensorflow.keras.layers import GlobalMaxPooling2D, GlobalAveragePooling2D

feature_map = np.array([
    [1, 3, 2, 9],
    [5, 6, 1, 7],
    [4, 2, 8, 6],
    [3, 5, 7, 2]
], dtype=np.float32).reshape(1, 4, 4, 1) 

# Applying global max pooling
gm_pool = GlobalMaxPooling2D()
gm_output = gm_pool(feature_map)

# Applying global average pooling
ga_pool = GlobalAveragePooling2D()
ga_output = ga_pool(feature_map)

print("Global Max Pooling Output:", gm_output.numpy())
print("Global Average Pooling Output:", ga_output.numpy())
```

[Источник](https://www.geeksforgeeks.org/deep-learning/cnn-introduction-to-pooling-layer/)

**Полносвязные слои** находятся в конце сети и соединяют все нейроны предыдущего слоя с каждым нейроном текущего слоя. Полносвязный слой выполняет финальное принятие решения в нейронной сети.  

Каждый нейрон FC‑слоя выполняет три операции:

1. Умножение входного вектора на веса

$$\begin{aligned}
z = W \cdot x
\end{aligned}$$

2. Добавление смещения (bias)

$$\begin{aligned}
z = W \cdot x + b
\end{aligned}$$

3. Применение функции активации 

$$\begin{aligned}
a = f(z)
\end{aligned}$$

Где:
- x - входной вектор,
- W - матрица весов,
- b - вектор смещений,
- f - активация (ReLU, sigmoid, softmax и др.).

<img width="700" height="335" alt="image" src="https://github.com/user-attachments/assets/be70a89b-547b-4f7b-bb54-b8d1f1e203bd" />

**Padding** (паддинг) - это техника, при которой вокруг входного изображения или карты признаков добавляются дополнительные пиксели, чаще всего нули, перед выполнением свёртки. Это делается для того, чтобы сохранить пространственные размеры после свёртки, не терять информацию по краям изображения и  контролировать размер выходной карты признаков.

#### Feature Pyramid Network

Основная проблема традиционных сверточных сетей заключается в том, что глубокие слои содержат богатую семантическую информацию, но обладают низким пространственным разрешением, из-за чего плохо справляются с обнаружением мелких объектов. **Feature Pyramid Network (FPN)** решает эту проблему, объединяя высокоуровневые семантические признаки из глубоких слоёв с детализированными пространственными признаками из ранних слоёв, создавая многоуровневую пирамиду признаков, пригодную для обработки объектов разных масштабов.

FPN строит пирамиду признаков с помощью двух путей: прямого (bottom‑up), который является обычным движением по CNN, и обратного (top‑down), который восстанавливает более высокое разрешение, добавляя семантическую информацию сверху вниз. 

<img width="800" height="400" alt="image" src="https://github.com/user-attachments/assets/06a1afa8-ebf9-4d1d-ad55-0ab4ced9264b" />


**Как работает FPN?**  

Backbone Network.  
Стандартная сверточная нейронная сеть обрабатывает входное изображение и формирует карты признаков на нескольких уровнях/разрешениях, захватывая детали от мелких к крупным.

Top-Down Pathway (апсемплирование).   
Высокоуровневые (семантические, низкого разрешения) признаки постепенно увеличиваются (upsample) на каждом шаге.

Lateral Connections.  
На каждом уровне апсемплированные признаки объединяются (обычно сложением) с признаками соответствующего уровня в backbone‑сети. Это позволяет FPN объединять мелкие детали с семантическим контекстом.

Output Pyramid.  
Результатом является серия карт признаков ("пирамида"), каждая на своём масштабе и каждая богатая как контекстом, так и деталями.

**Математическое представление:**

$$\begin{aligned}
P_i = \text{Upsample}(P_{i+1}) + \text{Conv}_{1\times1}(C_i)
\end{aligned}$$

#### keypoint detection vs. segmentation vs. detection

<img width="1342" height="510" alt="image" src="https://github.com/user-attachments/assets/eb68bc85-b941-4f8c-be11-a01b2c02cbe7" />

[Источник](https://blog.roboflow.com/object-detection-vs-image-classification-vs-keypoint-detection/)

Object Detection: deep learning-based approaches like convolutional neural networks (CNNs), R-CNN, and YOLO.  
Keypoint: defines spatial locations or points that stand out in an image, like key parts of our faces (nose tip, eyebrow, lips) or key points of our body (joints, hips, elbow)
Segmentation:  the process of partitioning an image or video into meaningful regions to identify and differentiate objects or regions of interest.

### OpenCV (аугментации, фильтры, преобразования)

OpenCV - это библиотека компьютерного зрения, которая предоставляет огромный набор инструментов для обработки изображений. 

Аугментации - это искусственные изменения изображения, которые увеличивают разнообразие данных. Они помогают моделям лучше обобщать и не переобучаться.

```python
import cv2
import numpy as np

img = cv2.imread("image.jpg")

def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def scale(img, fx, fy):
    return cv2.resize(img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR)

def flip(img, mode):
    # mode: 0 – вертикально, 1 – горизонтально, -1 – оба направления
    return cv2.flip(img, mode)

def translate(img, tx, ty):
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    h, w = img.shape[:2]
    return cv2.warpAffine(img, M, (w, h))

def affine_transform(img, pts1, pts2):
    M = cv2.getAffineTransform(pts1, pts2)
    h, w = img.shape[:2]
    return cv2.warpAffine(img, M, (w, h))

def perspective_transform(img, pts1, pts2):
    M = cv2.getPerspectiveTransform(pts1, pts2)
    h, w = img.shape[:2]
    return cv2.warpPerspective(img, M, (w, h))

def adjust_brightness_contrast(img, alpha=1.0, beta=0):
    # alpha — контраст, beta — яркость
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

def add_gaussian_noise(img, mean=0, sigma=20):
    noise = np.random.normal(mean, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def blur(img, k=5):
    return cv2.blur(img, (k, k))

def gaussian_blur(img, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)

def median_blur(img, k=5):
    return cv2.medianBlur(img, k)

def bilateral(img, d=9, sigmaColor=75, sigmaSpace=75):
    return cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)

def sobel(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    return cv2.magnitude(sx, sy)

def laplacian(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F)

def canny(img, t1=100, t2=200):
    return cv2.Canny(img, t1, t2)

def resize(img, w, h):
    return cv2.resize(img, (w, h))
```

### PIL / torch

PIL (Pillow) - библиотека для работы с изображениями в Python: открытие, сохранение, базовые преобразования.

```python
from PIL import Image, ImageEnhance, ImageFilter

img = Image.open("image.jpg")

img_resized = img.resize((256, 256))
img_rot = img.rotate(45)
img_flip = img.transpose(Image.FLIP_LEFT_RIGHT)
img_crop = img.crop((50, 50, 200, 200))
ImageEnhance.Brightness(img).enhance(1.5)
ImageEnhance.Contrast(img).enhance(0.8)
ImageEnhance.Color(img).enhance(2.0)
img_blur = img.filter(ImageFilter.GaussianBlur(3))
img_edge = img.filter(ImageFilter.FIND_EDGES)
```

torchvision.transforms - модуль PyTorch, который предоставляет готовые аугментации и преобразования, совместимые с тензорами PyTorch.

```python
from torchvision import transforms
transforms.ToTensor()
transforms.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225])

transforms.Resize((256, 256))
transforms.CenterCrop(224)
transforms.RandomCrop(224)
transforms.RandomRotation(30)
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomVerticalFlip(p=0.5)
transforms.RandomAffine(
    degrees=20,
    translate=(0.1, 0.1),
    scale=(0.8, 1.2),
    shear=10
)
transforms.ColorJitter(
    brightness=0.3,
    contrast=0.3,
    saturation=0.3,
    hue=0.1
)
transforms.RandAugment()
transforms.AutoAugment()
transforms.AugMix()

```

### Human Pose Estimation

Human Pose Estimation (HPE) — это способ идентификации и классификации узлов человеческого тела (ключевых точек, частей тела) при помощи способов компьютерного зрения. На сегодняшний день самые мощные модели обработки изображений основаны на CNN, специально предназначенной для систем обнаружения поз человека или объектов.

Для решения задач HPE в определении нескольких людей используется два основных подхода: «сверху-вниз» (сначала определяет каждого человека на изображении, затем оценивает позу для каждого обнаруженного человека.) и «снизу-вверх» (сначала определяет все ключевые точки на изображении, затем группирует их в отдельные позы). [10]

<img width="624" height="541" alt="image" src="https://github.com/user-attachments/assets/eb6cf010-f74b-4779-8a3e-26259857896b" />

[Источник](https://www.researchgate.net/publication/357267979_Bottom-up_approaches_for_multi-person_pose_estimation_and_it's_applications_A_brief_review)

### 2D or 3D?

Двумерная оценка позы (2D PE) направлена на определение координат ключевых точек человеческого тела на изображениях и видео. В задаче одиночной оценки позы используются два основных подхода: регрессионный и тепловых карт. Регрессионные методы напрямую предсказывают координаты суставов, но страдают от ошибок и нестабильности; поэтому были предложены улучшения вроде integral regression, bias compensation и модулей коррекции регрессии. Более современные варианты используют DenseNet и оптимизированные функции потерь, что повышает точность.

Методы на основе heatmap‑карт являются более точными, поскольку представляют вероятность расположения каждого сустава в виде двумерного распределения. Архитектуры вроде Stacked Hourglass обеспечивают многоуровневое извлечение признаков и последовательное уточнение предсказаний. GAN‑модели усиливают реалистичность выходов и помогают справляться с окклюзиями, а ResNet остаётся популярным и гибким backbone‑ом, который легко интегрируется в различные архитектуры.

<img width="550" height="341" alt="image" src="https://github.com/user-attachments/assets/0aa07e73-8fbf-4dfc-baca-a2ac141187e7" />

Видео‑ориентированная 2D оценка позы добавляет временной аспект. Здесь важна устойчивость к размытию, пропускам кадров и межкадровым искажениям. LSTM‑модели, временные дискриминаторы, двухпоточные сети и механизмы выравнивания позволяют использовать информацию соседних кадров для повышения стабильности и точности. 

Цель трехмерной оценки позы (3D PE) заключается в восстановлении пространственного расположения суставов, что позволяет преодолеть ограничения 2D методов, связанные с ракурсом, сложными движениями и окклюзиями. Существуют два основных направления: прямое предсказание 3D позы из изображения, восстановление 3D позы из 2D ключевых точек и методы, основанные на моделях человеческого тела.

Прямое предсказание 3D позы проще по структуре, но ограничено по точности. Поэтому более распространён подход 2D‑to‑3D lifting, где сначала вычисляется точная 2D поза, а затем она преобразуется в 3D. Здесь используются CNN, представления на основе алгебры Ли, многовидовые проекции и методы самопроекции. Большую роль играют графовые нейронные сети, поскольку скелет естественным образом представляет собой граф. GCN‑модели эффективно моделируют зависимости между суставами, расширяют рецептивное поле и улучшают устойчивость к шуму. Они могут использовать фиксированные, адаптивные или иерархические топологии, балансируя между точностью и вычислительной сложностью.

<img width="550" height="500" alt="image" src="https://github.com/user-attachments/assets/3329e967-d02d-4ca7-af16-38f87049f963" />

[Источник](https://www.mdpi.com/3241808)

### Существующие модели 

#### Таблица сравнений

Модель | Подход | Описание | Точность | Требования к вычислениям | Платформы | Применение
-- | -- | -- | -- | -- | -- | --
OpenPose | Bottom‑up | Part Affinity Fields, многоперсонная оценка позы | Средняя | Очень высокая (>100 ГБ) | ПК, серверы, веб | AR/VR, спорт, исследования
HRNet | Top‑down | Высокое разрешение признаков на всех уровнях | Очень высокая | Очень высокая (GPU, >100 ГБ) | ПК, серверы | Научные задачи, 3D‑модели, биомеханика
MediaPipe Pose | Top‑down | Лёгкая real‑time модель от Google, 2D/3D | Высокая | Очень низкая (<1 ГБ) | Мобильные, веб, ПК | Фитнес, AR, жесты, мобильные приложения
MoveNet | Top‑down | Ультра‑быстрая мобильная модель | Высокая | Низкая (<10 ГБ) | Мобильные, веб | Фитнес, игры, мобильные системы
ViTPose | Top‑down | Transformer‑архитектура, рекордная точность | Очень высокая | Очень высокая (GPU, >150 ГБ) | ПК, серверы | High‑end исследования, 3D‑lifting
RTMPose | Top‑down | Быстрая и точная модель, whole‑body | Высокая | Средняя (GPU) | ПК, мобильные | Production‑системы, real‑time
MMPose (экосистема) | Разные | Фреймворк с десятками моделей | Зависит от модели | Средняя–высокая | ПК, серверы | Кастомные датасеты, исследования
Stacked Hourglass | Top‑down | Многоуровневая архитектура, исторически важная | Низкая | Высокая (>50 ГБ) | ПК, серверы | Исследования, офлайн‑анализ
HPE with Iterative Feedback | Top‑down | Итеративное уточнение позы | Средняя | Средняя (~50–100 ГБ) | ПК, серверы | Прецизионные задачи, биомеханика
DensePose | Bottom‑up | Преобразует 2D изображение в 3D поверхность тела | Низкая | Очень высокая (>150 ГБ) | ПК, серверы | 3D‑моделирование, CGI, анимация
DeepCut | Bottom‑up | Графовая оптимизация позы через ILP | Низкая | Очень высокая (>100 ГБ) | ПК, серверы | Многоперсонные сцены, исследования


#### SWOT-анализ

Модель | Strengths | Weaknesses | Opportunities | Threats 
-- | -- | -- | -- | --
OpenPose | Первая стабильная multi‑person модель; хорошо работает с окклюзиями; много портов | Медленная; тяжёлая; низкая точность; не подходит для мобильных | Отличный baseline для исследований | Устаревает; вытесняется быстрыми lightweight‑моделями
HRNet | Очень высокая точность; сохраняет высокое разрешение признаков; устойчива к сложным позам | Огромная; требует мощную GPU; не real‑time | Используется как backbone в 3D/mesh‑моделях | Transformer‑модели превосходят по точности; высокая вычислительная стоимость
MediaPipe Pose | Очень быстрая; работает на CPU и мобильных; простая интеграция; есть 2D/3D | Ниже точность; закрытая модель; нельзя дообучить | Идеальна для фитнес‑приложений, AR, real‑time | Зависимость от Google; не подходит для научных задач
MoveNet | Ультра‑быстрая; маленькая; real‑time на CPU; хороша для мобильных | Низкая точность на сложных позах; плохо с окклюзиями; только 17 точек | Отлична для спортивных трекеров, игр, AR | Конкурирует с MediaPipe и RTMPose‑lite
ViTPose | Рекордная точность; хорошо работает с мелкими деталями; масштабируемая архитектура | Очень тяжёлая; требует мощные GPU; не real‑time | Идеальна для исследований и high‑end задач | Высокая стоимость вычислений; RTMPose догоняет
RTMPose | Отличный баланс скорость/точность; лёгкая; real‑time; whole‑body | Чуть ниже точность, чем ViTPose; требует настройки | Идеальна для production‑систем; подходит для мобильных | Конкурирует с MoveNet/MediaPipe; transformer‑модели могут обогнать
MMPose (экосистема) | Поддерживает десятки моделей; удобно обучать свои; мощный фреймворк | Сложнее, чем MediaPipe; требует GPU; не для мобильных | Идеальна для кастомных датасетов и исследований | Конкурирует с DeepLabCut и Detectron2; тяжёлая для edge‑устройств
Stacked Hourglass | Многоуровневая архитектура; хорошо извлекает мелкие детали; исторически важная | Низкая точность по современным меркам; тяжёлая; медленная | Использование в исследованиях; основа для новых архитектур | Полностью вытесняется HRNet, ViTPose, RTMPose
HPE with Iterative Feedback | Улучшает позу через итеративную коррекцию; повышает точность без увеличения модели | Средняя скорость; сложность реализации; требует ресурсов | Подходит для задач, где важна точность и стабильность | Уступает современным transformer‑моделям
DensePose | Единственная модель, переводящая 2D изображение в 3D поверхность тела; уникальная функциональность | Очень высокая вычислительная стоимость; низкая точность позы; сложная разметка | 3D‑моделирование, анимация, CGI | Узкая область применения; не подходит для real‑time
MoveNet | Ультра‑быстрая; лёгкая; оптимизирована для мобильных; высокая точность | Плохо работает с окклюзиями; ограниченное число точек; не подходит для сложных сцен | Фитнес‑приложения, мобильные системы, AR | Конкурирует с MediaPipe и RTMPose‑lite
DeepCut | Сильная оптимизация позы через графы и ILP; хорош для многоперсонных сцен | Очень медленный; огромные вычислительные требования; непрактичен | Использование в исследованиях и сложных сценах | Полностью вытесняется современными моделями


### Метрики

#### Percentage of Correct Parts (PCP) 

PCP используется для измерения правильного распознавания частей тела. Если расстояние между двумя прогнозируемыми и истинными местоположениями частей тела меньше половины длины части тела, то эта часть считается распознанной. Однако модель отбраковывает короткие части тела, например предплечье (Andriluka M., Roth S., Schiele B. Monocular 3D pose estimation and tracking by detection // CVPR. 2010.)

#### Процент корректных ключевых точек (PCK) 

Метрика PCK оценивает точность предсказания, проверяя, находится ли предсказанная ключевая точка в пределах заданного расстояния от истинного положения. Это расстояние определяется относительно масштаба объекта, заключённого в ограничивающий прямоугольник.   

Варианты порогов включают:  
• PCKh@0.5 — порог составляет 50% длины головы;  
• PCK@0.2 — расстояние должно быть меньше 20% от диаметра туловища;  
• Иногда используется фиксированное значение, например, 150 мм.

#### Средняя точность (mAP) на основе Object Keypoint Similarity (OKS)

Метрика OKS используется для оценки качества локализации ключевых точек, например в датасете COCO. Она измеряет, насколько близко предсказанные точки расположены к истинным, с учётом масштаба объекта, типа ключевой точки и её видимости.

Формула OKS имеет вид:

$$\begin{aligned}
\text{OKS} = 
\frac{
\sum_i \exp\left(-\frac{d_i^2}{2 s^2 k_i^2}\right)\delta(v_i > 0)
}{
\sum_i \delta(v_i > 0)
}
\end{aligned}$$

где:

- $d_i$ — евклидово расстояние между предсказанной и истинной позицией ключевой точки;  
- $s$ — масштаб объекта, равный квадратному корню из его площади;  
- $k_i$ — коэффициент, зависящий от типа ключевой точки (разные суставы имеют разную допустимую погрешность);  
- $v_i$ — флаг видимости точки:  
  - 0 — точка не размечена,  
  - 1 — размечена, но не видна,  
  - 2 — размечена и видна;  
- $\delta(v_i > 0)$ — индикатор, который учитывает только размеченные точки.

Значение OKS лежит в диапазоне от 0 до 1: чем оно выше, тем точнее локализация ключевых точек.

#### Prevision, Recall, Accuracy


### Датасеты

<img width="490" height="400" alt="image" src="https://github.com/user-attachments/assets/cfdf54be-5753-498b-b208-6038f89c0ea8" />

[Источник](https://www.mdpi.com/3241808)

### Работа над датасетом

Рассказываю метод, как я его применяла и зачем

[Создание метода]()

Какие есть датасеты? Мой или чужой?
график с эффективностью датасета

### Работа с полученными в результате определенения поз данными

После формирования данных производится их очистка, чтобы повысить качество обучения модели, а также исключить различного рода масштабирование ошибок. В процессе очистки данных, пропущенные значения заменяются на интерполированные данные, удаляются выбросы и аномалии.


#### Нормализация 

Цель нормализации -- сделать датасет инвариантным к переменным параметрам изображения: рост человека, масштаб, ракурс и расположение в кадре. Это ключевой этап обработки данных, поскольку нормализация поз резко повышает качество классификации поз и действий.
[https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_Normalized_Human_Pose_Features_for_Human_Action_Video_Alignment_ICCV_2021_paper.pdf]

Были приняты следующие решения:

1. Центрирование позы по центру бедер (mid‑hip = (left_hip + right_hip) / 2), затем вычитание из каждой точки этой
2. Масштабирование по расстоянию между плечами (d = ||left_shoulder - right_shoulder||) 
3. Выравнивание по ориентации так, чтобы линия плеч была горизонтальна:

$$
\theta = \arctan2(y_{rs} - y_{ls}, x_{rs} - x_{ls})
$$

Матрица поворота:

$$
R = \begin{bmatrix}
\cos\theta & \sin\theta \\
-\sin\theta & \cos\theta
\end{bmatrix}
$$

Поворачиваем:

$$
p_i''' = R \cdot p_i''
$$

4. Убеждаемся, что правая сторона всегда справа, а левая - слева.

<img width="802" height="799" alt="image" src="https://github.com/user-attachments/assets/b9b29d7f-2913-4428-864b-e683198b0864" />

<img width="780" height="810" alt="image" src="https://github.com/user-attachments/assets/987586cf-3e74-45a5-97fa-8cc5f4b20b8c" />

#### Подготовка признаков

На этом этапе набор 2D-координат преобразуется в признаки для графовой нейросети, строя признаки вершин и ребер. Так, каждый сустав превращается в список признаков: `[x, y, rel_x, rel_y, dist, ang]`,  где

* x, y — нормализованные координаты сустава.
* rel_x, rel_y — относительное положение сустава относительно его родителя в скелете (если родиеля нет, относительные признаки нулевые).
* dist — расстояние до родителя.
* ang — угол в суставе (только для локтей и коленей).

Таким образом, каждый узел получает геометрию, локальную структур и биомеханику.

Каждое ребро превращается  в вектор `[rel_x, rel_y, dist]`, где 

* rel = pose[j] - pose[i] — направление от родителя к ребёнку.
* dist — длина кости.

Это даёт графовой модели информацию о том, как суставы связаны и как расположены друг относительно друга.

Все преобразования сохраняются в файл формата npz.

```python
data = np.load("gcn_dataset_test.npz", allow_pickle=True)

node_features = data["node_features"]
edge_features = data["edge_features"]
edges = data["edges"]
labels = data["labels"]

>> output
(136, 23, 6)
(136, 16, 3)
(16, 2)
(136,)
```

Проблема, с которой столкнулась: малейшая ошибка в данных привела к ее масштабированию. При создании CSV файлов и автоматическом разделении поз на классы по названию, мною не было учтен изменившийся в одном месте регистр.

```python

OSE_TO_CLASS = {"Bound_Angle": 0, 
                 "Cat": 1, 
                 "Downward-Facing_Dog": 2, 
                 "Mountain": 3, 
                 "Tree": 4, 
                 "Upward_Bow": 5,  
                 "Upward-Facing_Dog": 6}
```

Так как программа крайне чувствительна к регистру и данным, при попадании в нее неизвестной позы "Upward-facing_Dog", ей был присвоен класс -1 (несуществующий): `class_id = POSE_TO_CLASS.get(pose_name, -1)`. Именно на этапе сборки данных была обнаружена ошибка, что помогло в дальнейшем избежать глобальных проблем с обучением GCN.

```python
>>output

valid

Уникальные классы: [-1  0  1  2  3  4  5] # несовпадение по классам
Количество классов: 7

test

Уникальные классы: [0 1 2 3 4 5 7]
Количество классов: 7

train

Уникальные классы: [0 1 2 3 4 5 7]
Количество классов: 7
```

> embedding  
> как обеспечить однородность и масштабирование данных?


### Классификация поз

какой классификатор выбрать
провести эксперимент по классификации
как улучшить результаты
провести эксперимент MLP vs GCN 

Многослойный перцептрон (Multi-layer Perceptron - MLP) - это алгоритм контролируемого обучения, который обучает функцию 
 путем обучения на наборе данных, где 
 - количество размерностей для входа, а 
 - количество размерностей для выхода. Учитывая набор признаков 
 и цель, он может выучить аппроксиматор нелинейной функции для классификации или регрессии. 

В текущем проекте была выбрана стратегия GCN -> MLP, где графовая сверточная сеть извлекает структурные признаки из набора точек, а перцептрон производит классификацию по получившемуся эмбеддингу.

Модель использует два слоя GCNConv, каждый из которых агрегирует информацию от соседей по графу и обновляет представление каждого узла, применяя функцию активации ReLU. После этого происходит пуллинг графа для удобства дальнейшей классификации. Далее два линейных слоя обрабатывают вектор и классифицируют позу.

```python
class YogaGCN(nn.Module):
    def __init__(self, in_channels, edge_dim, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 64)
        self.conv2 = GCNConv(64, 64)
        self.lin1 = nn.Linear(64, 32)
        self.lin2 = nn.Linear(32, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        x = self.lin1(x).relu()
        return self.lin2(x)
```

Цикл обучения:
Модель переводится в режим обучения. Для каждого батча:

* обнуляются градиенты,
* делается прямой проход: `out = model(batch.x, batch.edge_index, batch.batch)`
* вычисляется кросс-энтропия: `loss = F.cross_entropy(out, batch.y)`
* обратное распространение: `loss.backward()`
* шаг оптимизатора: `optimizer.step()`

Где:

* batch.x — признаки узлов всех графов в батче,
* batch.edge_index — список рёбер,
* batch.batch — индексы, указывающие, какой узел к какому графу относится,
* batch.y — метки классов.

Проблема, с которой столкнулась: при обучении модели GCN на нескольких эпохах, ошибка loss неопознавалась и, соответственно, модель не проходила обучение. Эта ошибка могла быть связана с несколькими причинами: наличие пропущенных данных или неверная нормализация. Проведя диагностику, стало ясно, что в данных присутствовали не удаленные пропущенные значения.

```python
node_features has NaN: True
edge_features has NaN: True
labels: [0 1 2 3 4 5 6]

node_features has NaN: True
edge_features has NaN: True
labels: [0 1 2 3 4 5 6]

node_features has NaN: True
edge_features has NaN: True
labels: [0 1 2 3 4 5 6]
```

То есть чистка данных не была завершена успешно. Для того, чтобы это исправить, функция, обрабатывающая датасет, была обновлена путем добавления туда координат для отсутствующих точек nan. Далее, перед процедурой нормализации пропуски были заменены на среднее по всем точкам.

```python
mean_x = np.nanmean(kps[:,0])
mean_y = np.nanmean(kps[:,1])
kps[:,0] = np.nan_to_num(kps[:,0], nan=mean_x)
kps[:,1] = np.nan_to_num(kps[:,1], nan=mean_y)

```

После изменений, однако, пустующие данные остались в одном из наборов, что дало повод еще раз пересмотреть обработку данных. Выяснив, какой именно элемент датасета отображался некорректно, было решено его удалить, так как этот элемент оказался аномальным:

```python
Tree_Pose (59),Tree,4,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan
```

И действительно, теперь обработка ошибки прошла успешно. При 50 эпохах, точность модели составила 60%, что не является высоким показателем, однако демонстрирует, что обучение было успешным. Далее был проведен анализ работы.

Рисунок N. Репорт

<img src="https://github.com/user-attachments/assets/cf2c61b3-0e1a-4e6d-b3d3-969fec9cba0c" alt="image" width="400"/>

Рисунок N. Матрица ошибок

<img src="https://github.com/user-attachments/assets/873a6c0a-a1dc-4825-a291-b5ff6c784fed" alt="image" width="400"/>

Исходя из анализа, класс 3 (Mountain) распознается программой хуже всего с Recall = 0.05. Модель почти никогда не угадывает этот класс. Вероятно это связано с тем, что для этой позы слишком мало данных. Классы 1, 2, 5, 6 (Cat, Downward Dog, Upward Bow, Upward Dog) -- средние с Recall = 0.46–0.56, модель путает их между собой. Классы 0 и 4 (Bound Angle, Tree) — отличные с Recall 1.00 и 0.92. Эти позы модель понимает хорошо.

<img width="1493" height="961" alt="image" src="https://github.com/user-attachments/assets/dfb0316c-c40d-42fc-8714-ae42c8febcd8" />

<img width="972" height="776" alt="image" src="https://github.com/user-attachments/assets/f8801ee9-e0ab-45fd-8fdc-547f752c5bc1" />


Рассмотрим примеры ошибок:

<img src="https://github.com/user-attachments/assets/a70b0f8a-36ee-4332-b6df-d93f2ac1d384" alt="image" width="400"/>

<img src="https://github.com/user-attachments/assets/504a837e-ae77-4f1e-a463-a97dd590bb05" alt="image" width="400"/>

Ghtl

<img src="https://github.com/user-attachments/assets/640f1d6e-c9a5-4ed7-9763-864427dcef91" alt="image" width="400"/>

<img src="https://github.com/user-attachments/assets/62a30d55-4418-4f8b-934c-a5f12c629712" alt="image" width="400"/>

Было принято решение углубить сеть, добавив dropout, увеличив число слоев и нейронов. Число эпох было увеличено до 200.

```python
class YogaGCN(nn.Module):
    def __init__(self, in_channels, edge_dim, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 128)
        self.conv2 = GCNConv(128, 128)
        self.conv3 = GCNConv(128, 128)
        self.lin1 = nn.Linear(128, 64)
        self.lin2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, edge_index).relu()
        x = self.dropout(x)
        x = global_mean_pool(x, batch)
        x = self.lin1(x).relu()
        return self.lin2(x)
```

После преобразований точность выросла до 78%. Точность и полнота каждого класса стабилизировалась и вышла за пределы случайного определения классов (то есть стала больше 50% для каждого класса), особенно для 3 класса с приростом около 65%, что дало положительную динамику:

<img src="https://github.com/user-attachments/assets/25db989c-2b55-4316-bde2-7ae3e392b9bf" alt="image" width="400"/>

Матрица ошибок также демонстрировала удовлетворительные результаты.

<img src="https://github.com/user-attachments/assets/c52394df-6019-4034-bdbc-b6d0cf3639db" alt="image" width="400"/>


Рисунок N. Calibration Curve

<img width="1001" height="838" alt="image" src="https://github.com/user-attachments/assets/daafb3ec-1a5f-4912-8d5c-c552acd4695b" />

График отображает связь между предсказанными вероятностями ( $P_g = \frac{1}{l}\sum_{i=1}^{l}(p_i)$ ) и фактической частотой успехов (эмпиричекая вероятность: $E_g=\frac{p_g}{p_g+n_g}$ , где pg-). В данном случае участки кривой нестабильны, демонстрируя как существенное занижение вероятности событий (для класса 0), так и завышение вероятности (для классов 1, 4, 5, 6)




Следующий шаг заключался в улучшении результатов модели.

В первую очередь были сохранены все изображения с графами для проведения визуального осмотра. Далее были проведено улучшение нормализации.

## Над чем можно работать дальше

Интеграция Sequence‑моделей поверх поз (LSTM / Transformer) для учитывания динамики (вход/выход в позу, плавность).

## Используемые ресурсы

### Статьи и учебники

* [Keep it SMPL: Automatic Estimation of 3D Human Pose and Shape from a Single Image](https://files.is.tue.mpg.de/black/papers/BogoECCV2016.pdf)
* [3D HumanPose Estimation = 2D Pose Estimation + Matchin](https://openaccess.thecvf.com/content_cvpr_2017/papers/Chen_3D_Human_Pose_CVPR_2017_paper.pdf)
* [Kresovic, Milan & Nguyen, Thong. (2021). Bottom-up approaches for multi-person pose estimation and it's applications: A brief review. 10.48550/arXiv.2112.11834.](https://www.researchgate.net/publication/357267979_Bottom-up_approaches_for_multi-person_pose_estimation_and_it's_applications_A_brief_review)
* [Lin, W.-C.; Tu, Y.-C.; Lin, H.-Y.; Tseng, M.-H. A Comparison of Deep Learning Techniques for Pose Recognition in Up-and-Go Pole Walking Exercises Using Skeleton Images and Feature Data. Electronics 2025, 14, 1075. https://doi.org/10.3390/electronics14061075](https://www.mdpi.com/3215864)
* []()

### Интернет-ресурсы

* [Mediapipe](https://chuoling.github.io/mediapipe/)
* [Mediapipe model Documentation](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf)
* [Mediapipe Official Python Code Guide](https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb)
* [Mediapipe Full Guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)
* [A 2019 guide to Human Pose Estimation with Deep Learning](https://nanonets.com/blog/human-pose-estimation-2d-guide/#deeppose)
* [OpenPose CV](https://github.com/opencv/opencv/blob/master/samples/dnn/openpose.py)
* [Real-time Human Pose Estimation](https://medium.com/tensorflow/real-time-human-pose-estimation-in-the-browser-with-tensorflow-js-7dd0bc881cd5)
* [AI Human Pose Estimation: Yoga Pose Detection and 
Correction ](https://d1wqtxts1xzle7.cloudfront.net/96562653/[IJISRT22MAY619-libre.pdf](https://d1wqtxts1xzle7.cloudfront.net/96562653/IJISRT22MAY619-libre.pdf?1672387622=&response-content-disposition=inline%3B+filename%3DAI_Human_Pose_Estimation_Yoga_Pose_Detec.pdf&Expires=1771161187&Signature=E~mEQ4ioNVE~yScqjTwKaDZAkwTBtWrQU847iGAkjKjCmf2RuZnAB3mYV99IBI7Zu573ed36NlA3Hiz8nbsRYAdKTIOpa~RK1bkZziJ2EhS-YRoZZryJ4vXjvWwQtrBHTBTZ5~l8tuiQC6dMPzeC0UHBao26Ktku086TlDYAFqMpk6~bRZypdYummo3vQswh1WHD1UQOOQe6PfDKJEWf7JyDMp0kYL~eKQvMacKU-7pWCSndlDkkNDEMfDHaPymeluK0vl-hGHNzedPJ-J47ZAcJp0SsF0BN3jE4CH1jY4XE1-rHxe1IPWulG3IRbvT~ecSpeSK-PsvzvIn3lG-BDQ__&Key-Pair-Id=APKAJLOHF5GGSLRBV4ZA)?1672387622=&response-content-disposition=inline%3B+filename%3DAI_Human_Pose_Estimation_Yoga_Pose_Detec.pdf&Expires=1771161187&Signature=E~mEQ4ioNVE~yScqjTwKaDZAkwTBtWrQU847iGAkjKjCmf2RuZnAB3mYV99IBI7Zu573ed36NlA3Hiz8nbsRYAdKTIOpa~RK1bkZziJ2EhS-YRoZZryJ4vXjvWwQtrBHTBTZ5~l8tuiQC6dMPzeC0UHBao26Ktku086TlDYAFqMpk6~bRZypdYummo3vQswh1WHD1UQOOQe6PfDKJEWf7JyDMp0kYL~eKQvMacKU-7pWCSndlDkkNDEMfDHaPymeluK0vl-hGHNzedPJ-J47ZAcJp0SsF0BN3jE4CH1jY4XE1-rHxe1IPWulG3IRbvT~ecSpeSK-PsvzvIn3lG-BDQ__&Key-Pair-Id=APKAJLOHF5GGSLRBV4ZA)
* [AI-Based Yoga Pose Estimation for Android 
Application](https://www.researchgate.net/profile/Dhadkan-Shrestha/publication/383752498_Human_Pose_Estimation_for_Yoga_Using_VGG-19_and_COCO_Dataset_Development_and_Implementation_of_a_Mobile_Application/links/66d913e9fa5e11512c7665e7/[Human-Pose-Estimation-for-Yoga-Using-VGG-19-and-COCO-Dataset-Development-and-Implementation-of-a-Mobile-Application.pdf](https://www.researchgate.net/profile/Dhadkan-Shrestha/publication/383752498_Human_Pose_Estimation_for_Yoga_Using_VGG-19_and_COCO_Dataset_Development_and_Implementation_of_a_Mobile_Application/links/66d913e9fa5e11512c7665e7/Human-Pose-Estimation-for-Yoga-Using-VGG-19-and-COCO-Dataset-Development-and-Implementation-of-a-Mobile-Application.pdf))
* 

### Датасеты

* [Hatha Yoga Asanas and its benefits Kaggle](https://www.kaggle.com/datasets/shreesurya/yoga-asanas-and-its-benefits/data)
* [Yoga_Poses-Dataset GitHub](https://github.com/Manoj-2702/Yoga_Poses-Dataset)
* [Yoga Vid Collected Kaggle](https://www.kaggle.com/datasets/pulaksarmah/yoga-videos)
* [Yoga-82 Kaggle](https://www.kaggle.com/datasets/akashrayhan/yoga-82/data)
