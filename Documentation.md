## Авторская документация

[Отчет практиканта](https://github.com/user-attachments/files/22539375/02.03.02.2.pdf)

## Текущий конспект

### Основы CV

#### Свёрточные сети

Основная цель свертки в случае сверточных нейронных сетей (СNN) - извлечь элементы из входного изображения. Каждое изображение может быть представлено в виде матрицы значений пикселей. Изображение со стандартной цифровой камеры будет иметь три канала - красный, зеленый и синий. Их можно представить как три 2d-матрицы, расположенные друг над другом (по одной для каждого цвета), каждая из которых имеет значения пикселей в диапазоне от 0 до 255. Конечное целое число этого вычисления формирует единственный элемент выходной матрицы:  

$$\begin{aligned}
S(𝑖, 𝑗) = (𝐼 ∗ 𝐾)(𝑖,𝑗) = \sum_{m}\sum_{n} 𝐼(𝑖 +𝑚,𝑗+𝑛)*𝐾(𝑚,𝑛),
\end{aligned}$$

где  I — входное изображение;  
K — ядро свёртки;  
S(i,j)— результат свёртки в точке (i,j).  

<img width="769" height="380" alt="image" src="https://github.com/user-attachments/assets/0f4ce96e-5be2-4fb5-bb6b-1ee8c11a43a0" />

Значение 1 в ядре позволяет фильтровать яркость, в то время как -1 выделяет темноту, а 0 - серое от исходного изображения, когда фильтр скользит сверху. В приведенном выше примере использовалось значение шага, равное 1, что означает, что фильтр перемещается по горизонтали и вертикали на один пиксель. В этом примере значения фильтра уже были определены в свертке. Целью сверточной нейронной сети является изучение количества фильтров. Они рассматриваются 
как  параметры,  которые  сеть  изучает  с  помощью  обратного  распространения. [Источник](https://libeldoc.bsuir.by/bitstream/123456789/37478/1/[Alekhin_Svertka](https://libeldoc.bsuir.by/bitstream/123456789/37478/1/Alekhin_Svertka.pdf).pdf)

Слой пулинга (Pooling) уменьшает карт признаков (feature maps), полученных после сверточных слоев, сохраняя важные признаки и уменьшая вычислительную сложность. Он «скользит» по карте признаков фильтром (обычно 2×2) и сворачивает информацию внутри окна в одно значение.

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

<img width="700" height="335" alt="image" src="https://github.com/user-attachments/assets/be70a89b-547b-4f7b-bb54-b8d1f1e203bd" />

[Источник](https://www.geeksforgeeks.org/deep-learning/cnn-introduction-to-pooling-layer/)

## Используемые ресурсы

### Статьи и учебники

* [Keep it SMPL: Automatic Estimation of 3D Human Pose and Shape from a Single Image](https://files.is.tue.mpg.de/black/papers/BogoECCV2016.pdf)
* [3D HumanPose Estimation = 2D Pose Estimation + Matchin](https://openaccess.thecvf.com/content_cvpr_2017/papers/Chen_3D_Human_Pose_CVPR_2017_paper.pdf)
*

### Интернет-ресурсы

* [Mediapipe](https://chuoling.github.io/mediapipe/)
* [A 2019 guide to Human Pose Estimation with Deep Learning](https://nanonets.com/blog/human-pose-estimation-2d-guide/#deeppose)
* [OpenPose CV](https://github.com/opencv/opencv/blob/master/samples/dnn/openpose.py)
* [Real-time Human Pose Estimation](https://medium.com/tensorflow/real-time-human-pose-estimation-in-the-browser-with-tensorflow-js-7dd0bc881cd5)
*

### Датасеты

* [Hatha Yoga Asanas and its benefits Kaggle](https://www.kaggle.com/datasets/shreesurya/yoga-asanas-and-its-benefits/data)
* [Yoga_Poses-Dataset GitHub](https://github.com/Manoj-2702/Yoga_Poses-Dataset)
* [Yoga Vid Collected Kaggle](https://www.kaggle.com/datasets/pulaksarmah/yoga-videos)
* [Yoga-82 Kaggle](https://www.kaggle.com/datasets/akashrayhan/yoga-82/data)
