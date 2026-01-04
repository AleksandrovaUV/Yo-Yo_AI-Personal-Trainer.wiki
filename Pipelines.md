## Аугментации

```python
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms.functional as F


class ImageAug:
    def __init__(self, img_size=224):
        self.train = transforms.Compose([
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.val = transforms.Compose([
            transforms.Resize(int(img_size*1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )            
        ])

img = Image.open("marunya.jpg").convert("RGB")
aug = ImageAug(img_size=224)
img_tensor = aug.train(img) # готовый тензор

#aug_img_vis = F.to_pil_image(img_tensor) 
#plt.imshow(aug_img_vis) 
#plt.axis("off") 
#plt.show()
```

<img width="507" height="673" alt="image" src="https://github.com/user-attachments/assets/9e52c24b-be6b-4c67-893f-bcaaeb420216" />
<img width="663" height="667" alt="image" src="https://github.com/user-attachments/assets/76676c55-f67a-452f-906f-fd48f10cc08f" />
