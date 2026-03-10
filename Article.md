### Keywords

### Abstract 

Semi‑automated annotation plays a critical role in accelerating the creation of high‑quality datasets for human pose estimation, where fully manual labeling remains time‑consuming and error‑prone. This study evaluates the effectiveness of a semi‑automated annotation method that integrates automatic pre‑annotation, automated error detection, and interactive human correction. Automatic labeling using a modern pose estimation model provided real‑time processing and enabled rapid initial dataset coverage, but its accuracy decreased under occlusions, challenging viewpoints, and variable lighting. Fully manual annotation produced the most precise keypoints but required substantially more time per image.   
The proposed semi‑automated workflow reduced manual effort by combining pre‑annotation with targeted correction of detected errors. In experiments on a diverse set of yoga poses, the method decreased the amount of manual work by up to 80% while maintaining annotation quality comparable to fully manual labeling. The system also enabled efficient iterative refinement of existing annotations.  
The study resulted in a multi‑module annotation tool and a curated dataset of yoga poses containing 1,484 images with high‑precision skeletal annotations. The findings demonstrate that semi‑automated annotation substantially improves efficiency without compromising accuracy, making it suitable for building datasets for pose estimation, fitness analysis, and human–computer interaction.

# A Method of Semi‑Automatic Data Annotation for Human Pose Estimation Using Preliminary Model Prediction and Iterative Error Correction

## Introduction

### What distinguishes a high‑quality dataset from a low‑quality one?

The quality of a dataset is a key factor determining the effectiveness and generalization ability of computer vision models. A high‑quality dataset covers a wide range of operational conditions, including diverse viewpoints, lighting conditions, body types, clothing styles, and backgrounds. This diversity ensures robustness to real‑world variability and prevents overfitting.

Accurate and consistent annotation is a critical component of dataset quality. High‑quality datasets differ from low‑quality ones in representativeness, annotation correctness, and structural organization.

| Characteristic | High‑quality dataset | Low‑quality dataset |
|----------------|----------------------|----------------------|
| Representativeness and diversity | Wide range of viewpoints, lighting, body types, clothing, backgrounds | Limited diversity, leading to overfitting |
| Defective data | Noisy or invalid images excluded | Presence of noisy or incomplete data |
| Structure | Clear organization, metadata availability | Lack of systematic structure |
| Annotation accuracy | Consistent and anatomically correct | Errors, missing keypoints, inconsistent annotation |

### Importance of annotation for HPE

Data annotation is fundamental in Human Pose Estimation (HPE), where the goal is to determine human body positions through keypoints. The quality of annotated data directly affects model accuracy and robustness, especially in real‑world scenarios involving occlusions, low resolution, unusual viewpoints, and poor lighting.

### Limitations of datasets representing fitness exercises

Existing public datasets (COCO, MPII) do not satisfy the requirements of fitness‑related tasks. They lack biomechanical complexity, diversity of body types and clothing, multiple viewpoints, and error‑specific labels. These limitations reduce the ability of models to generalize to real‑world fitness scenarios.

### The problem of data annotation

Annotation for HPE is one of the most labor‑intensive stages of building computer vision systems. Annotators must manually place dozens of keypoints while maintaining anatomical consistency. Even experienced annotators spend around 40 seconds per pose, making large‑scale annotation costly.

Automatic annotation methods (MoveNet, MediaPipe, HRNet) perform well on clean data but fail under occlusions or unusual poses. Existing annotation tools are not optimized for HPE and lack skeleton‑aware editing and automated validation.

### Objective of the study

The objective of this work is to develop a formalized semi‑automatic annotation method for single‑person pose estimation that integrates automatic pre‑annotation, interactive manual correction, and iterative validation of anatomical correctness.

---

## Materials and Methods

### Review of existing methods

Manual annotation provides high accuracy but is time‑consuming and prone to human error. Automatic annotation uses pose estimation models but suffers from instability under challenging conditions. Existing annotation tools lack anatomical constraints and advanced validation mechanisms.

### Proposed method

The proposed approach combines automatic pre‑annotation with anomaly detection and interactive correction. This hybrid method ensures comprehensive quality control and prevents incorrect annotations from entering the final dataset.

The method includes:

1. Semi‑automatic annotation using MediaPipe or MoveNet  
2. Iterative quality correction with anomaly detection and rule‑based validation  

Project architecture:

- Data preparation  
- Automatic pre‑annotation  
- Loading pre‑annotations  
- Interactive manual correction and iterative validation  
- Export and final annotation validation  

### Data preparation

Input images are collected, filtered, and normalized to ensure consistency. A file list is generated for the pre‑annotation module.

### Interactive module

The interactive module supports efficient correction of automatically generated keypoints and annotation from scratch. It includes:

1. Loading images with detected anomalies or manual selection  
2. Moving keypoints  
3. Adding or removing keypoints  
4. Saving corrected coordinates  
5. Clearing pre‑annotations  

A compact set of 23 keypoints is used, optimized for yoga pose classification.

### Experimental comparison of pose estimation models

An experiment was conducted to evaluate MediaPipe Pose, MoveNet, OpenPose, and HRNet for automatic pre‑annotation of yoga movements. The comparison considers accuracy, computational efficiency, and robustness to varying conditions.

MediaPipe Pose and MoveNet were selected for further use because:

- the method requires a top‑down approach for single‑person images;  
- computational requirements must fit within CPU constraints;  
- the model must operate efficiently in lightweight environments.

---

## Results


---

## Discussion


---

## Conclusions

