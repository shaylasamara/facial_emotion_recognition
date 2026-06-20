# Facial Emotion Recognition Using Ensemble Deep Learning

## Project Overview

This project focuses on **Facial Emotion Recognition (FER)**, a computer vision task that automatically identifies human emotions from facial expressions. Using the FER2013 dataset, the system classifies facial images into seven emotional categories: **Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral**.

To improve prediction performance and robustness, an **ensemble deep learning approach** was implemented by combining multiple pretrained Convolutional Neural Networks (CNNs).

## Objectives

* Develop an accurate facial emotion recognition system.
* Leverage transfer learning to improve performance on limited facial expression data.
* Compare multiple deep learning architectures.
* Use ensemble learning to achieve more reliable predictions.
* Analyze model performance through quantitative and qualitative evaluation.

## Dataset

**FER2013 Dataset**

* Total Images: 35,887
* Image Size: 48 × 48 grayscale
* Classes:

  * Angry
  * Disgust
  * Fear
  * Happy
  * Sad
  * Surprise
  * Neutral

The dataset contains significant class imbalance, particularly in the Disgust category, making the classification task more challenging.

## Data Preprocessing

The following preprocessing techniques were applied:

* Conversion of pixel strings into image format
* Grayscale to RGB transformation
* Image resizing to 224 × 224
* ImageNet normalization
* Data augmentation:

  * Random Horizontal Flip
  * Random Rotation

These steps help improve model generalization and compatibility with pretrained networks.

## Deep Learning Models

Three transfer learning models were used:

* ResNet18
* VGG16
* MobileNetV2

The final classification layers were modified to predict the seven emotion classes.

## Ensemble Strategy

Instead of relying on a single model, predictions from all three networks were combined using **logit averaging ensemble fusion**. This approach reduces model-specific errors and improves overall prediction stability.

## Training Configuration

* Framework: PyTorch
* Optimizer: Adam
* Learning Rate: 0.0001
* Loss Function: Weighted Cross Entropy Loss
* Batch Size: 64
* Epochs: 5
* Hardware Acceleration: CUDA (when available)

## Results

### Final Ensemble Performance

* Test Accuracy: **68.35%**
* Precision: **67.80%**
* Recall: **67.85%**
* F1 Score: **67.45%**

The ensemble model performed particularly well on Happy and Surprise expressions while maintaining balanced performance across other emotion categories.

## Features

* Transfer Learning with pretrained CNNs
* Ensemble Deep Learning Architecture
* Class Imbalance Handling using Weighted Loss
* Confusion Matrix Analysis
* Emotion Prediction on Uploaded Images
* Face Detection and Localization
* Quantitative and Qualitative Evaluation

## Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* OpenCV

## Future Improvements

* Integrate advanced face detectors such as RetinaFace or MTCNN.
* Implement focal loss for better minority-class recognition.
* Apply learning-rate scheduling and early stopping.
* Explore Vision Transformers (ViT) and modern FER architectures.
* Train on higher-resolution emotion datasets.

## Conclusion

This project demonstrates how transfer learning and ensemble deep learning techniques can be combined to build an effective facial emotion recognition system. By leveraging multiple pretrained CNN architectures, the model achieves robust emotion classification performance and provides a strong foundation for real-world affective computing applications.

