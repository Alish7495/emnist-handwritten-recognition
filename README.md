# Deep Learning for Handwritten Text Recognition Using the EMNIST Dataset

**Author:** Sayed Alireza Shafiey Moghaddas

Deep-learning project for recognizing handwritten characters. The models classify images
into **16 classes** — the digits `0–9` and the letters `A`, `B`, `C`, `P`, `Q`, `R` —
trained on an EMNIST-style dataset of individual character images.

## Overview

The project explores several neural-network approaches to the same handwritten-character
classification task, compares their performance, and studies the effect of data
augmentation and hyperparameter tuning. Images are loaded directly from class-labelled
folders (one sub-folder per character).

## Notebooks

| Notebook | Description |
|----------|-------------|
| `cnn-models.ipynb` | Core work — several **TensorFlow/Keras CNN** architectures trained with `ImageDataGenerator`, data augmentation, and early stopping. Includes training/validation loss and accuracy plots. |
| `hyperparameter-tuning-and-pytorch.ipynb` | Advanced experiments — **Keras-Tuner (Hyperband)** hyperparameter search, offline augmentation with **Augmentor**, a regularized CNN (L2 + dropout), and an alternative **PyTorch** CNN implementation. |
| `cnn-lstm-hybrid.ipynb` | A hybrid **CNN-LSTM** model that feeds convolutional features into an LSTM before classification. |

Each notebook also has a matching `.py` export.

## Dataset

The `dataset/` folder contains the character images organized by class:

```
dataset/
├── Test/          # test images  (0-9, A, B, C, P, Q, R)
├── Train.1/       # training set variant 1
├── Train.4/       # training set variant 4
└── Train.5/       # training set variant 5
```

Each class has its own sub-folder (`0`, `1`, …, `A`, `B`, `C`, `P`, `Q`, `R`).

## Report

`Final-project-report.pdf` — the full write-up describing the methodology, model
architectures, experiments, and results.

## Requirements

- Python 3.8+
- See `requirements.txt`

```bash
pip install -r requirements.txt
```

## Running

The notebooks were developed in **Google Colab** and originally mounted Google Drive for
the dataset path. To run locally, point the dataset paths at the `dataset/` folder in this
repo, then open any notebook in Jupyter or Colab and run the cells:

```bash
jupyter notebook cnn-models.ipynb
```

## Techniques used

TensorFlow · Keras · PyTorch · Convolutional Neural Networks (CNN) · CNN-LSTM ·
Keras-Tuner (Hyperband) · Augmentor · data augmentation · L2 regularization · dropout ·
early stopping
