# Fraud Detection in Banking Data Using Machine Learning

A desktop app that compares several machine learning models for detecting fraudulent transactions, with a blockchain transaction dataset as the test bed.

> Academic team project, Dept. of AI & DS, Malla Reddy College of Engineering (2024-25).

## Overview

Online banking and e-commerce have increased the volume of financial transactions, and fraud has grown with it. Fraud detection is a binary classification problem: each record is either normal or fraudulent. Reviewing large transaction datasets by hand is slow, so this project trains and compares supervised models to flag fraud automatically and to show which gives the best accuracy.

## Models compared

- Logistic Regression
- Multi-Layer Perceptron (MLP)
- Naive Bayes
- AdaBoost
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest
- Deep neural network (Keras CNN)

## Dataset

`Blockchain_Fraud.csv` (not stored in this repo, see "Get the dataset" below) has about 9,800 blockchain accounts with transaction features (average time between sent and received transactions, number of sent and received transactions, min/max/average values, unique counterparties, and more). The `FLAG` column is the label: `0` is normal, `1` is fraud. `Dataset/testData.csv` holds a few sample rows for prediction.

Preprocessing: normalize values, replace missing values with 0, and drop non-numeric columns. The data is split 80% train and 20% test.

## Results

Metrics from one run on the held-out 20% test split (macro precision, recall and F-score), also saved in `table.html`:

| Model | Accuracy | Precision | Recall | F-score |
|---|---|---|---|---|
| Logistic Regression | 83.6 | 84.3 | 65.8 | 69.0 |
| MLP | 84.3 | 86.7 | 66.7 | 70.3 |
| Naive Bayes | 50.0 | 62.3 | 65.0 | 49.7 |
| AdaBoost | 92.6 | 91.2 | 87.1 | 88.9 |
| Decision Tree | 92.2 | 89.1 | 88.4 | 88.7 |
| SVM | 84.1 | 91.5 | 64.8 | 68.2 |
| **Random Forest** | **94.1** | **93.6** | **89.1** | **91.1** |
| Deep Neural Network | 84.2 | 90.1 | 63.9 | 67.2 |

Random Forest gave the best results on this data. Numbers change slightly between runs because the split is random.

## App workflow

The tkinter GUI has one button per step:

1. **Upload & Preprocess Dataset**: load the CSV and clean it.
2. **Generate Train & Test Model**: convert to numeric format and split.
3. **Run each algorithm** (Logistic Regression, MLP, Naive Bayes, AdaBoost, Decision Tree, SVM, Random Forest, Deep Network).
4. **Comparison graph**: plot accuracy, precision, recall and F-score for all models.
5. **Predict**: classify rows from a test file.

## Project structure

```
Main.py                       # tkinter app: preprocessing, models, comparison graph
run.bat                       # launches the app on Windows
Dataset/testData.csv            # sample rows for prediction (put Blockchain_Fraud.csv here too)
model/                          # the Keras network is saved here after the first run
table.html                    # results table from a run
```

## Get the dataset

The training data is a large public Ethereum fraud dataset (about 9,840 rows, 2.9 MB, `FLAG` label). Download it from [Kaggle: Ethereum Fraud Detection Dataset](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset) and save it as `Dataset/Blockchain_Fraud.csv`. The Kaggle file is named `transaction_dataset.csv`, so rename it. `Dataset/testData.csv` is included for a quick prediction test.

## Run it

```
pip install numpy pandas matplotlib seaborn scikit-learn keras tensorflow
python Main.py
```

The app asks you to pick the dataset file, so select `Dataset/Blockchain_Fraud.csv` (see below). The first deep network run trains the model and saves it to `model/`.

On Windows you can also double-click `run.bat`. The code was written for an older Keras/TensorFlow version, so use a matching environment (for example Python 3.7 with TensorFlow 1.x or 2.x with legacy Keras).

## Requirements

- Python, Windows 10 or later
- Minimum hardware: Intel i3 processor, 4 GB RAM, 500 GB disk

## Background

The project follows published work on ML-based fraud detection, which stresses imbalanced data and evaluation with precision, recall and F1 instead of accuracy alone. The full project report has the literature survey and references.
