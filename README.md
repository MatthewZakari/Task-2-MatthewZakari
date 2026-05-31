# Task 2: Iris Flower Classification Project

This project implements an AI classification model using supervised learning to predict flower species based on the Iris dataset. It includes model comparison and interactive testing.

## Features
- **Model Comparison**: Automatically trains and compares **Random Forest**, **SVM**, and **KNN** algorithms.
- **Model Saving**: Saves the highest-performing model to `best_iris_model.pkl`.
- **Manual Input Mode**: Interactive terminal prompt to test your own flower measurements.
- **Dedicated Predictor**: A standalone script for making predictions on new data.

## Requirements
- Python 3.x
- pandas
- scikit-learn
- numpy
- joblib

## Setup & Usage
1.  Navigate to the project directory:
    ```bash
    cd Task-2-MatthewZakari
    ```
2.  Install dependencies:
    ```bash
    pip install pandas scikit-learn numpy joblib
    ```
3.  **Train and Compare Models**:
    ```bash
    python3 iris_classification.py
    ```
4.  **Standalone Prediction**:
    Use the saved model to predict a species directly:
    ```bash
    python3 predict_iris.py 5.1 3.5 1.4 0.2
    ```
    *(Arguments: SepalLength SepalWidth PetalLength PetalWidth)*

## Model Details
- **Algorithms**: Random Forest (100 estimators), SVM (linear kernel), KNN (k=5).
- **Data Split**: 80% Training, 20% Testing.
- **Persistence**: Best model is saved using `joblib`.
