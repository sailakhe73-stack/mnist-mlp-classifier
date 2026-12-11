# mnist-mlp-classifier
From-scratch Python MLP classifies handwritten digits from the MNIST dataset. Built with NumPy, it uses flattened 784-pixel inputs, a hidden layer with 128 ReLU neurons, and a 10-node softmax output. Trained with manual backpropagation and cross-entropy loss, it achieves high accuracy on test images.
# MNIST MLP Classifier (`mnist-mlp-classifier`)

## Overview
* **What It Is**
  * A multi-class handwritten digit classification experiment on the MNIST dataset (`60,000` training images and `10,000` test images of `28x28` grayscale digits across `10` classes).
  * Compares Multi-Layer Perceptron (MLP) models of increasing depth against traditional machine learning baselines (`LogisticRegression` and `DecisionTreeClassifier`).
* **What It Does**
  * Loads and visualizes a sample MNIST digit, scales pixel intensities to `[0.0, 1.0]`, flattens `28x28` images into `784`-element vectors, and splits the training set into `50,000` training and `10,000` validation samples.
  * Trains three Keras MLP models (`MLP-1`, `MLP-2`, and `MLP-3`) for `8` epochs (`batch_size=128`) and evaluates them on the `10,000`-sample test set alongside baseline models trained on `20,000` samples.
  * Plots training/validation loss curves, validation accuracy curves, and a bar chart comparing test accuracy across all five models, and prints/plots predictions and confidence scores on the first `10` test images.
* **How It Is Made**
  * Built in Python using `TensorFlow`/`Keras`, `scikit-learn`, `NumPy`, `Pandas`, and `Matplotlib` with a fixed random seed (`42`).
  * Defines a configurable `Sequential` MLP architecture starting from a `(784,)` input layer, adding ReLU hidden layers (`[128]`, `[128, 64]`, and `[128, 64, 32]`), and ending with a `10`-unit `softmax` output layer trained with the `Adam` optimizer (`learning_rate=0.001`) and `sparse_categorical_crossentropy` loss.
  * Benchmarks `LogisticRegression` (`max_iter=200`, `solver="lbfgs"`) and `DecisionTreeClassifier` (`max_depth=20`) using `time.perf_counter()` to record training time alongside test accuracy and loss[cite: 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184].

## Dependencies
* `numpy`
* `pandas`
* `matplotlib`
* `tensorflow`
* `scikit-learn`[cite: 171]

## Results Summary

| Model | Hidden Layers | Test Accuracy (%) | Test Loss | Training Time (s) |
| :--- | :--- | :--- | :--- | :--- |
| **MLP-1** | `1` (`[128]`) | `97.57%` | `0.0829` | `13.99` |
| **MLP-2** | `2` (`[128, 64]`) | `97.15%` | `0.0974` | `14.26` |
| **MLP-3** | `3` (`[128, 64, 32]`) | `96.73%` | `0.1242` | `16.69` |
| **Logistic Regression** | `N/A` | `91.69%` | `N/A` | `28.48` |
| **Decision Tree** | `N/A` | `84.23%` | `N/A` | `10.93` |[cite: 182]
