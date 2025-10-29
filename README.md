# Handwritten Digit Recognition (MNIST) - Neural Network from Scratch

This repository contains an implementation of a neural network to recognize handwritten digits (0-9) from the MNIST dataset.

The goal is to build and train the model **from scratch in pure Python**, without using any neural network or deep learning libraries (no TensorFlow, no PyTorch, etc.). The network will be implemented with:
- Multiple hidden layers
- Sigmoid activation function
- Backpropagation for training
- Mean Squared Error (MSE) tracking per epoch

The dataset used is MNIST, which consists of 28x28 grayscale images of handwritten digits and their labels.

The repository will include:
- Source code (Python)
- A minimal MNIST data loader
- Training script / main runner
- Logs of training (error per epoch)

This project is part of a class assignment.

## How to Run

1. Create and activate a virtual environment (optional but recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch training with the default configuration:
   ```bash
   python train.py
   ```

You can customize the training run with command-line flags:

- Custom log file name:
  ```bash
  python train.py --output-name output/custom_log.txt
  ```
- Choose the hidden-layer activation function (`relu` or `sigmoid`):
  ```bash
  python train.py --activation-method sigmoid
  ```
- Set a different learning rate:
  ```bash
  python train.py --learning-rate 0.05
  ```

Flags can be combined, for example:
```bash
python train.py --output-name runs/run1.txt --activation-method relu --learning-rate 0.1
```
