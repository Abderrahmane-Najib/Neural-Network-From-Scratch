# Shallow Neural Network Implementation

A from-scratch implementation of a shallow neural network using Python and NumPy, designed for educational purposes to understand fundamental neural network concepts without relying on deep learning frameworks.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Requirements](#requirements)
- [Usage](#usage)
- [File Structure](#file-structure)
- [Mathematical Foundation](#mathematical-foundation)
- [Examples](#examples)
- [Educational Value](#educational-value)

## Overview

This project implements a basic neural network from scratch using only NumPy for mathematical operations. It demonstrates core concepts including forward propagation, backpropagation, gradient descent optimization, and various activation functions. The implementation is modular and extensible, making it ideal for learning and experimentation.

## Architecture

The neural network follows a modular design with the following components:

```
Neural Network (NN)
├── Fully Connected Layers (FC_layer)
│   ├── Weight Matrix (with bias)
│   └── Activation Layer
│       ├── Sigmoid
│       ├── ReLU
│       └── Tanh
```

## Features

- **Modular Design**: Separate classes for different layer types and activation functions
- **Multiple Activation Functions**: Support for Sigmoid, ReLU, and Tanh activations
- **Gradient-Based Optimization**: Implementation of backpropagation and gradient descent
- **Bias Integration**: Automatic bias handling through weight matrix augmentation
- **Flexible Architecture**: Easy addition of layers with different sizes and activations
- **Image Processing Support**: Demonstrated with OpenCV integration

## Requirements

```python
numpy
opencv-python (cv2)
matplotlib
```

## Usage

### Basic Neural Network Creation

```python
from NN import nn

# Create a neural network
neural_net = nn()

# Add layers: (input_size, output_size, activation)
neural_net.add_layer(2, 5, 'relu')      # Input layer: 2 features → 5 neurons
neural_net.add_layer(5, 10, 'sigmoid')  # Hidden layer: 5 → 10 neurons
neural_net.add_layer(10, 1, 'tanh')     # Output layer: 10 → 1 neuron

# Forward propagation
import numpy as np
X = np.random.normal(0, 1, (3, 2))  # 3 samples, 2 features each
output = neural_net.feedforward(X)

# Backpropagation (assuming you have error/loss gradients)
loss_gradient = np.random.normal(0, 1, output.shape)
neural_net.backprop(loss_gradient)

# Optimize weights
learning_rate = 0.01
neural_net.optimize(learning_rate)
```

### Individual Layer Usage

```python
from FC_layer import fc_layer
from activation_layer import Activation_layer

# Create a fully connected layer
fc = fc_layer(input_size=5, output_size=10, activation_type='relu')

# Create standalone activation layer
activation = Activation_layer('sigmoid')
```

## File Structure

```
├── NN.py                 # Main neural network class
├── FC_layer.py            # Fully connected layer implementation
├── activation_layer.py    # Activation functions
├── main.py               # Examples and demonstrations
└── README.md             # This file
```

### File Descriptions

#### `NN.py`
- **Class**: `nn`
- **Purpose**: Main neural network orchestrator
- **Key Methods**:
  - `add_layer()`: Adds layers to the network with dimension compatibility checking
  - `feedforward()`: Performs forward propagation through all layers
  - `backprop()`: Performs backpropagation through all layers in reverse order
  - `optimize()`: Updates weights using gradient descent

#### `FC_layer.py`
- **Class**: `fc_layer`
- **Purpose**: Implements fully connected (dense) layers
- **Features**:
  - Random weight initialization with normal distribution
  - Automatic bias integration through matrix augmentation
  - Forward and backward propagation
  - Weight optimization

#### `activation_layer.py`
- **Class**: `Activation_layer`
- **Purpose**: Implements various activation functions
- **Supported Functions**:
  - **Sigmoid**: `1/(1+exp(-x))` - Smooth, bounded between 0 and 1
  - **ReLU**: `max(0,x)` - Simple, computationally efficient
  - **Tanh**: `tanh(x)` - Bounded between -1 and 1, zero-centered

#### `main.py`
- **Purpose**: Contains examples and demonstrations
- **Includes**: Commented code examples and image processing demonstration

## Mathematical Foundation

### Forward Propagation
For each layer `l`:
```
Z[l] = W[l] * A[l-1] + b[l]
A[l] = activation(Z[l])
```

### Backpropagation
Gradient computation using chain rule:
```
dA[l-1] = W[l].T * dZ[l]
dW[l] = dZ[l] * A[l-1].T
db[l] = dZ[l]
```

### Weight Update
Gradient descent optimization:
```
W[l] = W[l] - learning_rate * dW[l]
b[l] = b[l] - learning_rate * db[l]
```

### Activation Function Derivatives

**Sigmoid**:
```
f(x) = 1/(1+e^(-x))
f'(x) = f(x) * (1 - f(x))
```

**ReLU**:
```
f(x) = max(0, x)
f'(x) = 1 if x > 0, else 0
```

**Tanh**:
```
f(x) = tanh(x)
f'(x) = 1 - tanh²(x)
```

## Examples

### Example 1: Simple Classification Network
```python
# Create a binary classifier
classifier = nn()
classifier.add_layer(4, 8, 'relu')     # 4 input features
classifier.add_layer(8, 4, 'relu')     # Hidden layer
classifier.add_layer(4, 1, 'sigmoid')  # Binary output

# Training data (4 samples, 4 features)
X_train = np.random.randn(4, 4)
y_train = np.random.randint(0, 2, (4, 1))

# Training loop
for epoch in range(1000):
    # Forward pass
    predictions = classifier.feedforward(X_train)

    # Compute loss gradient (simplified)
    loss_grad = 2 * (predictions - y_train)

    # Backward pass
    classifier.backprop(loss_grad)

    # Update weights
    classifier.optimize(0.01)
```

### Example 2: Multi-class Classification
```python
# Create a multi-class classifier
multiclass = nn()
multiclass.add_layer(10, 20, 'relu')   # Input layer
multiclass.add_layer(20, 15, 'relu')   # Hidden layer
multiclass.add_layer(15, 3, 'sigmoid') # 3-class output

X = np.random.randn(5, 10)  # 5 samples, 10 features
output = multiclass.feedforward(X)     # Shape: (5, 3)
```

## Educational Value

This implementation is designed to help understand:

1. **Neural Network Fundamentals**:
   - How layers connect and process information
   - Weight initialization strategies
   - Bias incorporation techniques

2. **Mathematical Concepts**:
   - Matrix operations in neural networks
   - Gradient computation and backpropagation
   - Optimization algorithms

3. **Implementation Details**:
   - How frameworks like TensorFlow/PyTorch work internally
   - Performance considerations in neural network code
   - Modular design patterns

4. **Debugging Skills**:
   - Understanding dimension mismatches
   - Tracing gradients through the network
   - Identifying common implementation errors

## Limitations and Considerations

- **Performance**: Designed for learning, not production use
- **Scalability**: Limited to small networks and datasets
- **Features**: Missing advanced features like dropout, batch normalization
- **Optimization**: Only basic gradient descent (no Adam, RMSprop, etc.)

## Future Enhancements

Potential improvements for learning exercises:
- Convolutional layers
- Recurrent layers (LSTM, GRU)
- Advanced optimizers
- Regularization techniques
- Mini-batch processing
- GPU acceleration with CuPy

---

*This project is developed for educational purposes to understand neural network fundamentals. For production applications, consider using established frameworks like TensorFlow, PyTorch, or Keras.*