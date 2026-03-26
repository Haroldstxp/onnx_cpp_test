import numpy as np

class ActivationFunction():

    def __init__(self, name):
        self.name = name.lower()

    def __call__(self, x):
        if self.name == 'sigmoid':
            return self.sigmoid(x)
        elif self.name == 'tanh':
            return self.tanh(x)
        elif self.name == 'relu': 
            return self.relu(x)
        elif self.name == 'leaky_relu':
            return self.leaky_relu(x)
        elif self.name == 'softmax':
            return self.softmax(x)
        elif self.name == 'telu':
            return self.teLU(x)
        else:
            raise ValueError(f"Función de activación '{self.name}' no reconocida.")

    def get_activation_function(self, name):
        if name == 'sigmoid':
            return self.sigmoid
        elif name == 'tanh':
            return self.tanh
        elif name == 'relu':
            return self.relu
        elif name == 'leaky_relu':
            return self.leaky_relu
        elif name == 'softmax':
            return self.softmax
        elif name == 'telu':
            return self.teLU
        else:
            raise ValueError(f"Función de activación '{name}' no reconocida.")

    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def tanh(self, x):
        return np.tanh(x)
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def leaky_relu(self, x, alpha=0.01):
        return np.where(x > 0, x, x * alpha)
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
        return exp_x / np.sum(exp_x, axis=0)
    
    def teLU(self, x):
        return np.where(x > 0, x, 0.01 * x)