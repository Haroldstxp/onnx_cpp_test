import numpy as np
from activation import ActivationFunction

class DenseLayer:
    def __init__(self, inputs, pesos, bias, activacion):
        self.inputs = np.array(inputs)
        self.pesos = np.array(pesos)
        self.sesgos = np.array(bias)
        self.activacion = ActivationFunction(activacion)
    
    def forward(self): #Esta funcion se encargara de sacar la salida de la capa. 
        salida = np.dot(self.inputs, self.pesos) + self.sesgos
        return np.array([self.activacion(x) for x in salida])
    
    def softmax(self, datos):
        return ActivationFunction.softmax(datos)