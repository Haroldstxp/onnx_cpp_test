import numpy as np
import activation as act
from DenseLayer import DenseLayer
from load_data_features import load_data, load_images, feature_images, send_pesos_bias

#Despues de aplicar una funcion de activacion y softmax a la salida de la capa densa, se obtiene una distribucion de probabilidad sobre las clases.
#!Determinar la clase predicha, calculo de la perdida y accuracy, y comparacion con las etiquetas reales.

import numpy as np

class FeatureNetwork:
    def __init__(self, data,inputs):
        # Cargamos pesos y bias iniciales
        self.pesos_capa1, self.bias_capa1, self.pesos_capa2, self.bias_capa2, self.inputs = send_pesos_bias(data,inputs)
        
        # Inicializamos las capas (Asumiendo que DenseLayer maneja la activación internamente)
        self.capa1 = DenseLayer(self.inputs, self.pesos_capa1, self.bias_capa1, 'relu')
        self.capa2 = DenseLayer([],self.pesos_capa2, self.bias_capa2, 'softmax')
        
    def forward(self, datos):
        self.capa1.inputs = np.array(datos)  # Actualizamos las entradas de la primera capa con los datos de entrada
        salida_capa1 = self.capa1.forward()  # Propagamos a través de la primera capa
        self.capa2.inputs = salida_capa1  # La salida de la primera capa es la entrada de la segunda capa
        return self.capa2.forward()

    

    def predict(self, datos):
        # Obtenemos las probabilidades del forward pass
        salida = self.forward(datos)
        # Si los datos enviados es una sola imagen, devuelve un escalar. Si es un batch, un array.
        if salida.ndim == 1:
            return np.argmax(salida)
        return np.argmax(salida, axis=1)
    

    def calculate_loss(self, salida, etiquetas):
        """
        Calcula la Entropía Cruzada Categórica.
        """
        m = etiquetas.shape[0]
        print(f"Calculando pérdida para {m} muestras.")
        # Evitamos log(0) sumando un valor infinitesimal (epsilon)
        epsilon = 1e-7
        salida = np.clip(salida, epsilon, 1 - epsilon)
        
        # Seleccionamos las probabilidades de las clases correctas
        print(f"Salida (probabilidades) shape: {salida.shape}, Etiquetas shape: {etiquetas.shape}")
        print(salida[range(m), etiquetas])  # Debug: Imprime las probabilidades de las clases correctas
        correct_confidences = salida[range(m), etiquetas]
        correct_log_probs = -np.log(correct_confidences)
        avg_loss = np.mean(correct_log_probs)
        return avg_loss
    
    def accuracy(self, salida, etiquetas):
        predicciones = np.argmax(salida, axis=1)
        avg_accuracy = np.mean(predicciones == etiquetas)
        return avg_accuracy