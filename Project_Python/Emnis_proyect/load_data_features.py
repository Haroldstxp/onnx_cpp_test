import json as js
import numpy as np
import matplotlib.pyplot as plt


def load_data(file_path):
    with open(file_path, 'r') as f:
        data = js.load(f) #aqui vienen las bias pesos y las capas de la red neuronal, es un diccionario con toda la info de la red neuronal
    return data

def load_images(file_path_numpy):
    data = np.load(file_path_numpy)
    return data['images'], data['labels'] #aqui vienen las imagenes y las etiquetas de las imagenes, es un diccionario con dos claves: images y labels


#!Funcion de graficar solicitada al chat GPT, para visualizar las imagenes con sus etiquetas.Se que hace pero no se me ocurrio y esta bonito
def plot_red_segura(imagenes_procesadas, etiquetas_reales, probs, num):
    plt.figure(figsize=(12, 4))
    for i in range(num):
        # 1. Obtenemos la predicción y el nivel de confianza (max probabilidad)
        prediccion = np.argmax(probs[i])
        confianza = np.max(probs[i]) * 100
        
        # 2. Re-formatear para ver la imagen (de 784 a 28x28)
        img_view = imagenes_procesadas[i].reshape(28, 28)
        
        plt.subplot(1, num, i + 1)
        plt.imshow(img_view, cmap='gray')
        
        # Título dinámico: Verde si es correcto, Rojo si falló
        color = 'green' if prediccion == etiquetas_reales[i] else 'red'
        plt.title(f"Pred:{prediccion} conf:({confianza:.1f}%)\nReal:{etiquetas_reales[i]}", color=color)
        plt.axis('off')
        plt.tight_layout()
    plt.show()


def send_pesos_bias(data,inputs):
    pesos_capa1 = data["layers"][0]["W"]
    bias_capa1 = data["layers"][0]["b"]
    pesos_capa2 = data["layers"][1]["W"]
    bias_capa2 = data["layers"][1]["b"]
    return pesos_capa1, bias_capa1, pesos_capa2, bias_capa2, inputs

def feature_images(images):
    #obtener el numero de imagenes y el tamaño de cada imagen
    num_images = images.shape[0]
    #hacer un reshape de cada imagen a un vector de 784 elementos (28x28)
    imagenes_reshaped = images.reshape(num_images, -1)
    images_normalized = imagenes_reshaped / 255.0 #normalizar las imagenes dividiendo por 255
    return images_normalized