import sys
import numpy as np
from load_data_features import load_data, load_images, feature_images, plot_red_segura
from FeatureNetworkNeural import FeatureNetwork

def main():
    # Validamos que existan los 3 argumentos + el nombre del script
    if len(sys.argv) < 4:
        raise Exception("Uso: python script.py <ruta_json> <ruta_npz> <mostrar_plot>")
       
    
    data_path = sys.argv[1] #Ruta del json
    npz_path = sys.argv[2] #ruta del npz
     
    show_plot = sys.argv[3].lower() in ("true") #Graficar o no las imagenes con sus etiquetas y predicciones

    # Carga y procesamiento
    data = load_data(data_path)
    images, labels = load_images(npz_path)
    images = feature_images(images)
    
    # Red Neuronal
    red = FeatureNetwork(data, images)
    probabilidades = red.forward(images)
    
    # Métricas
    perdida = red.calculate_loss(probabilidades, labels)
    precision = red.accuracy(probabilidades, labels)
    
    print(f"Pérdida en Test: {perdida:.4f}")
    print(f"Precisión en Test: {precision * 100:.2f}%")

    if show_plot:
        plot_red_segura(images, labels, probabilidades, num=10)

if __name__ == "__main__":
    main()