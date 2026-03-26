#include <onnxruntime_cxx_api.h>
#include <vector>
#include <fstream>

static const int LABELS_COUNT = 10;
static const int IMAGE_COUNT = 10;

int main() {
    // 1. Configuración de archivos
    const char * filename_images = "mnist_test_images.bin";
    const char * filename_labels = "mnist_test-labels.bin";

    std::ifstream input_images(filename_images, std::ios::binary);
    std::ifstream input_labels(filename_labels, std::ios::binary); 

    if (!input_images || !input_labels) {
        std::cerr << "Error al abrir los archivos binarios." << std::endl;
        return -1;
    }

    std::vector<float> images(28 * 28 * IMAGE_COUNT);
    std::vector<uint32_t> labels(IMAGE_COUNT);

    input_images.read(reinterpret_cast<char*>(images.data()), sizeof(float) * images.size());
    input_labels.read(reinterpret_cast<char*>(labels.data()), sizeof(uint32_t) * labels.size());

    // Configuración de ONNX Runtime
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MyInferences");

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

    // Cargar el modelo
    Ort::Session session(env, "mnist.onnx", session_options);

    // Preparación de tensores
    std::vector<int64_t> shape_input = {1, 28, 28};
    std::vector<float> data_input(784, 0.0f); // Buffer para una sola imagen

    Ort::MemoryInfo info_mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // El tensor se crea una vez y sus datos se actualizarán en el loop
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        info_mem,
        data_input.data(),
        data_input.size(),
        shape_input.data(),
        shape_input.size()
    );

    // Obtener nombres de entrada y salida
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    
    const char* input_names[] = { input_name_ptr.get() };
    const char* output_names[] = { output_name_ptr.get() };

    // 4. Bucle de Inferencia
    for (int z = 0; z < IMAGE_COUNT; z++) {
        // Cargar datos de la imagen z en el buffer de entrada
        for (int i = 0; i < 784; i++) {
            data_input[i] = images[z * 784 + i];
        }

        // Visualización en consola
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                std::cout << (data_input[y * 28 + x] > 0.5f ? "1" : "0");
            }
            std::cout << "\n";
        }

        // Ejecutar inferencia para ESTA imagen
        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_tensor,
            1,
            output_names,
            1
        );

        // Obtener resultados
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        
        int predicted_class = 0;
        float max_score = output_data[0];

        for (int i = 1; i < 10; i++) {
            if (output_data[i] > max_score) {
                max_score = output_data[i];
                predicted_class = i;
            }
        }

        std::cout << "\n------ RESULTADO ------\n";
        std::cout << "Imagen #" << z << "\n";
        std::cout << "Etiqueta Real: " << labels[z] << "\n";
        std::cout << "Prediccion:    " << predicted_class << "\n";
        std::cout << "-----------------------\n\n";
    }

    return 0;
}