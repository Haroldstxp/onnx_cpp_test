#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>

int main() {
    try {
        // 1. Entorno y Opciones
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx_example");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // 2. Cargar el modelo
        // Nota: Asegúrate de que el archivo "mnist.onnx" esté en la misma carpeta
        Ort::Session session(env, "mnist.onnx", session_options);

        // 3. Obtener nombres de entrada/salida
        Ort::AllocatorWithDefaultOptions allocator;
        
        // En versiones modernas usamos GetInputNameAllocated
        auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
        auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
        
        const char* input_name = input_name_ptr.get();
        const char* output_name = output_name_ptr.get();

        std::cout << "Input Name: " << input_name << std::endl;
        std::cout << "Output Name: " << output_name << std::endl;

        // 4. Preparar Tensores
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        std::vector<float> input_tensor_valores(20 * 28 * 28, 0.5f); // Ejemplo con datos dummy
        std::vector<int64_t> input_shape = {20, 28, 28};

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, 
            input_tensor_valores.data(), 
            input_tensor_valores.size(), 
            input_shape.data(), 
            input_shape.size()
        );
        printf("shape de entrada:");
        for (size_t i = 0; i < input_shape.size(); ++i) {
            printf(" %ld ", input_shape[i]);
        }
        printf("\n");

        // 5. Ejecutar Inferencia
        // Run devuelve un vector de Ort::Value
        auto output_tensores = session.Run(
            Ort::RunOptions{nullptr},
            &input_name,
            &input_tensor,
            1,
            &output_name,
            1
        );

        // 6. Procesar Resultados
        float* floatarr = output_tensores.front().GetTensorMutableData<float>();
        std::cout << "Inferencia completada con éxito." << std::endl;

        // Aquí podrías imprimir los primeros valores de floatarr
        printf("Primer valor de salida: %f\n", floatarr[0]);
        printf("Segundo valor de salida: %f\n", floatarr[1]);
        printf("Tercer valor de salida: %f\n", floatarr[2]);
        printf("Shape de salida:");

        auto output_shape = output_tensores.front().GetTensorTypeAndShapeInfo().GetShape();
        for (size_t i = 0; i < output_shape.size(); ++i) {
            printf(" %ld ", output_shape[i]);
        }
        printf("\n");




    } catch (const Ort::Exception& e) {
        std::cerr << "Error de ONNX: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}