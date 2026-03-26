#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <vector>


Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "my_app");

Ort::SessionOptions Session_options;

Session_options.setIntraNumThreads(1)
Session_options.setExecution(ExecuteMode::ORT_SECUENCIAL);

Ort::Session Session(env,"mnist.onnix",Session_options);

std::vector<uint64_t> shape_input = {1*28*28};
std::vector<float> data_input = {784, 0.0f};

Ort::MemoryInfo MemInfo = Ort::MemoryInfo.CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);

Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
    MemInfo,
    data_input.data(),
    data_input.size(),
    shape_input.data(),
    shape_input.size()
);

Ort::AllocatorDefaultOptions allocator;
//Listar nombre de I/O
auto name_input_tensor = Session.GetInputNameAllocated(0,allocator);
auto name_output_tensor = Session.GetOutputNameAllocated(0,allocator);

std::string name_input = name_input_tensor.Get();
std::string name_output = name_output_tensor.Get();


const char * name_inputs[] = {name_input.c_str()};
const char * name_outputs[] = {name_input.c_str()};

auto tensor_output = Session.Run(
    Ort::RunOptions(nullptr);
    name_inputs,
    &input_tensor,
    1,
    name_outputs,
    1
);

//realizar inferencia
float * output = tensor_output[0].GetTensorMutableData<float>();
int predicted_clases = 0;
int num_clases = 10;
float ScoreMax = output[0];

for(int i = 0; i<num_clases; i++){
    if(ScoreMax < output[i]){
        ScoreMax = output[i];
        predicted_clases = i;
    }
}
std::cout<<"Clase predicha por la inferencia : " predicted_clases << std::endl;

return 0;