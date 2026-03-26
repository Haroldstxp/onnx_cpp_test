cmake_minimum_required(VERSION 3.10)
project(onnx_test)

set(CMAKE_CXX_STANDARD 17)

include_directories(~/onnxruntime-linux-x64-1.17.0/include)
link_directories(~/onnxruntime-linux-x64-1.17.0/lib)

add_executable(archivo onnx_fstream_inferencia.cpp)
target_link_libraries(archivo onnxruntime)
