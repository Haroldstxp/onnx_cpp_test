#include <iostream>
#include <fstream>
#include <cstdint>
#include <vector>

static const int IMAGE_COUNT = 16;

int main(){
    const char* filename = "mnist_test-images.bin";
    const char* label_filename = "mnist_test-labels.bin";

    std::ifstream input(filename, std::ios::binary);
    std::ifstream label_input(label_filename, std::ios::binary);
    
    if (!input.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return 1;
    }
    std::vector<float> img(28*28 * IMAGE_COUNT);
    std::vector<uint32_t> labels(IMAGE_COUNT);

    input.read(reinterpret_cast<char*>(img.data()), sizeof(float) * img.size());
    label_input.read(reinterpret_cast<char*>(labels.data()), sizeof(uint32_t) * labels.size());

for(int z = 0; z<IMAGE_COUNT; z++){
        for(int y=0; y<28; y++ ){
            for(int x=0; x<28; x++){
                std::cout<< ((img[y * 28 + x + z *28*28]) != 0 ? "█":" ");
            }
            std::cout << "\n";
        }
        std::cout<< "\n ------IMG-----";

        std::cout<< labels[z] << std::endl;
    }
    
    input.close();
    return 0;
}
