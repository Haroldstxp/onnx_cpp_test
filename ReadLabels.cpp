#include <fstream>
#include <iostream>
#include <vector>

static const int LABELS = 20; 
int main(int argc, const char*argv[]){

    if(argc != 2){
        std::cerr<< "Missing arguments";
        return 1;
    }
    const char* filename = argv[1];

    std::ifstream input(filename, std::ios::binary);

    if(!input.is_open()){
        std::cerr<< "File not found";
        return 1;
    }

    std::vector<uint8_t> tommy(LABELS);
    input.read(reinterpret_cast<char*>(tommy.data()), sizeof(uint8_t) * tommy.size());

    for(int x = 0; x< LABELS; x++){
        std::cout<<" LABEL: "<< tommy[x] << std::endl;
    }
    input.close();

    return 0;
}