// main.cpp -- Main program for image processing using CUDA.
// This program serves as the entry point for the image processing application.
// It will read an input image, perform some processing using CUDA, and write the output image
// The specific processing steps will be defined in the imgcuda.h and imgcuda.cu files, and may include
// operations such as color inversion, blurring, edge detection, etc.
// The main function will handle command-line arguments, call the appropriate functions from imgcuda.h,
// and manage any necessary resources (e.g. memory allocation, error handling, etc.).
#include "ppm.h"
#include "imgcuda.h"
#include "imgreference.h"

#include <bits/getopt_core.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <getopt.h>
#include <string>

struct options {
    std::string input;
    std::string output;
    std::string filter;
    int radius = 3;
    int runs = 10;
    bool verify = false;
};


ppm::Image verify(options opts, ppm::Image);
ppm::Image apply_drop_red(ppm::Image input, TimingResult* times);
ppm::Image apply_drop_green(ppm::Image input, TimingResult* times);
ppm::Image apply_drop_blue(ppm::Image input, TimingResult* times);
ppm::Image apply_grayscale(ppm::Image input, TimingResult* times);
ppm::Image apply_sharpen(ppm::Image input, TimingResult* times);
ppm::Image apply_blur(ppm::Image input, int radius, TimingResult* times);
ppm::Image apply_sobel_x(ppm::Image input, TimingResult* times);
ppm::Image apply_sobel_y(ppm::Image input, TimingResult* times);





void printUsage(char* name){
    std::cout << "Usage: " << name << "input.ppm output.ppm --filter <name> [options]\n";
}

options parseCLI(int argc, char* argv[]){
    options opts;

    if(argc < 3){
        printUsage(argv[0]);
        exit(1);
    }

    opts.input = argv[1];
    opts.output = argv[2];

    struct option long_option[] = {
        {"filter", required_argument, 0, 'f'},
        {"radius", required_argument, 0, 'r'},
        {"runs", required_argument, 0, 'n'},
        {"verify", no_argument, 0, 'v'},
        {0, 0, 0, 0}
    };

    int opt;
    int opt_index = 0;

    optind = 3;

    while((opt = getopt_long(argc, argv, "" , long_option, &opt_index)) != -1){
        switch (opt) {
            case 'f':
                opts.filter = optarg;
                break;
            case 'r':
                opts.radius = std::stoi(optarg);
                break;
            case 'n':
                opts.runs = std::stoi(optarg);
                break;
            case 'v':
                opts.verify = true;
                break;
            case '?':
                printUsage(argv[0]);
                exit(1);
        }
    }
    //Do checks 
    if(opts.filter.empty()){
        std::cerr << "--filter is required\n";
        printUsage(argv[0]);
        exit(1);
    }

    if((opts.filter != "drop_red") && (opts.filter != "drop_green") && (opts.filter != "drop_blue") && (opts.filter != "grayscale") &&(opts.filter != "sharpen") && (opts.filter != "blur") && (opts.filter != "sobel_x") && (opts.filter != "sobel_y")){
        std::cerr << "Invalid Filter Name\n Useage: --filter <name>\n Names: drop_red, drop_green, drop_blue, grayscale, sharpen, blur [--radius <size>], sobel_x, sobel_y\n";
        exit(1);
    } 

    return opts;
    
}



int main(int argc, char* argv[]){
    // Parse the command line into the struct opts
    options opts = parseCLI(argc, argv);

    //load image
    ppm::Image input = ppm::read(opts.input);
    ppm::Image output;
 
    if(opts.verify){
        output = verify(opts, input);
        ppm::write(opts.output, output);
        return 0;
    }

    TimingResult times = {};

    for(int i=0; i < opts.runs; i++){

        if(opts.filter == "drop_red"){
            output = apply_drop_red(input, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "drop_green"){ 
            output = apply_drop_green(input, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "drop_blue") {
            output = apply_drop_blue(input, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "grayscale"){
            output = apply_grayscale(input,&times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "sharpen") {
            output = apply_sharpen(input, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "blur") {
            output = apply_blur(input, opts.radius, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "sobel_x") {
            output = apply_sobel_x(input, &times);
            ppm::write(opts.output, output);
        } else if (opts.filter == "sobel_y"){
            output = apply_sobel_y(input, &times);
            ppm::write(opts.output, output);
        }

    }

    printf("Filter: <name here>"); //Need to build filter name 
    std::cout << "Runs: " << opts.runs << "\n";
    printf("Avg H2D: %.3fms \n", times.h2d_ms / opts.runs);
    printf("Avg Kernel: %.3fms \n", times.kernel_ms / opts.runs);
    printf("Avg D2H: %.3fms \n", times.d2h_ms / opts.runs);

    return 0;

}



ppm::Image apply_drop_red(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::drop_red(input, times);
    return output;     
}

ppm::Image apply_drop_green(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::drop_green(input, times);
    return output;     
}

ppm::Image apply_drop_blue(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::drop_blue(input, times);
    return output;     
}

ppm::Image apply_grayscale(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::grayscale(input, times);
    return output;     
}

ppm::Image apply_sharpen(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::sharpen(input, times);
    return output;     
}

ppm::Image apply_blur(ppm::Image input, int radius, TimingResult* times){
    ppm::Image output = imgcuda::blur(input, radius, times);
    return output;     
}

ppm::Image apply_sobel_x(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::sobel_x(input, times);
    return output;     
}

ppm::Image apply_sobel_y(ppm::Image input, TimingResult* times){
    ppm::Image output = imgcuda::sobel_y(input, times);
    return output;     
}

ppm::Image verify(options opts, ppm::Image input){
    int width = input.width;
    int height = input.height;

    ppm::Image gpu_output = ppm::make(width, height);
    ppm::Image cpu_output = ppm::make(width, height);

    TimingResult times = {};

        if(opts.filter == "drop_red"){
            gpu_output = apply_drop_red(input, &times);
            cpu_output = imgreference::cpu_drop_red(input);
        } else if (opts.filter == "drop_green"){ 
            gpu_output = apply_drop_green(input, &times);
            cpu_output = imgreference::cpu_drop_green(input);
        } else if (opts.filter == "drop_blue") {
            gpu_output = apply_drop_blue(input, &times);
            cpu_output = imgreference::cpu_drop_blue(input);
        } else if (opts.filter == "grayscale"){
            gpu_output = apply_grayscale(input,&times);
            cpu_output = imgreference::cpu_grayscale(input);
        } else if (opts.filter == "sharpen") {
            gpu_output = apply_sharpen(input, &times);
            cpu_output = imgreference::cpu_sharpen(input);
        } else if (opts.filter == "blur") {
            gpu_output = apply_blur(input, opts.radius, &times);
            cpu_output = imgreference::cpu_blur(input, opts.radius);
        } else if (opts.filter == "sobel_x") {
            gpu_output = apply_sobel_x(input, &times);
            cpu_output = imgreference::cpu_sobel_x(input);
        } else if (opts.filter == "sobel_y"){
            gpu_output = apply_sobel_y(input, &times);
            cpu_output = imgreference::cpu_sobel_y(input);
        }

        ppm::write(opts.output, gpu_output);

        const unsigned char* gpu_out = ppm::pixels(gpu_output);
        const unsigned char* cpu_out = ppm::pixels(cpu_output);
        


        int mismatch = 0;

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){
                int pixelOffset = row * width + col;
                int rgbOffset = pixelOffset * 3;


                if(gpu_out[rgbOffset] != cpu_out[rgbOffset] && gpu_out[rgbOffset+1] != cpu_out[rgbOffset+1] && gpu_out[rgbOffset+2] != cpu_out[rgbOffset+2]){
                    mismatch++;
                }
            }
        }

        if(mismatch > 0){
            printf("There are no Mismatches between GPU and CPU\n");
        }else {
            printf("There are %d Mismatches between GPU and CPU\n", mismatch);
        }



        return gpu_output;
    }
    


