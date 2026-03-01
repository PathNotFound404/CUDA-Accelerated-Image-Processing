// imgcuda.cu -- CUDA implementations of image processing functions.
// This file contains the CUDA implementations of the image processing functions declared in imgcuda.h.
// The functions in this file are optimized for performance on NVIDIA GPUs, and may use CUDA-specific features
// such as shared memory, texture memory, and CUDA kernels.
#include "ppm.h"
#include "imgcuda.h"
#include <cstddef>
#include <cstdlib>
#include <cstring>

/*
*******************************************
KERNELS
*******************************************
*/

__global__ void DropRed(const unsigned char* inImage, unsigned char* outImage, int width, int height){
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;


    if(x<width && y<height){
        int pixelOffset = y * width + x;
        int rgbOffset = pixelOffset * 3;
        
        //unsigned char r = inImage[rgbOffset];
        unsigned char g = inImage[rgbOffset + 1];
        unsigned char b = inImage[rgbOffset + 2];

        outImage[rgbOffset] = 0;
        outImage[rgbOffset+1] = g;
        outImage[rgbOffset+2] = b;
    }
}


__global__ void DropGreen(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;


    if(x<width && y<height){
        int pixelOffset = y * width + x;
        int rgbOffset = pixelOffset * 3;
        
        unsigned char r = inImage[rgbOffset];
        //unsigned char g = inImage[rgbOffset + 1];
        unsigned char b = inImage[rgbOffset + 2];

        outImage[rgbOffset] = r;
        outImage[rgbOffset+1] = 0;
        outImage[rgbOffset+2] = b;
    }
}


__global__ void DropBlue(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;


    if(x<width && y<height){
        int pixelOffset = y * width + x;
        int rgbOffset = pixelOffset * 3;
        
        unsigned char r = inImage[rgbOffset];
        unsigned char g = inImage[rgbOffset + 1];
        //unsigned char b = inImage[rgbOffset + 2];

        outImage[rgbOffset] = r;
        outImage[rgbOffset+1] = g;
        outImage[rgbOffset+2] = 0;
    }
}

__global__ void Grayscale(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;


    if(x<width && y<height){
        int grayOffset = y * width + x;
        int rgbOffset = grayOffset * 3;
        
        unsigned char r = inImage[rgbOffset];
        unsigned char g = inImage[rgbOffset + 1];
        unsigned char b = inImage[rgbOffset + 2];

        outImage[rgbOffset] = 0.21f*r + 0.71f*g + 0.07f*b;
        outImage[rgbOffset + 1] = 0.21f*r + 0.71f*g + 0.07f*b;
        outImage[rgbOffset + 2] = 0.21f*r + 0.71f*g + 0.07f*b;
    }
}


__global__ void Blur(const unsigned char* inImage, unsigned char* outImage, int width, int height, int blurSize){

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;


    if(col<width && row<height){
        int redVal = 0;
        int greenVal = 0;
        int blueVal = 0;
        int pixels = 0; 
        int trueRGBOffset = (row*width+col)*3;

        for(int blurRow = -blurSize; blurRow < blurSize + 1; blurRow++){
            for(int blurCol = -blurSize; blurCol < blurSize + 1; blurCol++){
                int curRow = row + blurRow;
                int curCol = col + blurCol;
                
                //Verify Pixel is valid
                if(curCol > -1 && curCol<width && curRow>-1 && curRow < height){
                    int pixelOffset = curRow * width + curCol;
                    int rgbOffset = pixelOffset * 3;

                    redVal += inImage[rgbOffset];
                    greenVal += inImage[rgbOffset + 1];
                    blueVal += inImage[rgbOffset + 2];

                    pixels++;

                }
            }
        }
        outImage[trueRGBOffset] = (unsigned char)(redVal/pixels);
        outImage[trueRGBOffset + 1] = (unsigned char)(greenVal/pixels);
        outImage[trueRGBOffset + 2] = (unsigned char)(blueVal/pixels);
    }
}


__global__ void Sharpen(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    int sharpenKernel[3][3] = {
        {0, -1, 0},
        {-1,5,-1},
        {0,-1,0}};


    if(col<width && row<height){
        int redVal = 0;
        int greenVal = 0;
        int blueVal = 0;
        int trueRGBOffset = (row*width+col)*3;

        for(int blurRow = -1; blurRow <= 1; blurRow++){
            for(int blurCol = -1; blurCol <= 1; blurCol++){
                int curRow = row + blurRow;
                int curCol = col + blurCol;
                
                //Verify Pixel is valid
                if(curCol > -1 && curCol<width && curRow>-1 && curRow < height){
                    int pixelOffset = curRow * width + curCol;
                    int rgbOffset = pixelOffset * 3;

                    redVal += inImage[rgbOffset] * sharpenKernel[blurRow + 1][blurCol + 1];
                    greenVal += inImage[rgbOffset + 1] * sharpenKernel[blurRow + 1][blurCol + 1];
                    blueVal += inImage[rgbOffset + 2] * sharpenKernel[blurRow + 1][blurCol + 1];

                }
            }
        }
        outImage[trueRGBOffset] = (unsigned char)(min(255, max(0, redVal)));
        outImage[trueRGBOffset + 1] = (unsigned char)(min(255, max(0, greenVal)));
        outImage[trueRGBOffset + 2] = (unsigned char)(min(255, max(0, blueVal)));
    }
}


__global__ void SobelX(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    int sobelXKernel[3][3] = {
        {-1, 0, 1},
        {-2,0,2},
        {-1,0,1}};


    if(col<width && row<height){
        int greyscaleVal = 0;
        int trueRGBOffset = (row*width+col)*3;

        for(int blurRow = -1; blurRow <= 1; blurRow++){
            for(int blurCol = -1; blurCol <= 1; blurCol++){
                //Clamp/Mirror the edges
                int curRow = min(height-1, max(0, row + blurRow));
                int curCol = min(width-1,  max(0, col + blurCol));
                
                    int pixelOffset = curRow * width + curCol;
                    int rgbOffset = pixelOffset * 3;

                    greyscaleVal += (0.21f*inImage[rgbOffset] + 0.71f*inImage[rgbOffset + 1] + 0.07f*inImage[rgbOffset + 2]) * sobelXKernel[blurRow + 1][blurCol + 1];

                
            }
        }
        outImage[trueRGBOffset] = (unsigned char)(min(255, max(0, greyscaleVal)));
        outImage[trueRGBOffset + 1] = (unsigned char)(min(255, max(0, greyscaleVal)));
        outImage[trueRGBOffset + 2] = (unsigned char)(min(255, max(0, greyscaleVal)));
    }
}

__global__ void SobelY(const unsigned char* inImage, unsigned char* outImage, int width, int height){

    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    int sharpenKernel[3][3] = {
        {-1, -2, -1},
        {0,0,0},
        {1,2,1}};


    if(col<width && row<height){
        int greyscaleVal = 0;
        int trueRGBOffset = (row*width+col)*3;

        for(int blurRow = -1; blurRow <= 1; blurRow++){
            for(int blurCol = -1; blurCol <= 1; blurCol++){
                //Clamp/Mirror the edges
                int curRow = min(height-1, max(0, row + blurRow));
                int curCol = min(width-1,  max(0, col + blurCol));
                
                    int pixelOffset = curRow * width + curCol;
                    int rgbOffset = pixelOffset * 3;

                    greyscaleVal += (0.21f*inImage[rgbOffset] + 0.71f*inImage[rgbOffset + 1] + 0.07f*inImage[rgbOffset + 2]) * sharpenKernel[blurRow + 1][blurCol + 1];

                
            }
        }
        outImage[trueRGBOffset] = (unsigned char)(min(255, max(0, greyscaleVal)));
        outImage[trueRGBOffset + 1] = (unsigned char)(min(255, max(0, greyscaleVal)));
        outImage[trueRGBOffset + 2] = (unsigned char)(min(255, max(0, greyscaleVal)));
    }
}



/*
*******************************************
FUNCTIONS
*******************************************
*/
namespace imgcuda {
    ppm::Image drop_red(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        DropRed<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    ppm::Image drop_green(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        DropGreen<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    ppm::Image drop_blue(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        DropBlue<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    ppm::Image grayscale(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        Grayscale<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    // int blurSize = (2*radius + 1);
    ppm::Image blur(const ppm::Image& in, int radius, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            int blurSize = (2*radius +1 );
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        Blur<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height, blurSize);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    ppm::Image sharpen(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        Sharpen<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


ppm::Image sobel_x(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        SobelX<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


    ppm::Image sobel_y(const ppm::Image& in, TimingResult* times){
        cudaError_t err = cudaSuccess;

            // Initialize Values
            int height = in.height;
            int width = in.width;
            int size = in.bytes();
            float time = 0;

        // Create Cuda Events
        cudaEvent_t start, stop;

        cudaEventCreate(&start);
        cudaEventCreate(&stop);

            // Allocate an output image
            ppm::Image out = ppm::make(width, height);

            // Make char* for both the in and out images
            const unsigned char* h_inData = ppm::pixels(in);
            unsigned char* h_outData = ppm::pixels(out);

            // Creat and allocated device memory
            unsigned char* d_inData;
            err = cudaMalloc((void **) &d_inData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_inData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            unsigned char* d_outData;
            cudaMalloc((void **) &d_outData, size);

            if(err != cudaSuccess){
                printf("Failed to allocate d_outData on device: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }


            //Copy Memory to the device 

            //Start Timing
            cudaEventRecord(start, 0);

            err =cudaMemcpy(d_inData, h_inData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            cudaMemcpy(d_outData, h_outData, size, cudaMemcpyHostToDevice);
            if(err != cudaSuccess){
                printf("Failed to copy h_inData to d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }

            // End Time
            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&time, start, stop);
            times->h2d_ms += time;

        //int threadsPerBlock = 256;
        //int blocksPerGrid   = ((height*width) + threadsPerBlock - 1) / threadsPerBlock;

        //Setup and run the kernel
        dim3 DimGrid(((width-1)/16 + 1),((height-1)/16 + 1), 1);
        dim3 DimBlock(16,16,1);

        // Time Start
        time = 0;
        cudaEventRecord(start, 0);

        SobelY<<<DimGrid,DimBlock>>>(d_inData, d_outData, width, height);
        
        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);  // This replaces the device synchronize
        cudaEventElapsedTime(&time, start, stop);
        times->kernel_ms += time;

        
        //cudaDeviceSynchronize();


        err = cudaGetLastError();
        if(err != cudaSuccess){
            printf("Failed to launch Kernel: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }


        //Copy out data back to host

        time = 0;
        cudaEventRecord(start, 0);

        cudaMemcpy(h_outData, d_outData, size, cudaMemcpyDeviceToHost);
        if(err != cudaSuccess){
            printf("Failed to copy d_outData to h_outData: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // End Time
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&time, start, stop);
        times->d2h_ms += time;




        //Aissing it back to the correction data type in struct
        out.data.assign(h_outData, h_outData + size);


        //Free Device Memory
        cudaFree(d_inData);
            if(err != cudaSuccess){
                printf("Failed to free d_inData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        cudaFree(d_outData);
            if(err != cudaSuccess){
                printf("Failed to free d_outData: %s\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return out;
    }


}