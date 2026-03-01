// imgreference.cpp -- CPU reference implementations of image processing functions.
// These functions are not optimized for performance, but are intended to be correct and easy to understand. 
// They can be used for testing and validation of the GPU implementations in imgcuda.cu.

#include "ppm.h"
#include "imgreference.h"


namespace imgreference {

    ppm::Image cpu_drop_red(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();
        ppm::Image out = ppm::make(width, height);

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){
                int pixelOffset = row * width + col;
                int rgbOffset = pixelOffset * 3;
                
                //unsigned char r = inImage[rgbOffset];
                unsigned char g = inImage[rgbOffset + 1];
                unsigned char b = inImage[rgbOffset + 2];

                outImage[rgbOffset] = 0;
                outImage[rgbOffset+1] = g;
                outImage[rgbOffset+2] = b;   
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }

    ppm::Image cpu_drop_green(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();
        ppm::Image out = ppm::make(width, height);

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){
                int pixelOffset = row * width + col;
                int rgbOffset = pixelOffset * 3;
                
                unsigned char r = inImage[rgbOffset];
                //unsigned char g = inImage[rgbOffset + 1];
                unsigned char b = inImage[rgbOffset + 2];

                outImage[rgbOffset] = r;
                outImage[rgbOffset+1] = 0;
                outImage[rgbOffset+2] = b;   
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }

        ppm::Image cpu_drop_blue(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();
        ppm::Image out = ppm::make(width, height);

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){
                int pixelOffset = row * width + col;
                int rgbOffset = pixelOffset * 3;
                
                unsigned char r = inImage[rgbOffset];
                unsigned char g = inImage[rgbOffset + 1];
                //unsigned char b = inImage[rgbOffset + 2];

                outImage[rgbOffset] = r;
                outImage[rgbOffset+1] = g;
                outImage[rgbOffset+2] = 0;   
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }

        ppm::Image cpu_grayscale(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();
        ppm::Image out = ppm::make(width, height);

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){
                int pixelOffset = row * width + col;
                int rgbOffset = pixelOffset * 3;
                
                unsigned char r = inImage[rgbOffset];
                unsigned char g = inImage[rgbOffset + 1];
                unsigned char b = inImage[rgbOffset + 2];

                outImage[rgbOffset] = 0.21f*r + 0.71f*g + 0.07f*b;
                outImage[rgbOffset+1] = 0.21f*r + 0.71f*g + 0.07f*b;
                outImage[rgbOffset+2] = 0.21f*r + 0.71f*g + 0.07f*b;   
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }


    ppm::Image cpu_blur(ppm::Image in, int radius){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();
        int blurSize = (2 * radius + 1);

        int redVal = 0;
        int greenVal = 0;
        int blueVal = 0;
        int pixels = 0;
        ppm::Image out = ppm::make(width, height);

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){;
                int trueRGBOffset = (row*width+col)*3;

                redVal = greenVal = blueVal = pixels = 0;


                for(int blurRow = -blurSize; blurRow < blurSize + 1; blurRow++){
                    for(int blurCol = -blurSize; blurCol < blurSize + 1; blurCol++){
                        int curRow = row + blurRow;
                        int curCol = col + blurCol;
                        
                        //Verify Pixel is valid
                        if(curCol > -1 && curCol<width && curRow>-1 && curRow < height){
                            int rgbOffset = curRow * width + curCol;
                            int pixelOffset = rgbOffset * 3;

                            redVal += inImage[pixelOffset];
                            greenVal += inImage[pixelOffset + 1];
                            blueVal += inImage[pixelOffset + 2];

                            pixels++;

                        }
                    }
                }
                outImage[trueRGBOffset] = (unsigned char)(redVal/pixels);
                outImage[trueRGBOffset + 1] = (unsigned char)(greenVal/pixels);
                outImage[trueRGBOffset + 2] = (unsigned char)(blueVal/pixels);
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }


    ppm::Image cpu_sharpen(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();

        int redVal = 0;
        int greenVal = 0;
        int blueVal = 0;

        ppm::Image out = ppm::make(width, height);

        int sharpenKernel[3][3] = {
        {0, -1, 0},
        {-1,5,-1},
        {0,-1,0}};

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){;
                int trueRGBOffset = (row*width+col)*3;

                redVal = greenVal = blueVal = 0;


                for(int sharpRow = -1; sharpRow <= 1; sharpRow++){
                    for(int sharpCol = -1; sharpCol <= 1; sharpCol++){
                        int curRow = row + sharpRow;
                        int curCol = col + sharpCol;
                        
                        //Verify Pixel is valid
                        if(curCol > -1 && curCol<width && curRow>-1 && curRow < height){
                            int pixelOffset = curRow * width + curCol;
                            int rgbOffset = pixelOffset * 3;

                            redVal += inImage[rgbOffset] * sharpenKernel[sharpRow + 1][sharpCol + 1];
                            greenVal += inImage[rgbOffset + 1] * sharpenKernel[sharpRow + 1][sharpCol + 1];
                            blueVal += inImage[rgbOffset + 2] * sharpenKernel[sharpRow + 1][sharpCol + 1];
                        }
                    }
                }
                outImage[trueRGBOffset] = (unsigned char)(std::min(255, std::max(0, redVal)));
                outImage[trueRGBOffset + 1] = (unsigned char)(std::min(255, std::max(0, greenVal)));
                outImage[trueRGBOffset + 2] = (unsigned char)(std::min(255, std::max(0, blueVal)));
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }


    ppm::Image cpu_sobel_x(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();

        

        ppm::Image out = ppm::make(width, height);

        int sobelXKernel[3][3] = {
        {-1, 0, 1},
        {-2,0,2},
        {-1,0,1}};

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){;
                int trueRGBOffset = (row*width+col)*3;
                int greyscaleVal = 0;
                


                for(int sobelXRow = -1; sobelXRow <= 1; sobelXRow++){
                    for(int sobelXCol = -1; sobelXCol <= 1; sobelXCol++){

                        //Mirror edges 
                        int curRow = std::min(height-1, std::max(0, row + sobelXRow));
                        int curCol = std::min(width-1,  std::max(0, col + sobelXCol));
                        
                            int pixelOffset = curRow * width + curCol;
                            int rgbOffset = pixelOffset * 3;

                        greyscaleVal += (0.21f*inImage[rgbOffset] + 0.71f*inImage[rgbOffset + 1] + 0.07f*inImage[rgbOffset + 2]) * sobelXKernel[sobelXRow + 1][sobelXCol + 1];

                        
                    }
                }
                outImage[trueRGBOffset] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
                outImage[trueRGBOffset + 1] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
                outImage[trueRGBOffset + 2] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }



        ppm::Image cpu_sobel_y(ppm::Image in){
        int width = in.width;
        int height = in.height;
        int size = in.bytes();

        

        ppm::Image out = ppm::make(width, height);

        int sobelYKernel[3][3] = {
        {-1, -2, -1},
        {0,0,0},
        {1,2,1}};

        const unsigned char* inImage = ppm::pixels(in);
        unsigned char* outImage = ppm::pixels(out);

        for(int row = 0; row < height; row++){
            for(int col = 0; col < width; col++){;
                int trueRGBOffset = (row*width+col)*3;
                int greyscaleVal = 0;
                


                for(int sobelYRow = -1; sobelYRow <= 1; sobelYRow++){
                    for(int sobelYCol = -1; sobelYCol <= 1; sobelYCol++){

                        //Mirror edges 
                        int curRow = std::min(height-1, std::max(0, row + sobelYRow));
                        int curCol = std::min(width-1,  std::max(0, col + sobelYCol));
                        
                            int pixelOffset = curRow * width + curCol;
                            int rgbOffset = pixelOffset * 3;

                        greyscaleVal += (0.21f*inImage[rgbOffset] + 0.71f*inImage[rgbOffset + 1] + 0.07f*inImage[rgbOffset + 2]) * sobelYKernel[sobelYRow + 1][sobelYCol + 1];

                        
                    }
                }
                outImage[trueRGBOffset] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
                outImage[trueRGBOffset + 1] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
                outImage[trueRGBOffset + 2] = (unsigned char)(std::min(255, std::max(0, greyscaleVal)));
            }
        }

        out.data.assign(outImage, outImage + size);
        return out;
    }


}