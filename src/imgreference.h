// Similar functions to imgcuda.h, but implemented in CPU code for reference and testing purposes.
//Different namespace.


#include "ppm.h"

namespace imgreference {
    ppm::Image cpu_drop_red(ppm::Image in);
    ppm::Image cpu_drop_green(ppm::Image in);
    ppm::Image cpu_drop_blue(ppm::Image in);
    ppm::Image cpu_grayscale(ppm::Image in);

    ppm::Image cpu_sharpen(ppm::Image in);
    ppm::Image cpu_blur(ppm::Image in, int radius);
    
    ppm::Image cpu_sobel_x(ppm::Image in);
    ppm::Image cpu_sobel_y(ppm::Image in);
}