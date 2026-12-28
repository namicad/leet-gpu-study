#include <cuda_runtime.h>

__global__ void conv2d(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols, int out_rows, int out_cols) {

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(row >= out_rows || col >= out_cols) return;
    
    float sum = 0;
    for(int i = 0; i < kernel_rows; ++i){
        for (int j = 0; j < kernel_cols; ++j){
            sum += input[(row + i) * input_cols + (col + j)] * kernel[i * kernel_cols + j];
        }
    }
    output[row * out_cols + col] = sum;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) {

    int out_rows = input_rows - kernel_rows + 1;
    int out_cols = input_cols - kernel_cols + 1;

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid( (out_cols + threadsPerBlock.x - 1) / threadsPerBlock.x , (out_rows + threadsPerBlock.y - 1) / threadsPerBlock.y );
    conv2d<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_rows, input_cols, kernel_rows, kernel_cols, out_rows, out_cols);
    cudaDeviceSynchronize();
}
