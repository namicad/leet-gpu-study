#include <cuda_runtime.h>

__global__ void prefix_sum(const float* input, float* output, int N) {
    float sum = 0;
    for(int i=0; i<N; ++i){
        sum += input[i];
        output[i] = sum;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;
    // <<<1,1>>> : 1 block, 1 thread per block
    prefix_sum<<<1,1>>>(input, output, N);
    cudaDeviceSynchronize();
}
