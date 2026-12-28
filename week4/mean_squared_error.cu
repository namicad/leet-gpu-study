#include <cuda_runtime.h>

__global__ void MSE(const float* predictions, const float* targets, float* mse, int N) {
    int tid = threadIdx.x;
    // calcualte per block
    __shared__ float board[256];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < N){
        float t = (predictions[i] - targets[i]);
        board[tid] = t * t;
    }
    else {
        board[tid] = 0;
    }
    
    __syncthreads();

    if(tid == 0){
        float sum = 0;
        for(int j = 0; j < 256; ++j){
            sum += board[j];
        }
        atomicAdd(&mse[0], sum / (float)N);
    }
}

// predictions, targets, mse are device pointers
extern "C" void solve(const float* predictions, const float* targets, float* mse, int N) {

    cudaMemset(mse, 0, sizeof(float));

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    MSE<<<blocksPerGrid, threadsPerBlock>>>(predictions, targets, mse, N);
    cudaDeviceSynchronize();
}
