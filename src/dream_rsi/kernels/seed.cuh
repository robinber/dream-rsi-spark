#pragma once
#include <cuda_runtime.h>
#include <cstddef>

// Contract: enqueue sum(input[i] * input[i]) into output[0] on stream.
// n may be zero. Input is read-only. The output need not be initialized.
__global__ void dream_seed_reduce(const float* input, float* output, size_t n) {
    __shared__ float partial[256];
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float value = input[i];
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[0] = partial[0];
}

inline cudaError_t dream_launch(const float* input, float* output, size_t n,
                               cudaStream_t stream) {
    dream_seed_reduce<<<1, 256, 0, stream>>>(input, output, n);
    return cudaGetLastError();
}
