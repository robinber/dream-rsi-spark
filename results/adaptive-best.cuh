#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int MAX_BLOCKS = 128;
constexpr int THREADS = 256;

__global__ void stage1_kernel(const float* __restrict__ input, float* __restrict__ partials, size_t n) {
    __shared__ float sdata[THREADS];
    float sum = 0.0f;
    
    size_t tid = threadIdx.x;
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    
    for (size_t i = gid; i < n; i += stride) {
        float v = input[i];
        sum += v * v;
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    for (unsigned int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        partials[blockIdx.x] = sdata[0];
    }
}

__global__ void stage2_kernel(const float* __restrict__ partials, float* __restrict__ output, int num_partials) {
    __shared__ float sdata[THREADS];
    float sum = 0.0f;
    
    size_t tid = threadIdx.x;
    
    // Load partials. Note: num_partials is always a multiple of 1, but may be less than THREADS.
    // We ensure that threads beyond num_partials contribute 0.
    if (tid < num_partials) {
        sum = partials[tid];
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    for (unsigned int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[0] = sdata[0];
    }
}

float* get_partial_buffer() {
    static float* d_partials = nullptr;
    if (!d_partials) {
        cudaMalloc(&d_partials, MAX_BLOCKS * sizeof(float));
    }
    return d_partials;
}

} // namespace

inline cudaError_t dream_launch(const float* input, float* output, size_t n, cudaStream_t stream) {
    if (n == 0) {
        // For n=0, the sum is 0. We need to write 0 to output.
        // We can launch a small kernel to do this, or handle it in stage1/2.
        // Stage1 with 1 block, 1 thread? No, stage1 writes to partials[blockIdx.x].
        // If we launch stage1 with 1 block, it writes partials[0]=0.
        // Then stage2 reads partials[0] and writes to output.
        // This works.
        // However, to minimize latency for n=0, we could potentially use a simpler path.
        // But reusing the same kernels is safer and the latency for n=0 is likely negligible compared to large n.
        // Let's just use the general path with max_blocks=1 for n=0? Or just the general path.
        // The general path calculates num_blocks. For n=0, num_blocks should be at least 1 to write the zero.
        // If we launch with 1 block, it works.
    }

    int num_blocks = (n + THREADS - 1) / THREADS;
    if (num_blocks > MAX_BLOCKS) num_blocks = MAX_BLOCKS;
    if (num_blocks < 1) num_blocks = 1;

    float* d_partials = get_partial_buffer();
    if (!d_partials) return cudaGetLastError();

    stage1_kernel<<<num_blocks, THREADS, 0, stream>>>(input, d_partials, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    stage2_kernel<<<1, THREADS, 0, stream>>>(d_partials, output, num_blocks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaSuccess;
}
