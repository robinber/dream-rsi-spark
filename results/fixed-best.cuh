#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <mutex>

namespace {

// Persistent buffer for partial sums; allocated once, never freed during the run.
// 192 blocks x 256 threads = 49152 threads to better saturate the 48 SMs of GB10.
constexpr int NUM_PARTIALS = 192;
constexpr int THREADS = 256;

__global__ void stage1_kernel(const float* __restrict__ input, float* __restrict__ partials,
                              size_t n) {
    size_t global_id = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    float local_sum = 0.0f;

    for (size_t i = global_id; i < n; i += stride) {
        float v = input[i];
        local_sum += v * v;
    }

    __shared__ float sdata[THREADS];
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    for (unsigned s = THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partials[blockIdx.x] = sdata[0];
    }
}

__global__ void stage2_kernel(const float* __restrict__ partials, float* __restrict__ output,
                              int blocks) {
    __shared__ float sdata[THREADS];
    float local_sum = 0.0f;
    if (threadIdx.x < blocks) {
        local_sum = partials[threadIdx.x];
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    for (unsigned s = THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *output = sdata[0];
    }
}

} // namespace

inline cudaError_t dream_launch(const float* input, float* output, size_t n,
                                cudaStream_t stream) {
    static float* d_partials = nullptr;
    static std::mutex init_mutex;

    if (d_partials == nullptr) {
        std::lock_guard<std::mutex> lock(init_mutex);
        if (d_partials == nullptr) {
            cudaError_t err = cudaMalloc(&d_partials, NUM_PARTIALS * sizeof(float));
            if (err != cudaSuccess) return err;
        }
    }

    int blocks = 1;
    if (n > 4 * THREADS) {
        blocks = (n / 1024 + 1 > NUM_PARTIALS) ? NUM_PARTIALS : (int)(n / 1024 + 1);
    }
    if (blocks < 1) blocks = 1;
    if (blocks > NUM_PARTIALS) blocks = NUM_PARTIALS;

    stage1_kernel<<<blocks, THREADS, 0, stream>>>(input, d_partials, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    stage2_kernel<<<1, THREADS, 0, stream>>>(d_partials, output, blocks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaSuccess;
}