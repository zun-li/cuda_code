#include <cuda_runtime.h>
#include <stdio.h>
#include <chrono>

void softmax_forward_cpu(float *out, float *inp, int N, int C) {
    for (int i = 0; i < N; i ++) {
        float *out_row = out + i * C;
        float *inp_row = inp + i * C;

        float maxval = -INFINITY;
        for (int j = 0; j < C; j ++) {
            maxval = fmax(maxval, inp_row[j]);
        }

        float sum = 0.f;
        for (int j = 0; j < C; j ++) {
            out_row[j] = expf(inp_row[j] - maxval);
            sum += out_row[j];
        }

        float norm = 1.f / sum;
        for (int j = 0; j < C; j ++) {
            out_row[j] *= norm;
        }
    }
}

__device__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__global__ void softmax_forward_kernel3(float *out, const float *inp, int N, int C) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    const float *x = inp + idx * C;

    float maxval = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) {
        maxval = fmaxf(maxval, x[i]);
    }
    maxval = warpReduceMax(maxval);

    float offset = __shfl_sync(0xFFFFFFFF, maxval, 0);

    for (int i = tid; i < C; i += blockDim.x) {
        out[idx * C + i] = expf(x[i] - offset);
    }

    x = out + idx * C;
    float sumval = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        sumval += x[i];
    }
    sumval = warpReduceSum(sumval);

    float sum = __shfl_sync(0xFFFFFFFF, sumval, 0);

    for (int i = tid; i < C; i += blockDim.x) {
        out[idx * C + i] = x[i] / sum;
    }
}

bool compare_results(const float *cpu, const float *gpu, int N, int C, float epsilon = 1e-3f) {
    for (int i = 0; i < N * C; ++i) {
        if (fabs(cpu[i] - gpu[i]) > epsilon) {
            printf("Difference at index: %d, CPU = %f, GPU = %f, diff = %f",
                i, cpu[i], gpu[i], fabs(cpu[i] - gpu[i]));
            return false;
        }
    }
    return true;
}

int main() {
    int N = 128;
    int C = 4096;

    int num_elements = N * C;
    float *inp = (float*)malloc(num_elements * sizeof(float));
    float *out_cpu = (float*)malloc(num_elements * sizeof(float));
    float *out_gpu = (float*)malloc(num_elements * sizeof(float));

    for (int i = 0; i < N; i ++) {
        for (int j = 0; j < C; j ++) {
            inp[i * C + j] = float((2 * i + j) % 10);
        }
    }

    auto start_cpu = std::chrono::high_resolution_clock::now();
    softmax_forward_cpu(out_cpu, inp, N, C);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_time = (end_cpu - start_cpu);

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    float *d_inp, *d_out;
    cudaMalloc(&d_inp, sizeof(float) * num_elements);
    cudaMalloc(&d_out, sizeof(float) * num_elements);
    cudaMemcpy(d_inp, inp, num_elements * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(start);
    int blockSize = 32;
    int numBlocks = N;
    softmax_forward_kernel3<<<numBlocks, blockSize>>>(d_out, d_inp, N, C);
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float gpu_time_ms = 0.f;
    cudaEventElapsedTime(&gpu_time_ms, start, end);

    cudaMemcpy(out_gpu, d_out, N * C * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_out);
    cudaFree(d_inp);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    bool success = compare_results(out_cpu, out_gpu, N, C);
    printf("Results match: %s\n", success ? "YES" : "NO");

    printf("CPU time: %f ms\n", cpu_time.count());
    printf("GPU time: %f ms\n", gpu_time_ms);
    printf("Speedup: %fx\n", cpu_time.count() / (gpu_time_ms));

    free(inp);
    free(out_cpu);
    free(out_gpu);

    return 0;
}