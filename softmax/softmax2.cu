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

__global__ void softmax_forward_kernel2(float *out, float *inp, int N, int C) {
    extern __shared__ float shared[];

    int bid = blockIdx.x;
    int tid = threadIdx.x;

    float *out_row = out + bid * C;
    float *inp_row = inp + bid * C;

    float maxval = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) {
        maxval = fmax(maxval, inp_row[i]);
    }
    shared[tid] = maxval;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (tid < stride) {
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    maxval = shared[0];
    __syncthreads();

    float sumval = 0.f;
    for (int i = tid; i < C; i += blockDim.x) {
        out_row[i] = expf(inp_row[i] - maxval);
        sumval += out_row[i];
    }
    shared[tid] = sumval;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    sumval = shared[0];
    __syncthreads();

    float norm = 1.f / sumval;
    for (int i = tid; i < C; i += blockDim.x) {
        out_row[i] *= norm;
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
    softmax_forward_kernel2<<<numBlocks, blockSize, blockSize * sizeof(float)>>>(d_out, d_inp, N, C);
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