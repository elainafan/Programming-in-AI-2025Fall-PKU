#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>

#include <cfloat>

#include "tensor_kernel.h"

namespace tensor_kernel {

void sgem(const cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, const int m, const int n, const int k,
          const float alpha, const float beta, const float* A, const float* B, float* C) {
    // Row-Major C = alpha * op(A) * op(B) + beta * C
    // Equivalent to Col-Major C^T = alpha * op(B)^T * op(A)^T + beta * C^T
    // So we call Sgemm with A and B swapped, and parameters adjusted for Col-Major view.

    int lda = (transa == CUBLAS_OP_N) ? k : m;
    int ldb = (transb == CUBLAS_OP_N) ? n : k;
    int ldc = n;

    cublasSgemm(handle, transb, transa, n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc);
}

__global__ void ones(float* data, size_t size) {
    CUDA_KERNEL_LOOP(i, size) { data[i] = 1.0f; }
}

void full_connect_forward(const float* input, const float* weight, const float* bias, float* output, size_t batch_size, size_t input_size,
                          size_t output_size) {
    cublasHandle_t handle;
    cublasCreate(&handle);

    sgem(handle, CUBLAS_OP_N, CUBLAS_OP_T, batch_size, output_size, input_size, 1.0, 0.0, input, weight, output);

    float* temp = nullptr;
    cudaMalloc(&temp, batch_size * sizeof(float));
    ones<<<CudaGetBlocks(batch_size), kCudaThreadsNum>>>(temp, batch_size);

    cudaDeviceSynchronize();

    sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, batch_size, output_size, 1, 1.0, 1.0, temp, bias, output);
    cudaDeviceSynchronize();
    cublasDestroy(handle);
    cudaFree(temp);
}

void full_connect_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
                           float* bias_grad, size_t batch_size, size_t input_size, size_t output_size) {
    cublasHandle_t handle;
    cublasCreate(&handle);

    // 计算input_grad
    sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, batch_size, input_size, output_size, 1.0, 0.0, output_grad, weight, input_grad);

    // 计算weight_grad
    sgem(handle, CUBLAS_OP_T, CUBLAS_OP_N, output_size, input_size, batch_size, 1.0, 0.0, output_grad, input, weight_grad);

    // 计算bias_grad
    float* temp = nullptr;
    cudaMalloc(&temp, batch_size * sizeof(float));
    ones<<<CudaGetBlocks(batch_size), kCudaThreadsNum>>>(temp, batch_size);
    cudaDeviceSynchronize();
    sgem(handle, CUBLAS_OP_T, CUBLAS_OP_N, output_size, 1, batch_size, 1.0, 0.0, output_grad, temp, bias_grad);

    cudaDeviceSynchronize();
    cublasDestroy(handle);
    cudaFree(temp);
}

__global__ void im2col(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w) {
    CUDA_KERNEL_LOOP(index, C * KH * KW * out_h * out_w) {
        int w_out = index % out_w;
        int h_out = (index / out_w) % out_h;
        int k_w = (index / out_w / out_h) % KW;
        int k_h = (index / out_w / out_h / KW) % KH;
        int c = index / out_w / out_h / KW / KH;

        if (c >= C) return;

        int h_in = h_out * stride_h - pad_h + k_h;
        int w_in = w_out * stride_w - pad_w + k_w;

        if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
            output[index] = input[c * H * W + h_in * W + w_in];
        } else {
            output[index] = 0.0f;
        }
    }
    return;
}

__global__ void col2im(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w) {
    CUDA_KERNEL_LOOP(index, C * H * W) {
        int w = index % W;
        int h = (index / W) % H;
        int c = index / W / H;

        if (c >= C) return;

        float val = 0.0f;
        for (int k_h = 0; k_h < KH; ++k_h) {
            for (int k_w = 0; k_w < KW; ++k_w) {
                int h_out = (h + pad_h - k_h);
                int w_out = (w + pad_w - k_w);
                if (h_out % stride_h == 0 && w_out % stride_w == 0) {
                    h_out /= stride_h;
                    w_out /= stride_w;
                    if (h_out >= 0 && h_out < out_h && w_out >= 0 && w_out < out_w) {
                        val += input[c * KH * KW * out_h * out_w + k_h * KW * out_h * out_w + k_w * out_h * out_w + h_out * out_w + w_out];
                    }
                }
            }
        }
        output[index] = val;
    }
    return;
}

void conv_forward(const float* input, const float* weight, const float* bias, float* output, int N, int C, int H, int W, int K, int KH,
                  int KW, int pad_h, int pad_w, int stride_h, int stride_w) {
    int out_h = (int)((H + 2 * pad_h - KH) / stride_h + 1);
    int out_w = (int)((W + 2 * pad_w - KW) / stride_w + 1);

    const int Ck = (int)(C * KH * KW);
    const int out_hw = out_h * out_w;

    cublasHandle_t handle;
    cublasCreate(&handle);

    float* col_buffer = nullptr;
    cudaMalloc(&col_buffer, sizeof(float) * Ck * out_hw);

    float* temp = nullptr;
    cudaMalloc(&temp, sizeof(float) * out_hw);
    ones<<<CudaGetBlocks(out_hw), kCudaThreadsNum>>>(temp, out_hw);
    cudaDeviceSynchronize();

    for (int n = 0; n < (int)N; ++n) {
        const float* in_n = input + n * C * H * W;
        float* out_n = output + n * K * out_hw;

        im2col<<<CudaGetBlocks(Ck * out_hw), kCudaThreadsNum>>>(in_n, col_buffer, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                                out_w);
        cudaDeviceSynchronize();

        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, out_hw, Ck, 1.0f, 0.0f, weight, col_buffer, out_n);

        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, out_hw, 1, 1.0f, 1.0f, bias, temp, out_n);
        cudaDeviceSynchronize();
    }

    cudaFree(temp);
    cudaFree(col_buffer);
    cublasDestroy(handle);
}

void conv_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
                   float* bias_grad, int N, int C, int H, int W, int K, int KH, int KW, int pad_h, int pad_w, int stride_h, int stride_w) {
    int out_h = (int)((H + 2 * pad_h - KH) / stride_h + 1);
    int out_w = (int)((W + 2 * pad_w - KW) / stride_w + 1);

    const int Ck = (int)(C * KH * KW);
    const int out_hw = out_h * out_w;

    cublasHandle_t handle;
    cublasCreate(&handle);

    float* col_buffer = nullptr;
    float* col_grad = nullptr;
    float* temp = nullptr;
    cudaMalloc(&col_buffer, sizeof(float) * Ck * out_hw);
    cudaMalloc(&col_grad, sizeof(float) * Ck * out_hw);
    cudaMalloc(&temp, sizeof(float) * out_hw);
    ones<<<CudaGetBlocks(out_hw), kCudaThreadsNum>>>(temp, out_hw);
    cudaDeviceSynchronize();

    cudaMemset(weight_grad, 0, sizeof(float) * K * Ck);
    cudaMemset(bias_grad, 0, sizeof(float) * K);
    cudaMemset(input_grad, 0, sizeof(float) * N * C * H * W);

    for (int n = 0; n < N; ++n) {
        const float* in_n = input + n * C * H * W;
        const float* dout_n = output_grad + n * K * out_hw;
        float* din_n = input_grad + n * C * H * W;

        im2col<<<CudaGetBlocks(Ck * out_hw), kCudaThreadsNum>>>(in_n, col_buffer, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                                out_w);
        cudaDeviceSynchronize();

        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_T, K, Ck, out_hw, 1.0f, 1.0f, dout_n, col_buffer, weight_grad);
        cudaDeviceSynchronize();

        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, 1, out_hw, 1.0f, 1.0f, dout_n, temp, bias_grad);
        cudaDeviceSynchronize();

        sgem(handle, CUBLAS_OP_T, CUBLAS_OP_N, Ck, out_hw, K, 1.0f, 0.0f, weight, dout_n, col_grad);
        cudaDeviceSynchronize();

        col2im<<<CudaGetBlocks(C * H * W), kCudaThreadsNum>>>(col_grad, din_n, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                              out_w);
        cudaDeviceSynchronize();
    }

    cudaFree(temp);
    cudaFree(col_buffer);
    cudaFree(col_grad);
    cublasDestroy(handle);
}

__global__ void max_pool_forward(const float* input, float* output, int N, int C, int H, int W, int PH, int PW, int stride_h,
                                 int stride_w) {
    int out_h = (int)((H - PH) / stride_h + 1);
    int out_w = (int)((W - PW) / stride_w + 1);
    CUDA_KERNEL_LOOP(index, N * C * out_h * out_w) {
        int w_out = index % out_w;
        int h_out = (index / out_w) % out_h;
        int c = (index / out_w / out_h) % C;
        int n = index / (C * out_h * out_w);

        int h_start = h_out * stride_h;
        int w_start = w_out * stride_w;
        int h_end = min(h_start + PH, H);
        int w_end = min(w_start + PW, W);
        h_start = max(h_start, 0);
        w_start = max(w_start, 0);

        float max_val = -FLT_MAX;
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                float val = input[n * C * H * W + c * H * W + h * W + w];
                max_val = max(max_val, val);
            }
        }
        output[index] = max_val;
    }
    return;
}

__global__ void max_pool_backward(const float* input, const float* output, const float* output_grad, float* input_grad, int N, int C, int H,
                                  int W, int PH, int PW, int stride_h, int stride_w) {
    int out_h = (int)((H - PH) / stride_h + 1);
    int out_w = (int)((W - PW) / stride_w + 1);
    CUDA_KERNEL_LOOP(index, N * C * out_h * out_w) {
        int w_out = index % out_w;
        int h_out = (index / out_w) % out_h;
        int c = (index / out_w / out_h) % C;
        int n = index / (C * out_h * out_w);

        int h_start = h_out * stride_h;
        int w_start = w_out * stride_w;
        int h_end = min(h_start + PH, H);
        int w_end = min(w_start + PW, W);
        h_start = max(h_start, 0);
        w_start = max(w_start, 0);

        float grad_val = output_grad[index];
        float max_val = -FLT_MAX;
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                float val = input[n * C * H * W + c * H * W + h * W + w];
                max_val = max(max_val, val);
            }
        }

        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                float val = input[n * C * H * W + c * H * W + h * W + w];
                input_grad[n * C * H * W + c * H * W + h * W + w] += (val == max_val) ? grad_val : 0.0f;
            }
        }
    }
    return;
}

__global__ void softmax_forward_kernel(float* input, float* output, int batch_size, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch_size) {
        float* row = input + i * dim;
        float* out_row = output + i * dim;

        float max_val = -FLT_MAX;
        for (int j = 0; j < dim; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }

        float sum_exp = 0.0f;
        for (int j = 0; j < dim; ++j) {
            float e = expf(row[j] - max_val);
            out_row[j] = e;
            sum_exp += e;
        }

        for (int j = 0; j < dim; ++j) {
            out_row[j] /= sum_exp;
        }
    }
}

void softmax_forward(float* input, float* output, int batch_size, int dim) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (batch_size + threadsPerBlock - 1) / threadsPerBlock;
    softmax_forward_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, batch_size, dim);
    cudaDeviceSynchronize();
}

__global__ void cross_entropy_forward(const float* input, const float* target, float* loss, int batch_size, int num_classes) {
    CUDA_KERNEL_LOOP(i, batch_size) {
        int label = target[i];
        float temp;
        if (label >= 0 && label < num_classes) {
            float pred = input[i * num_classes + label];
            temp = -logf(fmaxf(pred, 1e-10f));
        } else {
            temp = 0.0f;
        }
        atomicAdd(loss, temp / batch_size);
    }

    return;
}

__global__ void cross_entropy_backward(const float* input, const float* target, float* input_grad, int batch_size, int num_classes) {
    CUDA_KERNEL_LOOP(i, batch_size * num_classes) {
        int n = i / num_classes;
        int c = i % num_classes;
        float grad;
        grad = input[i] - ((target[n] == c) ? 1.0f : 0.0f);
        input_grad[i] = grad / batch_size;
    }

    return;
}

__global__ void element_wise_add_kernel(const float* a, const float* b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] + b[i]; }
}

__global__ void element_wise_sub_kernel(const float* a, const float* b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] - b[i]; }
}

__global__ void element_wise_mul_kernel(const float* a, const float* b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] * b[i]; }
}

__global__ void element_wise_div_kernel(const float* a, const float* b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] / b[i]; }
}

__global__ void scalar_add_kernel(const float* a, float b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] + b; }
}

__global__ void scalar_mul_kernel(const float* a, float b, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = a[i] * b; }
}

__global__ void element_wise_neg_kernel(const float* a, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = -a[i]; }
}

__global__ void element_wise_log_kernel(const float* a, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = logf(a[i]); }
}

__global__ void element_wise_exp_kernel(const float* a, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = expf(a[i]); }
}

__global__ void element_wise_sqrt_kernel(const float* a, float* c, int size) {
    CUDA_KERNEL_LOOP(i, size) { c[i] = sqrtf(a[i]); }
}

void matmul(const float* A, const float* B, float* C, int m, int n, int k) {
    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f;
    float beta = 0.0f;
    // Row-major A(m,k) * B(k,n) = C(m,n)
    // Equivalent to Col-major B(n,k) * A(k,m) = C(n,m)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, n, A, k, &beta, C, n);
    cublasDestroy(handle);
}

};  // namespace tensor_kernel
