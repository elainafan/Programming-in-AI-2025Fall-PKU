#ifndef TENSOR_KERNEL_H
#define TENSOR_KERNEL_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>

#include "tensor.h"

namespace tensor_kernel {

inline void sgem(const cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, const int m, const int n, const int k,
                 const float alpha, const float beta, const float* A, const float* B, float* C) {
    float alpha_local = 1.0;
    float beta_local = 0.0;

    float* temp = nullptr;
    cudaMalloc(&temp, m * n * sizeof(float));
    cudaMemcpy(temp, C, m * n * sizeof(float), cudaMemcpyDeviceToDevice);

    cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, m, n, &alpha_local, C, n, &beta_local, C, n, temp, m);

    alpha_local = alpha;
    beta_local = beta;

    cublasSgemm(handle, (transa == CUBLAS_OP_N) ? CUBLAS_OP_T : CUBLAS_OP_N, (transb == CUBLAS_OP_N) ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k,
                &alpha_local, A, (transa == CUBLAS_OP_N) ? k : m, B, (transb == CUBLAS_OP_N) ? n : k, &beta_local, temp, m);

    alpha_local = 1.0;
    beta_local = 0.0;

    cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, n, m, &alpha_local, temp, m, &beta_local, temp, m, C, n);

    return;
}  // 实现矩阵AxB=C，接受系数参数与矩阵是否转置参数

__global__ void ones(float* data, size_t size) {
    CUDA_KERNEL_LOOP(i, size) { data[i] = 1.0f; }
}  // 实现全1矩阵，便于后续调用

inline void full_connect_forward(const float* input, const float* weight, const float* bias, float* output, size_t batch_size,
                                 size_t input_size, size_t output_size) {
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
}  // 实现全连接层正向传播

inline void full_connect_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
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
}  // 实现全连接层反向传播

__global__ void im2col(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w) {
    CUDA_KERNEL_LOOP(index, C * KH * KW * out_h * out_w) {
        int w_out = index % out_w;
        int h_out = (index / out_w) % out_h;
        int k_w = (index / out_w / out_h) % KW;
        int k_h = (index / out_w / out_h / KW) % KH;
        int c = index / out_w / out_h / KW / KH;

        // 计算在原始输入图像中的位置（考虑padding）
        int h_in = h_out * stride_h - pad_h + k_h;
        int w_in = w_out * stride_w - pad_w + k_w;

        // Zero-padding: 边界外填充0，边界内取实际值
        if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
            output[index] = input[c * H * W + h_in * W + w_in];
        } else {
            output[index] = 0.0f;  // padding区域填充0
        }
    }
    return;
}  // 实现im2col

__global__ void col2im(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w) {
    CUDA_KERNEL_LOOP(index, C * H * W) {
        int w = index % W;
        int h = (index / W) % H;
        int c = index / W / H;

        float val = 0.0f;
        // 遍历所有可能对当前位置有贡献的卷积核位置
        for (int k_h = 0; k_h < KH; ++k_h) {
            for (int k_w = 0; k_w < KW; ++k_w) {
                int h_out = (h + pad_h - k_h);
                int w_out = (w + pad_w - k_w);
                // 检查是否能被步长整除（对齐到有效的输出位置）
                if (h_out % stride_h == 0 && w_out % stride_w == 0) {
                    h_out /= stride_h;
                    w_out /= stride_w;
                    // 检查输出位置是否在有效范围内
                    if (h_out >= 0 && h_out < out_h && w_out >= 0 && w_out < out_w) {
                        // 累加来自所有卷积核位置的梯度
                        val += input[c * KH * KW * out_h * out_w + k_h * KW * out_h * out_w + k_w * out_h * out_w + h_out * out_w + w_out];
                    }
                }
            }
        }
        output[index] = val;
    }
    return;
}  // 实现col2im

inline void conv_forward(const float* input, const float* weight, const float* bias, float* output, int N, int C, int H, int W, int K,
                         int KH, int KW, int pad_h, int pad_w, int stride_h, int stride_w) {
    int out_h = (int)((H + 2 * pad_h - KH) / stride_h + 1);
    int out_w = (int)((W + 2 * pad_w - KW) / stride_w + 1);

    const int Ck = (int)(C * KH * KW);
    const int out_hw = out_h * out_w;

    cublasHandle_t handle;
    cublasCreate(&handle);

    // 临时缓冲 im2col
    float* col_buffer = nullptr;
    cudaMalloc(&col_buffer, sizeof(float) * Ck * out_hw);

    // 用于加bias的ones向量
    float* temp = nullptr;
    cudaMalloc(&temp, sizeof(float) * out_hw);
    ones<<<CudaGetBlocks(out_hw), kCudaThreadsNum>>>(temp, out_hw);
    cudaDeviceSynchronize();

    // 对每张图片进行卷积操作
    for (int n = 0; n < (int)N; ++n) {
        const float* in_n = input + n * C * H * W;
        float* out_n = output + n * K * out_hw;  // N x K x out_h x out_w

        // Im2col变换
        im2col<<<CudaGetBlocks(Ck * out_hw), kCudaThreadsNum>>>(in_n, col_buffer, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                                out_w);
        cudaDeviceSynchronize();

        // 矩阵乘法
        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, out_hw, Ck, 1.0f, 0.0f, weight, col_buffer, out_n);

        // 添加偏置
        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, out_hw, 1, 1.0f, 1.0f, bias, temp, out_n);
        cudaDeviceSynchronize();
    }

    cudaFree(temp);
    cudaFree(col_buffer);
    cublasDestroy(handle);
}  // 卷积前向传播，实现了并非简单3x3而是可自定义的卷积

inline void conv_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
                          float* bias_grad, int N, int C, int H, int W, int K, int KH, int KW, int pad_h, int pad_w, int stride_h,
                          int stride_w) {
    int out_h = (int)((H + 2 * pad_h - KH) / stride_h + 1);
    int out_w = (int)((W + 2 * pad_w - KW) / stride_w + 1);

    const int Ck = (int)(C * KH * KW);
    const int out_hw = out_h * out_w;

    cublasHandle_t handle;
    cublasCreate(&handle);

    // 临时缓冲
    float* col_buffer = nullptr;  // Ck x out_hw
    float* col_grad = nullptr;    // Ck x out_hw
    float* temp = nullptr;        // out_hw
    cudaMalloc(&col_buffer, sizeof(float) * Ck * out_hw);
    cudaMalloc(&col_grad, sizeof(float) * Ck * out_hw);
    cudaMalloc(&temp, sizeof(float) * out_hw);
    ones<<<CudaGetBlocks(out_hw), kCudaThreadsNum>>>(temp, out_hw);
    cudaDeviceSynchronize();

    // 初始化梯度为 0
    cudaMemset(weight_grad, 0, sizeof(float) * K * Ck);
    cudaMemset(bias_grad, 0, sizeof(float) * K);
    cudaMemset(input_grad, 0, sizeof(float) * N * C * H * W);

    // 对batch中的每张图片计算梯度
    for (int n = 0; n < N; ++n) {
        const float* in_n = input + n * C * H * W;
        const float* dout_n = output_grad + n * K * out_hw;
        float* din_n = input_grad + n * C * H * W;

        // 对输入做im2col变换（用于计算weight_grad）
        im2col<<<CudaGetBlocks(Ck * out_hw), kCudaThreadsNum>>>(in_n, col_buffer, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                                out_w);
        cudaDeviceSynchronize();

        // 计算权重梯度
        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_T, K, Ck, out_hw, 1.0f, 1.0f, dout_n, col_buffer, weight_grad);
        cudaDeviceSynchronize();

        // 计算偏置梯度
        sgem(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, 1, out_hw, 1.0f, 1.0f, dout_n, temp, bias_grad);
        cudaDeviceSynchronize();

        // 计算列矩阵梯度
        sgem(handle, CUBLAS_OP_T, CUBLAS_OP_N, Ck, out_hw, K, 1.0f, 0.0f, weight, dout_n, col_grad);
        cudaDeviceSynchronize();

        // Col2im变换得到输入梯度
        col2im<<<CudaGetBlocks(C * H * W), kCudaThreadsNum>>>(col_grad, din_n, C, H, W, KH, KW, pad_h, pad_w, stride_h, stride_w, out_h,
                                                              out_w);
        cudaDeviceSynchronize();
    }

    cudaFree(temp);
    cudaFree(col_buffer);
    cudaFree(col_grad);
    cublasDestroy(handle);
}  // 实现卷积反向传播，可自定义参数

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
}  // 实现最大池化正向传播，可自定义池化核大小及步长
// 新增：实现批量处理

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

        // 找出当前池化核最大值
        float grad_val = output_grad[index];
        float max_val = -FLT_MAX;
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                float val = input[n * C * H * W + c * H * W + h * W + w];
                max_val = max(max_val, val);
            }
        }

        // 反向传播
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                float val = input[n * C * H * W + c * H * W + h * W + w];
                input_grad[n * C * H * W + c * H * W + h * W + w] += (val == max_val) ? grad_val : 0.0f;
            }
        }
    }
    return;
}  // 实现最大池化反向传播，可自定义池化核大小与步长
// 新增：实现批量处理

inline void softmax_forward(float* input, float* output, int batch_size, int dim) {
    for (int i = 0; i < batch_size; ++i) {
        float* row = input + i * dim;
        float* out_row = output + i * dim;

        float max_val = thrust::reduce(thrust::device, row, row + dim, -FLT_MAX, thrust::maximum<float>());

        thrust::transform(thrust::device, row, row + dim, out_row, [max_val] __device__(float x) { return expf(x - max_val); });

        auto sum_exp = thrust::reduce(thrust::device, out_row, out_row + dim, 0.0f, thrust::plus<float>());
        thrust::transform(thrust::device, out_row, out_row + dim, out_row, [sum_exp] __device__(float x) { return x / sum_exp; });
    }

    return;
}  // 实现softmax正向传播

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
}  // 实现交叉熵正向传播

__global__ void cross_entropy_backward(const float* input, const float* target, float* input_grad, int batch_size, int num_classes) {
    CUDA_KERNEL_LOOP(i, batch_size * num_classes) {
        int n = i / num_classes;
        int c = i % num_classes;
        float grad;
        grad = input[i] - ((target[n] == c) ? 1.0f : 0.0f);
        input_grad[i] = grad / batch_size;
    }

    return;
}  // 实现交叉熵反向传播

};  // namespace tensor_kernel

#endif
