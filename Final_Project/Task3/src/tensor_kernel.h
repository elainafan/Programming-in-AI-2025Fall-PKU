#ifndef TENSOR_KERNEL_H
#define TENSOR_KERNEL_H

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "tensor.h"

namespace tensor_kernel {

void sgem(const cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, const int m, const int n, const int k,
          const float alpha, const float beta, const float* A, const float* B, float* C);

__global__ void ones(float* data, size_t size);

void full_connect_forward(const float* input, const float* weight, const float* bias, float* output, size_t batch_size, size_t input_size,
                          size_t output_size);

void full_connect_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
                           float* bias_grad, size_t batch_size, size_t input_size, size_t output_size);

__global__ void im2col(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w);

__global__ void col2im(const float* input, float* output, int C, int H, int W, int KH, int KW, int pad_h, int pad_w, int stride_h,
                       int stride_w, int out_h, int out_w);

void conv_forward(const float* input, const float* weight, const float* bias, float* output, int N, int C, int H, int W, int K, int KH,
                  int KW, int pad_h, int pad_w, int stride_h, int stride_w);

void conv_backward(const float* input, const float* weight, const float* output_grad, float* input_grad, float* weight_grad,
                   float* bias_grad, int N, int C, int H, int W, int K, int KH, int KW, int pad_h, int pad_w, int stride_h, int stride_w);

__global__ void max_pool_forward(const float* input, float* output, int N, int C, int H, int W, int PH, int PW, int stride_h, int stride_w);

__global__ void max_pool_backward(const float* input, const float* output, const float* output_grad, float* input_grad, int N, int C, int H,
                                  int W, int PH, int PW, int stride_h, int stride_w);

void softmax_forward(float* input, float* output, int batch_size, int dim);

__global__ void cross_entropy_forward(const float* input, const float* target, float* loss, int batch_size, int num_classes);

__global__ void cross_entropy_backward(const float* input, const float* target, float* input_grad, int batch_size, int num_classes);

__global__ void element_wise_add_kernel(const float* a, const float* b, float* c, int size);

__global__ void element_wise_sub_kernel(const float* a, const float* b, float* c, int size);

__global__ void element_wise_mul_kernel(const float* a, const float* b, float* c, int size);

__global__ void element_wise_div_kernel(const float* a, const float* b, float* c, int size);

__global__ void scalar_add_kernel(const float* a, float b, float* c, int size);

__global__ void scalar_mul_kernel(const float* a, float b, float* c, int size);

__global__ void element_wise_neg_kernel(const float* a, float* c, int size);

__global__ void element_wise_log_kernel(const float* a, float* c, int size);

__global__ void element_wise_exp_kernel(const float* a, float* c, int size);

__global__ void element_wise_sqrt_kernel(const float* a, float* c, int size);

void matmul(const float* A, const float* B, float* C, int m, int n, int k);

};  // namespace tensor_kernel

#endif
