#include <cuda_runtime.h>
#include <curand.h>

#include <iomanip>
#include <iostream>

#include "tensor.h"
#include "tensor_kernel.h"

// CUDA 错误检查宏
#define CHECK(call)                                                              \
    {                                                                            \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
            exit(1);                                                             \
        }                                                                        \
    }

// 填充数组为1的核函数，用于反向传播测试
__global__ void fill_ones(float *data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = 1.0f;
}

// 打印数组的辅助函数
void print_array(const char *name, float *data, int size) {
    std::cout << name << ": ";
    for (int i = 0; i < size; ++i) {
        std::cout << std::fixed << std::setprecision(4) << data[i] << " ";
    }
    std::cout << std::endl;
}

// 打印矩阵的辅助函数
void print_matrix(const char *name, float *data, int rows, int cols) {
    std::cout << name << " (" << rows << "x" << cols << "):\n";
    for (int i = 0; i < rows; ++i) {
        std::cout << "  ";
        for (int j = 0; j < cols; ++j) {
            std::cout << std::fixed << std::setprecision(4) << data[i * cols + j] << " ";
        }
        std::cout << std::endl;
    }
}

// 卷积测试
// 参数3x4,使用zero_padding
void test_conv() {
    std::cout << "\n========== Conv Forward & Backward (3x3 kernel, stride=1, "
                 "padding=1) ==========\n";
    // 定义输入输出维度：1x1x3x4 -> 1x1x3x4
    const int H = 3, W = 4, KH = 3, KW = 3;
    const int pad_h = 1, pad_w = 1;

    const int out_h = (H + 2 * pad_h - KH) / 1 + 1;  // 输出高度 = 3
    const int out_w = (W + 2 * pad_w - KW) / 1 + 1;  // 输出宽度 = 4
    const int in_size = H * W;
    const int w_size = KH * KW;
    const int out_size = out_h * out_w;

    float *d_in, *d_w, *d_b, *d_out;
    float *d_in_grad, *d_w_grad, *d_b_grad, *d_out_grad;

    // 分配设备内存
    CHECK(cudaMalloc(&d_in, in_size * sizeof(float)));
    CHECK(cudaMalloc(&d_w, w_size * sizeof(float)));
    CHECK(cudaMalloc(&d_b, sizeof(float)));
    CHECK(cudaMalloc(&d_out, out_size * sizeof(float)));
    CHECK(cudaMalloc(&d_in_grad, in_size * sizeof(float)));
    CHECK(cudaMalloc(&d_w_grad, w_size * sizeof(float)));
    CHECK(cudaMalloc(&d_b_grad, sizeof(float)));
    CHECK(cudaMalloc(&d_out_grad, out_size * sizeof(float)));

    // 使用cuRAND初始化网络参数
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);  // 创建随机数生成器
    curandSetPseudoRandomGeneratorSeed(gen, 123);            // 设置随机数种子保证可重复性
    curandGenerateUniform(gen, d_in, in_size);
    curandGenerateUniform(gen, d_w, w_size);
    curandGenerateUniform(gen, d_b, 1);

    float h_in[12], h_w[9], h_b;
    CHECK(cudaMemcpy(h_in, d_in, in_size * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_w, d_w, w_size * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&h_b, d_b, sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "=== Input Data ===\n";
    print_matrix("Input", h_in, H, W);
    print_matrix("Weight", h_w, KH, KW);
    std::cout << "Bias: " << h_b << std::endl;

    // 卷积前向传播
    tensor_kernel::conv_forward(d_in, d_w, d_b, d_out, 1, 1, H, W, 1, KH, KW, pad_h, pad_w, 1, 1);

    // 将前向输出拷贝回主机并打印
    float h_out[12];
    CHECK(cudaMemcpy(h_out, d_out, out_size * sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "\n=== Forward Propagation Result ===\n";
    print_matrix("Forward Output", h_out, out_h, out_w);

    std::cout << "\n=== Backward Propagation ===\n";
    // 设置输出梯度为全1
    fill_ones<<<1, 256>>>(d_out_grad, out_size);
    cudaDeviceSynchronize();

    tensor_kernel::conv_backward(d_in, d_w, d_out_grad, d_in_grad, d_w_grad, d_b_grad, 1, 1, H, W, 1, KH, KW, pad_h, pad_w, 1, 1);
    // 将反向传播梯度拷贝回主机并打印
    float h_in_grad[12], h_w_grad[9], h_b_grad;
    CHECK(cudaMemcpy(h_in_grad, d_in_grad, in_size * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_w_grad, d_w_grad, w_size * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&h_b_grad, d_b_grad, sizeof(float), cudaMemcpyDeviceToHost));

    print_matrix("Input Grad", h_in_grad, H, W);
    print_matrix("Weight Grad", h_w_grad, KH, KW);
    std::cout << "Bias Grad: " << h_b_grad << std::endl;

    cudaFree(d_in);
    cudaFree(d_w);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaFree(d_in_grad);
    cudaFree(d_w_grad);
    cudaFree(d_b_grad);
    cudaFree(d_out_grad);
    curandDestroyGenerator(gen);
}

// 全连接测试函数
// 参数3x2
void test_fc() {
    std::cout << "\n========== FullConnect Forward & Backward (2x3 -> 2x2) "
                 "==========\n";
    const int batch = 2, in_dim = 3, out_dim = 2;
    float *d_in, *d_w, *d_b, *d_out;
    float *d_in_grad, *d_w_grad, *d_b_grad, *d_out_grad;

    CHECK(cudaMalloc(&d_in, batch * in_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_w, out_dim * in_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_b, out_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_out, batch * out_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_in_grad, batch * in_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_w_grad, out_dim * in_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_b_grad, out_dim * sizeof(float)));
    CHECK(cudaMalloc(&d_out_grad, batch * out_dim * sizeof(float)));

    // 使用cuRAND初始化网络参数
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen,
                                       456);  // 固定随机数种子
    curandGenerateUniform(gen, d_in, batch * in_dim);
    curandGenerateUniform(gen, d_w, out_dim * in_dim);
    curandGenerateUniform(gen, d_b, out_dim);

    float h_in[6], h_w[6], h_b[2];
    CHECK(cudaMemcpy(h_in, d_in, batch * in_dim * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_w, d_w, out_dim * in_dim * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_b, d_b, out_dim * sizeof(float), cudaMemcpyDeviceToHost));

    print_matrix("Input", h_in, batch, in_dim);
    print_matrix("Weight", h_w, out_dim, in_dim);
    print_array("Bias", h_b, out_dim);

    // 全连接层前向传播
    tensor_kernel::full_connect_forward(d_in, d_w, d_b, d_out, batch, in_dim, out_dim);
    // 将前向输出拷贝回主机并打印
    float h_out[4];
    CHECK(cudaMemcpy(h_out, d_out, batch * out_dim * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Forward Output", h_out, batch, out_dim);

    // 全连接层反向传播，梯度全设为1模拟
    fill_ones<<<1, 256>>>(d_out_grad, batch * out_dim);
    cudaDeviceSynchronize();
    tensor_kernel::full_connect_backward(d_in, d_w, d_out_grad, d_in_grad, d_w_grad, d_b_grad, batch, in_dim, out_dim);

    // 将反向传播结果拷贝回主机并打印
    float h_in_grad[6], h_w_grad[6], h_b_grad[2];
    CHECK(cudaMemcpy(h_in_grad, d_in_grad, batch * in_dim * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_w_grad, d_w_grad, out_dim * in_dim * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_b_grad, d_b_grad, out_dim * sizeof(float), cudaMemcpyDeviceToHost));

    print_matrix("Input Grad", h_in_grad, batch, in_dim);
    print_matrix("Weight Grad", h_w_grad, out_dim, in_dim);
    print_array("Bias Grad", h_b_grad, out_dim);

    cudaFree(d_in);
    cudaFree(d_w);
    cudaFree(d_b);
    cudaFree(d_out);
    cudaFree(d_in_grad);
    cudaFree(d_w_grad);
    cudaFree(d_b_grad);
    cudaFree(d_out_grad);
    curandDestroyGenerator(gen);
}

// 最大池化测试
// 参数4x4
void test_pool() {
    std::cout << "\n========== MaxPool Forward & Backward (2x2 kernel, "
                 "stride=2) ==========\n";

    const int H = 4, W = 4, KH = 2, KW = 2;
    const int out_h = 2, out_w = 2;

    float *d_in, *d_out, *d_in_grad, *d_out_grad;

    CHECK(cudaMalloc(&d_in, H * W * sizeof(float)));
    CHECK(cudaMalloc(&d_out, out_h * out_w * sizeof(float)));
    CHECK(cudaMalloc(&d_in_grad, H * W * sizeof(float)));
    CHECK(cudaMalloc(&d_out_grad, out_h * out_w * sizeof(float)));
    CHECK(cudaMemset(d_in_grad, 0, H * W * sizeof(float)));

    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 789);
    curandGenerateUniform(gen, d_in, H * W);

    float h_in[16];
    CHECK(cudaMemcpy(h_in, d_in, H * W * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Input", h_in, H, W);

    // 最大池化前向传播
    tensor_kernel::max_pool_forward<<<1, 256>>>(d_in, d_out, 1, H, W, KH, KW, 2, 2, out_h, out_w);
    cudaDeviceSynchronize();

    // 将前向输出拷贝回主机并打印
    float h_out[4];
    CHECK(cudaMemcpy(h_out, d_out, out_h * out_w * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Forward Output", h_out, out_h, out_w);

    // 最大池化反向传播
    fill_ones<<<1, 256>>>(d_out_grad, out_h * out_w);
    cudaDeviceSynchronize();

    tensor_kernel::max_pool_backward<<<1, 256>>>(d_in, d_out, d_out_grad, d_in_grad, 1, H, W, KH, KW, 2, 2, out_h, out_w);
    cudaDeviceSynchronize();

    // 将反向传播梯度拷贝回主机并打印
    float h_in_grad[16];
    CHECK(cudaMemcpy(h_in_grad, d_in_grad, H * W * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Input Grad", h_in_grad, H, W);

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_in_grad);
    cudaFree(d_out_grad);
    curandDestroyGenerator(gen);
}

// softmax测试
// 参数2x3
void test_softmax() {
    std::cout << "\n========== Softmax Forward (2x3) ==========\n";
    const int batch = 2, dim = 3;

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, batch * dim * sizeof(float)));
    CHECK(cudaMalloc(&d_out, batch * dim * sizeof(float)));

    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 1011);
    curandGenerateUniform(gen, d_in, batch * dim);

    float h_in[6];
    CHECK(cudaMemcpy(h_in, d_in, batch * dim * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Input", h_in, batch, dim);

    // Softmax前向传播
    tensor_kernel::softmax_forward(d_in, d_out, batch, dim);

    // 将前向输出拷贝回主机并打印
    float h_out[6];
    CHECK(cudaMemcpy(h_out, d_out, batch * dim * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Forward Output", h_out, batch, dim);
    // 验证每行和为1
    std::cout << "Row sums: " << (h_out[0] + h_out[1] + h_out[2]) << ", " << (h_out[3] + h_out[4] + h_out[5]) << std::endl;

    cudaFree(d_in);
    cudaFree(d_out);
    curandDestroyGenerator(gen);
}

// 交叉熵测试
// 参数2x3
void test_cross_entropy() {
    std::cout << "\n========== CrossEntropy Forward & Backward (2x3) ==========\n";
    const int batch = 2, classes = 3;

    float *d_in, *d_loss, *d_grad;
    int *d_target;
    CHECK(cudaMalloc(&d_in, batch * classes * sizeof(float)));
    CHECK(cudaMalloc(&d_target, batch * sizeof(int)));
    CHECK(cudaMalloc(&d_loss, sizeof(float)));
    CHECK(cudaMalloc(&d_grad, batch * classes * sizeof(float)));
    CHECK(cudaMemset(d_loss, 0, sizeof(float)));

    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 1213);
    curandGenerateUniform(gen, d_in, batch * classes);

    // 调用softmax的前向传播
    tensor_kernel::softmax_forward(d_in, d_in, batch, classes);

    // 将输出拷贝到设备并打印
    float h_in[6];
    CHECK(cudaMemcpy(h_in, d_in, batch * classes * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Input (after softmax)", h_in, batch, classes);

    // 设置目标标签并拷贝到设备
    int h_target[2] = {0, 2};
    std::cout << "Target: [" << h_target[0] << ", " << h_target[1] << "]" << std::endl;
    CHECK(cudaMemcpy(d_target, h_target, batch * sizeof(int), cudaMemcpyHostToDevice));

    // 执行交叉熵前向传播
    tensor_kernel::cross_entropy_forward<<<1, 256>>>(d_in, d_target, d_loss, batch, classes);
    cudaDeviceSynchronize();

    // 将损失拷贝回主机并打印
    float h_loss;
    CHECK(cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "Forward Loss: " << h_loss << std::endl;

    // 执行交叉熵反向传播
    tensor_kernel::cross_entropy_backward<<<1, 256>>>(d_in, d_target, d_grad, batch, classes);
    cudaDeviceSynchronize();

    // 将梯度拷贝回主机并打印
    float h_grad[6];
    CHECK(cudaMemcpy(h_grad, d_grad, batch * classes * sizeof(float), cudaMemcpyDeviceToHost));
    print_matrix("Backward Gradient", h_grad, batch, classes);

    cudaFree(d_in);
    cudaFree(d_target);
    cudaFree(d_loss);
    cudaFree(d_grad);
    curandDestroyGenerator(gen);
}

int main() {
    test_fc();             // 全连接层测试
    test_conv();           // 卷积层测试
    test_pool();           // 最大池化测试
    test_softmax();        // Softmax测试
    test_cross_entropy();  // 交叉熵测试
    return 0;
}
