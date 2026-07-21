#include <cstdlib>

#include "tensor.h"

Tensor random_cpu_tensor(const std::vector<int>& shape) {
    Tensor temp(shape, TensorDevice::CPU);
    for (int i = 0; i < temp.size; i++) {
        temp.data->space[i] = 2.0 * (rand() / (double)RAND_MAX);
    }
    return temp;
}
Tensor build_test_tensor_gpu() {
    Tensor temp({2, 3, 4}, TensorDevice::CPU);
    for (int i = 0; i < temp.size; i++) {
        temp.data->space[i] = 2 * ((double)i / temp.size) - 1;
    }
    return temp.gpu();
}
int main() {
    srand(1017);
    Tensor t1 = build_test_tensor_gpu();
    std::cout << "Input Tensor t1 in GPU:" << std::endl;
    std::cout << t1 << std::endl << std::endl;
    Tensor t2 = t1.cpu();
    std::cout << "Input Tensor t1 in CPU:" << std::endl;
    std::cout << t2 << std::endl << std::endl;
    Tensor t3 = t1.relu_cpu_forward();
    std::cout << "ReLU of t1 in GPU:" << std::endl;
    std::cout << t3 << std::endl << std::endl;
    Tensor t4 = t2.relu_cpu_forward();
    std::cout << "ReLU of t1 in CPU:" << std::endl;
    std::cout << t4 << std::endl << std::endl;
    Tensor t5 = t1.sigmoid_cpu_forward();
    std::cout << "Sigmoid of t1 in GPU:" << std::endl;
    std::cout << t5 << std::endl << std::endl;
    Tensor t6 = t2.sigmoid_cpu_forward();
    std::cout << "Sigmoid of t1 in CPU:" << std::endl;
    std::cout << t6 << std::endl << std::endl;
    Tensor grad = random_cpu_tensor(t1.shape);
    Tensor t7 = Tensor::relu_cpu_backward(t1, grad);
    std::cout << "ReLU backward of t1 in GPU:" << std::endl;
    std::cout << t7 << std::endl << std::endl;
    Tensor t8 = Tensor::relu_cpu_backward(t2, grad);
    std::cout << "ReLU backward of t1 in CPU:" << std::endl;
    std::cout << t8 << std::endl << std::endl;
    Tensor t9 = Tensor::sigmoid_cpu_backward(t1, grad);
    std::cout << "Sigmoid backward of t1 in GPU:" << std::endl;
    std::cout << t9 << std::endl << std::endl;
    Tensor t10 = Tensor::sigmoid_cpu_backward(t2, grad);
    std::cout << "Sigmoid backward of t1 in CPU:" << std::endl;
    std::cout << t10 << std::endl << std::endl;
    return 0;
}
