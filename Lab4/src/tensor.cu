#include "tensor.h"
Tensor::Tensor(std::vector<int> _shape, const TensorDevice _device) : device(_device), shape(std::move(_shape)) {
    int cnt = 1;
    for (const auto p : this->shape) {
        cnt *= p;
    }
    this->data = device_ptr(this->device, cnt);
    this->size = cnt;
}  // 构造时算一遍size，避免后续计算。
Tensor::Tensor(const Tensor& other) : device(other.device), shape(other.shape), data(other.data), size(other.size) {}
Tensor Tensor::gpu() const {
    if (device == TensorDevice::GPU) return Tensor(*this);
    Tensor temp(shape, TensorDevice::GPU);
    temp.data = data.deep_copy(TensorDevice::GPU);
    temp.size = size;
    return temp;
}
Tensor Tensor::cpu() const {
    if (device == TensorDevice::CPU) return Tensor(*this);
    Tensor temp(shape, TensorDevice::CPU);
    temp.data = data.deep_copy(TensorDevice::CPU);
    temp.size = size;
    return temp;
}
TensorDevice Tensor::getDevice() const { return this->device; }
float* Tensor::getRawData() const { return this->data->space; }
std::vector<int> Tensor::getShape() const { return this->shape; }
std::tuple<TensorDevice, Tensor, Tensor> Tensor::onlyDevice(const Tensor& other1, const Tensor& other2) {
    if (!(other1.device == TensorDevice::GPU || other2.device == TensorDevice::GPU)) return {TensorDevice::CPU, other1, other2};
    Tensor other1gpu = other1.gpu();
    Tensor other2gpu = other2.gpu();
    return {TensorDevice::GPU, other1gpu, other2gpu};
}
std::tuple<TensorDevice, Tensor, Tensor, Tensor> Tensor::onlyDevice(const Tensor& other1, const Tensor& other2, const Tensor& other3) {
    bool check = (other1.device == TensorDevice::GPU) || (other2.device == TensorDevice::GPU) || (other3.device == TensorDevice::GPU);
    if (!check) return {TensorDevice::CPU, other1, other2, other3};
    Tensor other1gpu = other1.gpu();
    Tensor other2gpu = other2.gpu();
    Tensor other3gpu = other3.gpu();
    return {TensorDevice::GPU, other1gpu, other2gpu, other3gpu};
}
std::tuple<TensorDevice, Tensor, Tensor, Tensor, Tensor> Tensor::onlyDevice(const Tensor& other1, const Tensor& other2,
                                                                            const Tensor& other3, const Tensor& other4) {
    bool check = (other1.device == TensorDevice::GPU) || (other2.device == TensorDevice::GPU) || (other3.device == TensorDevice::GPU) ||
                 (other4.device == TensorDevice::GPU);
    if (!check) return {TensorDevice::CPU, other1, other2, other3, other4};
    Tensor other1gpu = other1.gpu();
    Tensor other2gpu = other2.gpu();
    Tensor other3gpu = other3.gpu();
    Tensor other4gpu = other4.gpu();
    return {TensorDevice::GPU, other1gpu, other2gpu, other3gpu, other4gpu};
}
void Tensor::print(std::ostream& os, const int depth, const int offset) const {
    if (device == TensorDevice::GPU) {
        Tensor temp = cpu();
        temp.print(os, depth, offset);
        return;
    }
    int step = 1;
    for (int i = depth + 1; i < shape.size(); i++) step *= shape[i];
    if (depth + 1 == shape.size()) {
        os << "[";
        for (int i = 0; i < shape[depth]; i++) {
            if (i == shape[depth] - 1)
                os << std::fixed << std::setprecision(8) << data->space[offset + i];
            else
                os << std::fixed << std::setprecision(8) << data->space[offset + i] << ", ";
        }
        os << "]";
    } else {
        os << "[";
        for (int i = 0; i < shape[depth]; i++) {
            print(os, depth + 1, step * i + offset);
            if (i != shape[depth] - 1) os << "," << std::endl;
        }
        os << "]";
    }
}
std::ostream& operator<<(std::ostream& os, const Tensor& other) {
    other.print(os, 0, 0);
    return os;
}
Tensor Tensor::relu_forward() const {
    Tensor temp(shape, device);
    if (device == TensorDevice::CPU) {
        for (int i = 0; i < size; i++) {
            float v = data->space[i];
            temp.data->space[i] = v > 0.0f ? v : 0.0f;
        }
        return temp;
    }
    Kernel::relu_gpu_forward<<<CudaGetBlocks(size), kCudaThreadsNum>>>(data->space, temp.data->space, size);
    cudaDeviceSynchronize();  // 注意同步
    return temp;
}
Tensor Tensor::sigmoid_forward() const {
    Tensor temp(shape, device);
    if (device == TensorDevice::CPU) {
        for (int i = 0; i < size; i++) {
            temp.data->space[i] = 1.0 / (1.0 + expf(-data->space[i]));
        }
        return temp;
    }
    Kernel::sigmoid_gpu_forward<<<CudaGetBlocks(size), kCudaThreadsNum>>>(data->space, temp.data->space, size);
    cudaDeviceSynchronize();
    return temp;
}
Tensor Tensor::relu_backward(const Tensor& in, const Tensor& grad) {
    auto tem = onlyDevice(in, grad);  // 返回值tuple
    TensorDevice _device = std::get<0>(tem);
    Tensor _in = std::get<1>(tem);
    Tensor _grad = std::get<2>(tem);
    Tensor temp = Tensor(_in.shape, _device);
    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < temp.size; i++) {
            temp.data->space[i] = _in.data->space[i] > 0 ? _grad.data->space[i] : 0;
        }
        return temp;
    }
    Kernel::relu_gpu_backward<<<CudaGetBlocks(_in.size), kCudaThreadsNum>>>(_in.data->space, _grad.data->space, temp.data->space, _in.size);
    cudaDeviceSynchronize();
    return temp;
}
Tensor Tensor::sigmoid_backward(const Tensor& in, const Tensor& grad) {
    auto tem = onlyDevice(in, grad);
    TensorDevice _device = std::get<0>(tem);
    Tensor _in = std::get<1>(tem);
    Tensor _grad = std::get<2>(tem);
    Tensor temp = Tensor(_in.shape, _device);
    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < temp.size; i++) {
            float y = 1.0f / (1.0f + expf(-_in.data->space[i]));
            temp.data->space[i] = _grad.data->space[i] * y * (1.0 - y);
        }
        return temp;
    }
    Kernel::sigmoid_gpu_backward<<<CudaGetBlocks(_in.size), kCudaThreadsNum>>>(_in.data->space, _grad.data->space, temp.data->space,
                                                                               _in.size);
    cudaDeviceSynchronize();
    return temp;
}
__global__ void Kernel::relu_gpu_forward(const float* in, float* out, int size) {
    CUDA_KERNEL_LOOP(i, size) { out[i] = in[i] > 0 ? in[i] : 0; }
}
__global__ void Kernel::relu_gpu_backward(const float* in, const float* grad, float* out, int size) {
    CUDA_KERNEL_LOOP(i, size) { out[i] = in[i] > 0 ? grad[i] : 0; }
}
__global__ void Kernel::sigmoid_gpu_forward(const float* in, float* out, int size) {
    CUDA_KERNEL_LOOP(i, size) { out[i] = 1.0 / (1.0 + expf(-in[i])); }
}
__global__ void Kernel::sigmoid_gpu_backward(const float* in, const float* grad, float* out, int size) {
    CUDA_KERNEL_LOOP(i, size) {
        float y = 1.0f / (1.0f + expf(-in[i]));
        out[i] = grad[i] * y * (1.0f - y);
    }
}