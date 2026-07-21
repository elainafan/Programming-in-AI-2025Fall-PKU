#ifndef TENSOR_H
#define TENSOR_H
#include <cuda_runtime.h>
#include <math.h>

#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

// 老师讲的小模板
const int kCudaThreadsNum = 512;
inline int CudaGetBlocks(const int N) { return (N + kCudaThreadsNum - 1) / kCudaThreadsNum; }

#define CUDA_KERNEL_LOOP(i, n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)

enum class TensorDevice { CPU, GPU };

class Device {
public:
    TensorDevice device;
    float* space;
    size_t size;
    Device(TensorDevice _device, size_t _size) : device(_device), size(_size) {
        if (device == TensorDevice::CPU)
            space = new float[size];
        else
            cudaMalloc(&space, size * sizeof(float));
    }
    Device(const Device& other) : device(other.device), space(nullptr), size(other.size) {
        if (device == TensorDevice::CPU) {
            space = new float[size];
            memcpy(space, other.space, size * sizeof(float));
        } else {
            cudaMalloc(&space, size * sizeof(float));
            cudaMemcpy(space, other.space, size * sizeof(float), cudaMemcpyDeviceToDevice);
        }
    }
    ~Device() {
        if (space != nullptr) {
            if (device == TensorDevice::CPU)
                delete[] space;
            else
                cudaFree(space);
        }
    }  // 构造函数与析构函数
};

class device_ptr : public std::shared_ptr<Device> {
public:
    device_ptr(TensorDevice device, size_t size) : std::shared_ptr<Device>(std::make_shared<Device>(device, size)) {}
    device_ptr() = default;
    device_ptr(const device_ptr&) = default;
    device_ptr(device_ptr&&) = default;
    device_ptr& operator=(const device_ptr&) = default;
    device_ptr deep_copy(const TensorDevice device) const {
        const auto self = *this;
        auto result = device_ptr(device, self->size);
        if (device == TensorDevice::CPU && self->device == TensorDevice::CPU)
            memcpy(result->space, self->space, self->size * sizeof(float));
        else if (device == TensorDevice::CPU && self->device == TensorDevice::GPU)
            cudaMemcpy(result->space, self->space, self->size * sizeof(float), cudaMemcpyDeviceToHost);
        else if (device == TensorDevice::GPU && self->device == TensorDevice::CPU)
            cudaMemcpy(result->space, self->space, self->size * sizeof(float), cudaMemcpyHostToDevice);
        else if (device == TensorDevice::GPU && self->device == TensorDevice::GPU)
            cudaMemcpy(result->space, self->space, self->size * sizeof(float), cudaMemcpyDeviceToDevice);
        return result;
    }  // 根据设备类型实现深拷贝
};
// 用智能指针托管底层Device，便于自动析构

class Tensor {
public:
    std::vector<int> shape;
    TensorDevice device;
    device_ptr data;
    int size;
    Tensor() = default;
    Tensor(std::vector<int> _shape, TensorDevice _device);
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) = default;
    ~Tensor() = default;  // 智能指针自动释放了。
    Tensor cpu() const;
    Tensor gpu() const;
    TensorDevice getDevice() const;     // 新增：获取设备类型
    float* getRawData() const;          // 新增：获取设备数据
    std::vector<int> getShape() const;  // 新增：获取数据大小
    static std::tuple<TensorDevice, Tensor, Tensor> onlyDevice(const Tensor& other1,
                                                               const Tensor& other2);  // 如果有一个在GPU上就转为GPU，反之转为CPU。
    static std::tuple<TensorDevice, Tensor, Tensor, Tensor> onlyDevice(
        const Tensor& other1, const Tensor& other2,
        const Tensor& other3);  // 新增：功能与上述相同，只是接受参数改为三个便于重载
    static std::tuple<TensorDevice, Tensor, Tensor, Tensor, Tensor> onlyDevice(
        const Tensor& other1, const Tensor& other2, const Tensor& other3,
        const Tensor& other4);  // 新增：功能与上述相同，只是接受参数改为四个便于重载
    void print(std::ostream& os, const int depth,
               const int offset) const;  // 递归输出，与重载输出运算符结合。
    friend std::ostream& operator<<(std::ostream& os, const Tensor& other);
    Tensor relu_forward() const;
    static Tensor relu_backward(const Tensor& in, const Tensor& grad);
    Tensor sigmoid_forward() const;
    static Tensor sigmoid_backward(const Tensor& in, const Tensor& grad);
};

namespace Kernel {
__global__ void relu_gpu_forward(const float* in, float* out, int size);
__global__ void relu_gpu_backward(const float* in, const float* grad, float* out, int size);
__global__ void sigmoid_gpu_forward(const float* in, float* out, int size);
__global__ void sigmoid_gpu_backward(const float* in, const float* grad, float* out, int size);
}  // namespace Kernel
#endif  // TENSOR_H