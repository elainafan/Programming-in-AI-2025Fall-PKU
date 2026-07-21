#include "tensor.h"
#include "tensor_kernel.h"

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

// ============================================
// Basic Arithmetic Implementations (Added for Task 3)
// ============================================

Tensor Tensor::add(const Tensor& other) const {
    auto tem = onlyDevice(*this, other);
    TensorDevice _device = std::get<0>(tem);
    Tensor _a = std::get<1>(tem);
    Tensor _b = std::get<2>(tem);
    if (_a.size != _b.size) throw std::runtime_error("Shape mismatch in add");

    Tensor res(_a.shape, _device);

    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = _a.data->space[i] + _b.data->space[i];
    } else {
        tensor_kernel::element_wise_add_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(_a.data->space, _b.data->space,
                                                                                             res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::sub(const Tensor& other) const {
    auto tem = onlyDevice(*this, other);
    TensorDevice _device = std::get<0>(tem);
    Tensor _a = std::get<1>(tem);
    Tensor _b = std::get<2>(tem);
    if (_a.size != _b.size) throw std::runtime_error("Shape mismatch in sub");

    Tensor res(_a.shape, _device);

    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = _a.data->space[i] - _b.data->space[i];
    } else {
        tensor_kernel::element_wise_sub_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(_a.data->space, _b.data->space,
                                                                                             res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::mul(const Tensor& other) const {
    auto tem = onlyDevice(*this, other);
    TensorDevice _device = std::get<0>(tem);
    Tensor _a = std::get<1>(tem);
    Tensor _b = std::get<2>(tem);
    if (_a.size != _b.size) throw std::runtime_error("Shape mismatch in mul");

    Tensor res(_a.shape, _device);

    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = _a.data->space[i] * _b.data->space[i];
    } else {
        tensor_kernel::element_wise_mul_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(_a.data->space, _b.data->space,
                                                                                             res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::div(const Tensor& other) const {
    auto tem = onlyDevice(*this, other);
    TensorDevice _device = std::get<0>(tem);
    Tensor _a = std::get<1>(tem);
    Tensor _b = std::get<2>(tem);
    if (_a.size != _b.size) throw std::runtime_error("Shape mismatch in div");

    Tensor res(_a.shape, _device);

    if (_device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = _a.data->space[i] / _b.data->space[i];
    } else {
        tensor_kernel::element_wise_div_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(_a.data->space, _b.data->space,
                                                                                             res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::scalar_add(float other) const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = this->data->space[i] + other;
    } else {
        tensor_kernel::scalar_add_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, other, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}
Tensor Tensor::neg() const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = -this->data->space[i];
    } else {
        tensor_kernel::element_wise_neg_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::log() const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = std::log(this->data->space[i]);
    } else {
        tensor_kernel::element_wise_log_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::exp() const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = std::exp(this->data->space[i]);
    } else {
        tensor_kernel::element_wise_exp_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::sqrt() const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = std::sqrt(this->data->space[i]);
    } else {
        tensor_kernel::element_wise_sqrt_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::matmul(const Tensor& other) const {
    if (this->shape.size() != 2 || other.shape.size() != 2) throw std::runtime_error("Matmul only supports 2D tensors");
    if (this->shape[1] != other.shape[0]) throw std::runtime_error("Shape mismatch in matmul");

    auto tem = onlyDevice(*this, other);
    TensorDevice _device = std::get<0>(tem);
    Tensor _a = std::get<1>(tem);
    Tensor _b = std::get<2>(tem);

    std::vector<int> new_shape = {_a.shape[0], _b.shape[1]};
    Tensor res(new_shape, _device);

    if (_device == TensorDevice::CPU) {
        int m = _a.shape[0];
        int k = _a.shape[1];
        int n = _b.shape[1];
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int l = 0; l < k; ++l) {
                    sum += _a.data->space[i * k + l] * _b.data->space[l * n + j];
                }
                res.data->space[i * n + j] = sum;
            }
        }
    } else {
        int m = _a.shape[0];
        int k = _a.shape[1];
        int n = _b.shape[1];
        tensor_kernel::matmul(_a.data->space, _b.data->space, res.data->space, m, n, k);
        cudaDeviceSynchronize();
    }
    return res;
}

Tensor Tensor::conv2d(const Tensor& weight, const Tensor& bias, int stride_h, int stride_w, int pad_h, int pad_w) const {
    // Check dimensions
    // Input: [N, C_in, H, W]
    // Weight: [C_out, C_in, KH, KW]
    // Bias: [C_out]
    if (this->shape.size() != 4) throw std::runtime_error("Input must be 4D");
    if (weight.shape.size() != 4) throw std::runtime_error("Weight must be 4D");
    if (bias.shape.size() != 1) throw std::runtime_error("Bias must be 1D");
    if (this->shape[1] != weight.shape[1]) throw std::runtime_error("Channel mismatch");
    if (weight.shape[0] != bias.shape[0]) throw std::runtime_error("Bias size mismatch");

    int N = this->shape[0];
    int C = this->shape[1];
    int H = this->shape[2];
    int W = this->shape[3];
    int K = weight.shape[0];
    int KH = weight.shape[2];
    int KW = weight.shape[3];

    int out_h = (H + 2 * pad_h - KH) / stride_h + 1;
    int out_w = (W + 2 * pad_w - KW) / stride_w + 1;

    // ensure device consistency
    // ... skipping strict check for brevity, assuming onlyDevice usage caller or just check
    if (this->device == TensorDevice::CPU) throw std::runtime_error("Conv2d not implemented for CPU");

    Tensor res({N, K, out_h, out_w}, TensorDevice::GPU);

    tensor_kernel::conv_forward(this->data->space, weight.data->space, bias.data->space, res.data->space, N, C, H, W, K, KH, KW, pad_h,
                                pad_w, stride_h, stride_w);
    cudaDeviceSynchronize();
    return res;
}

std::tuple<Tensor, Tensor, Tensor> Tensor::conv2d_backward(const Tensor& input, const Tensor& weight, const Tensor& output_grad,
                                                           int stride_h, int stride_w, int pad_h, int pad_w) {
    // Input sizes
    int N = input.shape[0];
    int C = input.shape[1];
    int H = input.shape[2];
    int W = input.shape[3];
    int K = weight.shape[0];
    int KH = weight.shape[2];
    int KW = weight.shape[3];

    Tensor input_grad(input.shape, TensorDevice::GPU);
    Tensor weight_grad(weight.shape, TensorDevice::GPU);
    Tensor bias_grad({K}, TensorDevice::GPU);

    tensor_kernel::conv_backward(input.data->space, weight.data->space, output_grad.data->space, input_grad.data->space,
                                 weight_grad.data->space, bias_grad.data->space, N, C, H, W, K, KH, KW, pad_h, pad_w, stride_h, stride_w);
    cudaDeviceSynchronize();
    return {input_grad, weight_grad, bias_grad};
}

Tensor Tensor::max_pool2d(int kernel_h, int kernel_w, int stride_h, int stride_w) const {
    if (this->shape.size() != 4) throw std::runtime_error("Input must be 4D");
    if (this->device == TensorDevice::CPU) throw std::runtime_error("MaxPool2d not implemented for CPU");

    int N = this->shape[0];
    int C = this->shape[1];
    int H = this->shape[2];
    int W = this->shape[3];

    // Assuming no padding for now as per kernel interface seen
    int PH = kernel_h;  // In the kernel 'PH/PW' args were acting as kernel size based on logic
    int PW = kernel_w;

    int out_h = (H - PH) / stride_h + 1;
    int out_w = (W - PW) / stride_w + 1;

    Tensor res({N, C, out_h, out_w}, TensorDevice::GPU);

    int total_elements = N * C * out_h * out_w;
    tensor_kernel::max_pool_forward<<<CudaGetBlocks(total_elements), kCudaThreadsNum>>>(this->data->space, res.data->space, N, C, H, W, PH,
                                                                                        PW, stride_h, stride_w);
    cudaDeviceSynchronize();
    return res;
}

Tensor Tensor::max_pool2d_backward(const Tensor& input, const Tensor& output, const Tensor& output_grad, int kernel_h, int kernel_w,
                                   int stride_h, int stride_w) {
    int N = input.shape[0];
    int C = input.shape[1];
    int H = input.shape[2];
    int W = input.shape[3];
    int PH = kernel_h;
    int PW = kernel_w;

    Tensor input_grad(input.shape, TensorDevice::GPU);
    // Initialize input_grad to 0? Kernel does += logic?
    // Let's check kernel: input_grad[...] += ...
    // Yes, we must zero it first.
    cudaMemset(input_grad.data->space, 0, input_grad.size * sizeof(float));

    int out_h = output.shape[2];
    int out_w = output.shape[3];
    int total_elements = N * C * out_h * out_w;

    tensor_kernel::max_pool_backward<<<CudaGetBlocks(total_elements), kCudaThreadsNum>>>(
        input.data->space, output.data->space, output_grad.data->space, input_grad.data->space, N, C, H, W, PH, PW, stride_h, stride_w);
    cudaDeviceSynchronize();
    return input_grad;
}

Tensor Tensor::cross_entropy(const Tensor& target) const {
    // Input (this): [N, num_classes] (Logits)
    // Target: [N] (Indices)
    if (this->shape.size() != 2) throw std::runtime_error("Input must be 2D");
    if (target.shape.size() != 1) throw std::runtime_error("Target must be 1D");
    if (this->shape[0] != target.shape[0]) throw std::runtime_error("Batch size mismatch");
    if (this->device == TensorDevice::CPU) throw std::runtime_error("CrossEntropy not implemented for CPU");

    int N = this->shape[0];
    int num_classes = this->shape[1];

    Tensor probs({N, num_classes}, TensorDevice::GPU);
    tensor_kernel::softmax_forward(this->data->space, probs.data->space, N, num_classes);

    Tensor loss({1}, TensorDevice::GPU);
    cudaMemset(loss.data->space, 0, sizeof(float));  // Initialize loss accumulator

    tensor_kernel::cross_entropy_forward<<<CudaGetBlocks(N), kCudaThreadsNum>>>(probs.data->space, target.data->space, loss.data->space, N,
                                                                                num_classes);
    cudaDeviceSynchronize();
    return loss;
}

Tensor Tensor::cross_entropy_backward(const Tensor& input, const Tensor& target) {
    int N = input.shape[0];
    int num_classes = input.shape[1];

    Tensor probs({N, num_classes}, TensorDevice::GPU);
    tensor_kernel::softmax_forward(input.data->space, probs.data->space, N, num_classes);

    Tensor input_grad(input.shape, TensorDevice::GPU);

    tensor_kernel::cross_entropy_backward<<<CudaGetBlocks(N * num_classes), kCudaThreadsNum>>>(probs.data->space, target.data->space,
                                                                                               input_grad.data->space, N, num_classes);
    cudaDeviceSynchronize();
    return input_grad;
}

Tensor Tensor::flatten() const {
    // Keeps size, changes shape to [size]? Or [N, -1]?
    // Usually PyTorch flatten() -> [N, -1] starting from dim 1?
    // Let's implement full flatten for now: [size] or [1, size]?
    // Typically in MLP: Input [N, C, H, W] -> [N, C*H*W]
    int N = this->shape[0];
    int rest = 1;
    for (size_t i = 1; i < this->shape.size(); ++i) rest *= this->shape[i];

    Tensor res(this->shape, this->device);  // Copy
    // deep copy data
    if (this->device == TensorDevice::CPU)
        memcpy(res.data->space, this->data->space, this->size * sizeof(float));
    else
        cudaMemcpy(res.data->space, this->data->space, this->size * sizeof(float), cudaMemcpyDeviceToDevice);

    res.shape = {N, rest};
    return res;
}

Tensor Tensor::reshape(std::vector<int> new_shape) const {
    int new_size = 1;
    for (int s : new_shape) new_size *= s;
    if (new_size != this->size) throw std::runtime_error("Shape mismatch in reshape");

    Tensor res;
    res.shape = new_shape;
    res.device = this->device;
    res.size = new_size;
    res.data = this->data;
    return res;
}

Tensor Tensor::linear(const Tensor& weight, const Tensor& bias) const {
    // X: [N, InputSize]
    // W: [OutputSize, InputSize]  <-- Assumption based on typical Linear layer weights (e.g. PyTorch)
    // B: [OutputSize]

    // Check dimensions
    if (this->shape.size() != 2) throw std::runtime_error("Input must be 2D");
    if (weight.shape.size() != 2) throw std::runtime_error("Weight must be 2D");
    if (bias.shape.size() != 1) throw std::runtime_error("Bias must be 1D");
    if (this->shape[1] != weight.shape[1]) throw std::runtime_error("InputDim mismatch");
    if (weight.shape[0] != bias.shape[0]) throw std::runtime_error("Bias mismatch");

    if (this->device == TensorDevice::CPU) throw std::runtime_error("Linear not implemented for CPU");

    int N = this->shape[0];
    int input_dim = this->shape[1];
    int output_dim = weight.shape[0];

    Tensor res({N, output_dim}, TensorDevice::GPU);

    tensor_kernel::full_connect_forward(this->data->space, weight.data->space, bias.data->space, res.data->space, N, input_dim, output_dim);
    cudaDeviceSynchronize();
    return res;
}

std::tuple<Tensor, Tensor, Tensor> Tensor::linear_backward(const Tensor& input, const Tensor& weight, const Tensor& output_grad) {
    int N = input.shape[0];
    int input_dim = input.shape[1];
    int output_dim = weight.shape[0];

    Tensor input_grad(input.shape, TensorDevice::GPU);
    Tensor weight_grad(weight.shape, TensorDevice::GPU);
    Tensor bias_grad({output_dim}, TensorDevice::GPU);

    tensor_kernel::full_connect_backward(input.data->space, weight.data->space, output_grad.data->space, input_grad.data->space,
                                         weight_grad.data->space, bias_grad.data->space, N, input_dim, output_dim);
    cudaDeviceSynchronize();
    return {input_grad, weight_grad, bias_grad};
}
Tensor Tensor::scalar_mul(float other) const {
    Tensor res(this->shape, this->device);
    if (this->device == TensorDevice::CPU) {
        for (int i = 0; i < res.size; i++) res.data->space[i] = this->data->space[i] * other;
    } else {
        tensor_kernel::scalar_mul_kernel<<<CudaGetBlocks(res.size), kCudaThreadsNum>>>(this->data->space, other, res.data->space, res.size);
        cudaDeviceSynchronize();
    }
    return res;
}