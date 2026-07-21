#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <stdexcept>

#include "tensor.h"
#include "tensor_kernel.h"

namespace py = pybind11;

py::array_t<float> tensor2numpy(const Tensor& t) {
    py::array_t<float> np(t.getShape());
    float* np_data = np.mutable_data();
    cudaMemcpy(np_data, t.getRawData(), t.size * sizeof(float),
               t.getDevice() == TensorDevice::CPU ? cudaMemcpyHostToHost : cudaMemcpyDeviceToHost);
    return np;
}

Tensor numpy2tensor(py::array_t<float, py::array::c_style | py::array::forcecast> np) {
    std::vector<int> shape;
    shape.reserve(static_cast<std::size_t>(np.ndim()));
    for (py::ssize_t axis = 0; axis < np.ndim(); ++axis) {
        const py::ssize_t extent = np.shape(axis);
        if (extent > std::numeric_limits<int>::max()) {
            throw std::overflow_error("tensor dimension exceeds the supported range");
        }
        shape.push_back(static_cast<int>(extent));
    }
    Tensor t(shape, TensorDevice::GPU);
    cudaMemcpy(t.getRawData(), np.data(), t.size * sizeof(float), cudaMemcpyHostToDevice);
    return t;
}

PYBIND11_MODULE(mytensor, m) {
    py::enum_<TensorDevice>(m, "TensorDevice").value("CPU", TensorDevice::CPU).value("GPU", TensorDevice::GPU).export_values();

    py::class_<Tensor>(m, "Tensor", py::buffer_protocol())
        .def("numpy", &tensor2numpy)
        .def_static("from_numpy", &numpy2tensor)
        .def("getDevice", &Tensor::getDevice)
        .def(py::init<const std::vector<int>&, TensorDevice>(), py::arg("shape"), py::arg("device"))
        .def("shape", &Tensor::getShape)
        .def("gpu", &Tensor::gpu)
        .def("cpu", &Tensor::cpu)
        // Arithmetic bindings
        .def("__add__", &Tensor::add)
        .def("__add__", &Tensor::scalar_add)
        .def("__sub__", &Tensor::sub)
        .def("__mul__", &Tensor::mul)
        .def("__mul__", &Tensor::scalar_mul)
        .def("__rmul__", &Tensor::scalar_mul)
        .def("__truediv__", &Tensor::div)
        .def("__neg__", &Tensor::neg)
        .def("neg", &Tensor::neg)
        .def("log", &Tensor::log)
        .def("exp", &Tensor::exp)
        .def("sqrt", &Tensor::sqrt)
        .def("matmul", &Tensor::matmul)
        .def("__matmul__", &Tensor::matmul)
        .def("conv2d", &Tensor::conv2d)
        .def_static("conv2d_backward", &Tensor::conv2d_backward)
        .def("max_pool2d", &Tensor::max_pool2d)
        .def_static("max_pool2d_backward", &Tensor::max_pool2d_backward)
        .def("cross_entropy", &Tensor::cross_entropy)
        .def_static("cross_entropy_backward", &Tensor::cross_entropy_backward)
        .def("flatten", &Tensor::flatten)
        .def("reshape", &Tensor::reshape)
        .def("linear", &Tensor::linear)
        .def_static("linear_backward", &Tensor::linear_backward)
        // End Arithmetic bindings
        .def("relu_forward", &Tensor::relu_forward)
        .def("sigmoid_forward", &Tensor::sigmoid_forward)
        .def_static("relu_backward", &Tensor::relu_backward)
        .def_static("sigmoid_backward", &Tensor::sigmoid_backward)
        .def("__repr__", [](const Tensor& t) {
            std::string device = t.getDevice() == TensorDevice::CPU ? "CPU" : "GPU";
            std::string shape = "[";
            for (int i = 0; i < t.getShape().size(); i++) {
                shape += std::to_string(t.getShape()[i]);
                if (i != t.getShape().size() - 1) shape += ", ";
            }
            shape += "]";
            return "<Tensor shape=" + shape + " on " + device + ">";
        });

    py::module nn = m.def_submodule("nn");

    nn.def("full_connect_forward", [](const Tensor& input, const Tensor& weight, const Tensor& bias) {
        auto [device, inputgpu, weightgpu, biasgpu] = Tensor::onlyDevice(input, weight, bias);
        if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in full_connect_forward");
        const int batch_size = input.getShape()[0];
        const int input_size = input.getShape()[1];
        const int output_size = weight.getShape()[0];
        Tensor output({batch_size, output_size}, TensorDevice::GPU);
        tensor_kernel::full_connect_forward(inputgpu.getRawData(), weightgpu.getRawData(), biasgpu.getRawData(), output.getRawData(),
                                            batch_size, input_size, output_size);
        return output;
    });

    nn.def("full_connect_backward", [](const Tensor& input, const Tensor& weight, const Tensor& output_grad) {
        auto [device, inputgpu, weightgpu, output_gradgpu] = Tensor::onlyDevice(input, weight, output_grad);
        if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in full_connect_backward");
        const int batch_size = input.getShape()[0];
        const int input_size = input.getShape()[1];
        const int output_size = weight.getShape()[0];
        Tensor input_grad({batch_size, input_size}, TensorDevice::GPU);
        Tensor weight_grad({output_size, input_size}, TensorDevice::GPU);
        Tensor bias_grad({output_size}, TensorDevice::GPU);
        tensor_kernel::full_connect_backward(inputgpu.getRawData(), weightgpu.getRawData(), output_gradgpu.getRawData(),
                                             input_grad.getRawData(), weight_grad.getRawData(), bias_grad.getRawData(), batch_size,
                                             input_size, output_size);
        return std::make_tuple(input_grad, weight_grad, bias_grad);
    });

    nn.def("conv_forward",
           [](const Tensor& image, const Tensor& weight, const Tensor& bias, int pad_h, int pad_w, int stride_h, int stride_w) {
               auto [device, imagegpu, weightgpu, biasgpu] = Tensor::onlyDevice(image, weight, bias);
               if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in conv_forward");
               const int N = image.getShape()[0];
               const int C = image.getShape()[1];
               const int H = image.getShape()[2];
               const int W = image.getShape()[3];
               const int K = weight.getShape()[0];
               const int KH = weight.getShape()[2];
               const int KW = weight.getShape()[3];
               int out_h = (int)((H + 2 * pad_h - KH) / stride_h + 1);
               int out_w = (int)((W + 2 * pad_w - KW) / stride_w + 1);
               Tensor output({N, K, out_h, out_w}, TensorDevice::GPU);
               tensor_kernel::conv_forward(imagegpu.getRawData(), weightgpu.getRawData(), biasgpu.getRawData(), output.getRawData(), N, C,
                                           H, W, K, KH, KW, pad_h, pad_w, stride_h, stride_w);
               return output;
           });

    nn.def("conv_backward",
           [](const Tensor& input, const Tensor& weight, const Tensor& output_grad, int pad_h, int pad_w, int stride_h, int stride_w) {
               auto [device, inputgpu, weightgpu, output_gradgpu] = Tensor::onlyDevice(input, weight, output_grad);
               if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in conv_backward");
               const int N = input.getShape()[0];
               const int C = input.getShape()[1];
               const int H = input.getShape()[2];
               const int W = input.getShape()[3];
               const int K = weight.getShape()[0];
               const int KH = weight.getShape()[2];
               const int KW = weight.getShape()[3];
               Tensor input_grad({N, C, H, W}, TensorDevice::GPU);
               Tensor weight_grad({K, C, KH, KW}, TensorDevice::GPU);
               Tensor bias_grad({K}, TensorDevice::GPU);
               tensor_kernel::conv_backward(inputgpu.getRawData(), weightgpu.getRawData(), output_gradgpu.getRawData(),
                                            input_grad.getRawData(), weight_grad.getRawData(), bias_grad.getRawData(), N, C, H, W, K, KH,
                                            KW, pad_h, pad_w, stride_h, stride_w);
               return std::make_tuple(input_grad, weight_grad, bias_grad);
           });

    nn.def("max_pool_forward", [](const Tensor& input, int PH, int PW, int stride_h, int stride_w) {
        auto inputgpu = input.gpu();
        const int N = input.getShape()[0];
        const int C = input.getShape()[1];
        const int H = input.getShape()[2];
        const int W = input.getShape()[3];
        int out_h = (int)((H - PH) / stride_h + 1);
        int out_w = (int)((W - PW) / stride_w + 1);
        Tensor output({N, C, out_h, out_w}, TensorDevice::GPU);
        tensor_kernel::max_pool_forward<<<CudaGetBlocks(N * C * out_h * out_w), kCudaThreadsNum>>>(
            inputgpu.getRawData(), output.getRawData(), N, C, H, W, PH, PW, stride_h, stride_w);
        return output;
    });

    nn.def("max_pool_backward",
           [](const Tensor& input, const Tensor& output, const Tensor& output_grad, int PH, int PW, int stride_h, int stride_w) {
               auto [device, inputgpu, outputgpu, output_gradgpu] = Tensor::onlyDevice(input, output, output_grad);
               if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in max_pool_backward");
               const int N = input.getShape()[0];
               const int C = input.getShape()[1];
               const int H = input.getShape()[2];
               const int W = input.getShape()[3];
               const int out_h = output.getShape()[2];
               const int out_w = output.getShape()[3];
               Tensor input_grad({N, C, H, W}, TensorDevice::GPU);
               cudaMemset(input_grad.getRawData(), 0, input_grad.size * sizeof(float));
               tensor_kernel::max_pool_backward<<<CudaGetBlocks(N * C * out_h * out_w), kCudaThreadsNum>>>(
                   inputgpu.getRawData(), outputgpu.getRawData(), output_gradgpu.getRawData(), input_grad.getRawData(), N, C, H, W, PH, PW,
                   stride_h, stride_w);
               return input_grad;
           });

    nn.def("softmax_forward", [](const Tensor& input) {
        Tensor inputgpu = input.gpu();
        const int N = input.getShape()[0];
        const int C = input.getShape()[1];
        Tensor output({N, C}, TensorDevice::GPU);
        tensor_kernel::softmax_forward(inputgpu.getRawData(), output.getRawData(), N, C);
        return output;
    });

    nn.def("cross_entropy_forward", [](const Tensor& input, const Tensor& label) {
        auto [device, inputgpu, labelgpu] = Tensor::onlyDevice(input, label);
        if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in cross_entropy_forward");
        const int N = input.getShape()[0];
        const int C = input.getShape()[1];
        float* loss = nullptr;
        cudaMalloc(&loss, sizeof(float));
        cudaMemset(loss, 0, sizeof(float));
        tensor_kernel::cross_entropy_forward<<<CudaGetBlocks(N), kCudaThreadsNum>>>(inputgpu.getRawData(), labelgpu.getRawData(), loss, N,
                                                                                    C);
        float los = 0.0f;
        cudaMemcpy(&los, loss, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(loss);
        return los;
    });

    nn.def("cross_entropy_backward", [](const Tensor& input, const Tensor& label) {
        auto [device, inputgpu, labelgpu] = Tensor::onlyDevice(input, label);
        if (device == TensorDevice::CPU) throw std::runtime_error("invalid tensors for gpu in cross_entropy_backward");
        const int N = input.getShape()[0];
        const int C = input.getShape()[1];
        Tensor input_grad({N, C}, TensorDevice::GPU);
        tensor_kernel::cross_entropy_backward<<<CudaGetBlocks(N * C), kCudaThreadsNum>>>(inputgpu.getRawData(), labelgpu.getRawData(),
                                                                                         input_grad.getRawData(), N, C);
        return input_grad;
    });
}
