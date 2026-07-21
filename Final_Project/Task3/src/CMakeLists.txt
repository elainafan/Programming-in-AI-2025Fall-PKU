cmake_minimum_required(VERSION 3.18)
project(Task3Tensor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(PYBIND11_FINDPYTHON ON)

find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_CMAKE_RESULT
    )
    if(NOT PYBIND11_CMAKE_RESULT EQUAL 0)
        message(FATAL_ERROR "pybind11 is unavailable for ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    find_package(pybind11 CONFIG REQUIRED)
endif()
find_package(CUDAToolkit REQUIRED)

pybind11_add_module(mytensor tensor.cu tensornn.cu tensor_kernel.cu)

set_target_properties(
    mytensor
    PROPERTIES
        CUDA_RUNTIME_LIBRARY Shared
        POSITION_INDEPENDENT_CODE ON
)
target_compile_options(
    mytensor
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
)
target_link_libraries(mytensor PRIVATE CUDA::cublas CUDA::curand)

install(TARGETS mytensor DESTINATION .)
