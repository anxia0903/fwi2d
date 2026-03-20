cmake_minimum_required(VERSION 3.20)
project(fwi2d LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default CUDA architectures covering Volta / Turing / Ampere / Ada
set(CMAKE_CUDA_ARCHITECTURES "70;80;86;89" CACHE STRING "CUDA architectures to compile for")

option(FWI2D_BUILD_PYTHON "Build pybind11 Python module" ON)
option(FWI2D_BUILD_TESTS  "Build unit and integration tests" ON)
option(FWI2D_USE_CUFFT    "Use cuFFT for GPU-accelerated filtering (Phase 3)" OFF)

# ============================================================================
# Core static library  (no Python dependency — usable from C++ and Python)
# ============================================================================
add_library(fwi2d_core STATIC
    src/model.cpp
    src/cpml.cpp
    src/filter.cpp
    src/optimizer.cpp
    src/fwi_engine.cpp
    src/data.cpp
    src/device_memory.cpp
    src/kernels/forward_kernels.cu
    src/kernels/backward_kernels.cu
    src/kernels/adjoint_kernels.cu
    src/kernels/gradient_kernels.cu
    src/kernels/border_kernels.cu
    src/kernels/fdtd_driver.cu
)

target_include_directories(fwi2d_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_options(fwi2d_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        -lineinfo
        -Xcompiler=-Wall
    >
    $<$<COMPILE_LANGUAGE:CXX>:
        -Wall -Wextra -Wpedantic
    >
)

if(FWI2D_USE_CUFFT)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(fwi2d_core PUBLIC CUDA::cufft)
    target_compile_definitions(fwi2d_core PRIVATE FWI2D_USE_CUFFT)
endif()

# ============================================================================
# Standalone executable
# ============================================================================
add_executable(fwi2d_run src/main.cpp)
target_link_libraries(fwi2d_run PRIVATE fwi2d_core)

# ============================================================================
# Python bindings (pybind11)
# ============================================================================
if(FWI2D_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(fwi2d_py python/bindings.cpp)
    target_link_libraries(fwi2d_py PRIVATE fwi2d_core)
    set_target_properties(fwi2d_py PROPERTIES OUTPUT_NAME "fwi2d")
endif()

# ============================================================================
# Tests
# ============================================================================
if(FWI2D_BUILD_TESTS)
    find_package(GTest REQUIRED)
    enable_testing()
    add_subdirectory(tests)
endif()
