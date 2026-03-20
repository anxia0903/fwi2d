#pragma once
/*
 * CUDA error checking macros.
 * Wrap every cudaMalloc/cudaMemcpy/cudaMemset with CUDA_CHECK().
 * After every kernel launch, call CUDA_CHECK_KERNEL().
 */
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s:%d  %s\n",                             \
              __FILE__, __LINE__, cudaGetErrorString(_e));                   \
      throw std::runtime_error(cudaGetErrorString(_e));                      \
    }                                                                        \
  } while (0)

#define CUDA_CHECK_KERNEL()                                                  \
  do {                                                                       \
    cudaError_t _e = cudaGetLastError();                                     \
    if (_e != cudaSuccess) {                                                 \
      fprintf(stderr, "Kernel error %s:%d  %s\n",                           \
              __FILE__, __LINE__, cudaGetErrorString(_e));                   \
      throw std::runtime_error(cudaGetErrorString(_e));                      \
    }                                                                        \
  } while (0)
