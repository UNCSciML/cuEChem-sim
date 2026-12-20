#pragma once
// Shared by every CUDA translation unit: ATen/CUDA includes, FP64 dispatch, device helpers.
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_linalg_check_errors.h>
#include <ATen/ops/linalg_solve_ex.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "stats.h"

// The CUDA entry point accepts FP64 only, so kernels are instantiated for double alone.
#define CUECHEM_DISPATCH_FP64(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, AT_DISPATCH_CASE(at::kDouble, __VA_ARGS__))

namespace cuechem::cuda {

constexpr int64_t kMaxSpecies = 16;

template <typename scalar_t>
__device__ scalar_t device_abs(scalar_t value) {
  return value < scalar_t(0) ? -value : value;
}

template <typename scalar_t>
__device__ scalar_t device_max(scalar_t left, scalar_t right) {
  return left > right ? left : right;
}

}  // namespace cuechem::cuda
