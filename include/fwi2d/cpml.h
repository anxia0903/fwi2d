#pragma once
#include "grid.h"
#include <vector>

struct CpmlParams {
    std::vector<float> a_x, a_x_half, a_z, a_z_half;
    std::vector<float> b_x, b_x_half, b_z, b_z_half;
    std::vector<float> k_x, k_x_half, k_z, k_z_half;
    std::vector<float> d_x, d_x_half, d_z, d_z_half;

    // vp_max: maximum P-wave velocity in model (used for d0 calculation)
    void compute(const GridParams& g, float f0, float t0, float dt, float vp_max);
};
