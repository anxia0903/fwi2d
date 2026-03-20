#pragma once

struct GridParams {
    int nz{187}, nx{801}, pml{20};
    int ntz{0}, ntx{0}, ntp{0};  // derived, call compute()
    int ny{1};                    // reserved for 3D extension
    float dz{15.0f}, dx{15.0f};

    void compute() {
        ntz = nz + 2 * pml;
        ntx = nx + 2 * pml;
        ntp = ntz * ntx;
    }
};
