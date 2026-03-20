#pragma once
#include "grid.h"
#include <vector>

// CPU-side border checkpoints.
// Uses pinned memory (cudaMallocHost) to enable async H2D/D2H transfers.
struct BorderData {
    float *vx_up{}, *vx_bottom{}, *vx_left{}, *vx_right{};
    float *vz_up{}, *vz_bottom{}, *vz_left{}, *vz_right{};

    // Sizes are: vx_up/bot=(nx+1)*itmax, vx_left/right=(nz-2)*itmax
    //            vz_up/bot= nx   *itmax,  vz_left/right=(nz-1)*itmax
    void allocate_pinned(const GridParams& g, int itmax);
    void free_pinned();
    ~BorderData() { free_pinned(); }

private:
    bool allocated_{false};
};

// All seismograms for all shots stored contiguously: [ns * nx * itmax]
struct SeismogramBank {
    std::vector<float> vx_data, vz_data;
    int ns{}, nx{}, itmax_{};

    void allocate(int ns_, int nx_, int itmax_);
    float*       ptr_vx(int is)       { return vx_data.data() + is * (long long)nx * itmax_; }
    float*       ptr_vz(int is)       { return vz_data.data() + is * (long long)nx * itmax_; }
    const float* ptr_vx(int is) const { return vx_data.data() + is * (long long)nx * itmax_; }
    const float* ptr_vz(int is) const { return vz_data.data() + is * (long long)nx * itmax_; }
};

// Gradient images accumulated across all shots
struct Gradient {
    std::vector<float> lambda_grad, mu_grad;
    std::vector<float> sources_img, receivers_img;
    int ntp{};

    void allocate(int ntp_);
    void zero();
};

// Conjugate gradient optimizer state
struct CGState {
    std::vector<float> grad_vp_prev, dir_vp_prev;
    std::vector<float> grad_vs_prev, dir_vs_prev;
    int iteration{0};

    void allocate(int np);
};
