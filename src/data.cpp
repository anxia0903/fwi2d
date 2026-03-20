#include "fwi2d/data.h"
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>

// ---- BorderData ----

void BorderData::allocate_pinned(const GridParams& g, int itmax) {
    if (allocated_) return;
    const int nx = g.nx, nz = g.nz;
    cudaMallocHost(&vx_up,     sizeof(float) * (nx + 1) * itmax);
    cudaMallocHost(&vx_bottom, sizeof(float) * (nx + 1) * itmax);
    cudaMallocHost(&vx_left,   sizeof(float) * (nz - 2) * itmax);
    cudaMallocHost(&vx_right,  sizeof(float) * (nz - 2) * itmax);
    cudaMallocHost(&vz_up,     sizeof(float) * nx * itmax);
    cudaMallocHost(&vz_bottom, sizeof(float) * nx * itmax);
    cudaMallocHost(&vz_left,   sizeof(float) * (nz - 1) * itmax);
    cudaMallocHost(&vz_right,  sizeof(float) * (nz - 1) * itmax);
    allocated_ = true;
}

void BorderData::free_pinned() {
    if (!allocated_) return;
    cudaFreeHost(vx_up);     cudaFreeHost(vx_bottom);
    cudaFreeHost(vx_left);   cudaFreeHost(vx_right);
    cudaFreeHost(vz_up);     cudaFreeHost(vz_bottom);
    cudaFreeHost(vz_left);   cudaFreeHost(vz_right);
    vx_up = vx_bottom = vx_left = vx_right = nullptr;
    vz_up = vz_bottom = vz_left = vz_right = nullptr;
    allocated_ = false;
}

// ---- SeismogramBank ----

void SeismogramBank::allocate(int ns_, int nx_, int itmax__) {
    ns = ns_; nx = nx_; itmax_ = itmax__;
    vx_data.assign((long long)ns * nx * itmax_, 0.0f);
    vz_data.assign((long long)ns * nx * itmax_, 0.0f);
}

// ---- Gradient ----

void Gradient::allocate(int ntp_) {
    ntp = ntp_;
    lambda_grad.assign(ntp, 0.0f);
    mu_grad.assign(ntp, 0.0f);
    sources_img.assign(ntp, 0.0f);
    receivers_img.assign(ntp, 0.0f);
}

void Gradient::zero() {
    std::fill(lambda_grad.begin(),   lambda_grad.end(),   0.0f);
    std::fill(mu_grad.begin(),       mu_grad.end(),       0.0f);
    std::fill(sources_img.begin(),   sources_img.end(),   0.0f);
    std::fill(receivers_img.begin(), receivers_img.end(), 0.0f);
}

// ---- CGState ----

void CGState::allocate(int np) {
    grad_vp_prev.assign(np, 0.0f);
    dir_vp_prev.assign(np, 0.0f);
    grad_vs_prev.assign(np, 0.0f);
    dir_vs_prev.assign(np, 0.0f);
}
