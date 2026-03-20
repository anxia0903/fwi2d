#pragma once
#include "cuda_utils.h"
#include "grid.h"
#include <cstddef>
#include <cuda_runtime.h>

// Forward declarations
struct ElasticModel;
struct CpmlParams;

//-----------------------------------------------------------------------------
// RAII wrapper for a single typed device buffer.
// Allocated once, never reallocated. Use zero() to reset between shots.
//-----------------------------------------------------------------------------
template <typename T>
class GpuBuffer {
public:
    GpuBuffer() = default;
    ~GpuBuffer() { if (ptr_) { cudaFree(ptr_); ptr_ = nullptr; } }

    // Non-copyable, non-movable (raw pointer semantics)
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    GpuBuffer(GpuBuffer&&) = delete;
    GpuBuffer& operator=(GpuBuffer&&) = delete;

    void allocate(size_t count) {
        if (ptr_) { CUDA_CHECK(cudaFree(ptr_)); ptr_ = nullptr; }
        count_ = count;
        if (count > 0) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), sizeof(T) * count));
    }

    void upload(const T* src, size_t n, cudaStream_t s = 0) {
        CUDA_CHECK(cudaMemcpyAsync(ptr_, src, sizeof(T) * n, cudaMemcpyHostToDevice, s));
    }
    void download(T* dst, size_t n, cudaStream_t s = 0) const {
        CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, sizeof(T) * n, cudaMemcpyDeviceToHost, s));
    }
    void zero(cudaStream_t s = 0) {
        if (ptr_ && count_ > 0)
            CUDA_CHECK(cudaMemsetAsync(ptr_, 0, sizeof(T) * count_, s));
    }

    T*       data()       { return ptr_; }
    const T* data() const { return ptr_; }
    size_t   size() const { return count_; }
    bool     empty() const { return count_ == 0; }

private:
    T*     ptr_{nullptr};
    size_t count_{0};
};

//-----------------------------------------------------------------------------
// GpuArena: aggregates ALL GPU memory for the entire FWI run.
//
// Construction: ~50 cudaMalloc calls, done ONCE at program start.
// Destruction:  ~50 cudaFree calls,  done ONCE at program end.
//
// Per-shot cost: only cudaMemsetAsync (zero) + cudaMemcpyAsync (upload/download).
// No per-call malloc/free — eliminates ~284,400 allocations in a full FWI run.
//-----------------------------------------------------------------------------
class GpuArena {
public:
    explicit GpuArena(const GridParams& g, int itmax);

    // ---- Model parameters (upload once per CG iteration) ----
    GpuBuffer<float> d_lambda, d_mu, d_rho, d_lambda_plus_two_mu;

    // ---- CPML attenuation coefficients (upload once at program start) ----
    GpuBuffer<float> d_a_x, d_a_x_half, d_a_z, d_a_z_half;
    GpuBuffer<float> d_b_x, d_b_x_half, d_b_z, d_b_z_half;

    // ---- Source wavelet ----
    GpuBuffer<float> d_rick;

    // ---- Forward wavefield (zero per shot, reuse) ----
    GpuBuffer<float> d_vx, d_vz;
    GpuBuffer<float> d_sigmaxx, d_sigmazz, d_sigmaxz;
    GpuBuffer<float> d_phi_vx_x, d_phi_vz_z, d_phi_vx_z, d_phi_vz_x;
    GpuBuffer<float> d_phi_sigmaxx_x, d_phi_sigmaxz_z;
    GpuBuffer<float> d_phi_sigmaxz_x, d_phi_sigmazz_z;
    // Seismograms (forward)
    GpuBuffer<float> d_seismo_vx_syn, d_seismo_vz_syn;
    // Border checkpoints (forward save / backward load)
    GpuBuffer<float> d_vx_bup, d_vx_bbot, d_vx_bleft, d_vx_bright;
    GpuBuffer<float> d_vz_bup, d_vz_bbot, d_vz_bleft, d_vz_bright;

    // ---- Adjoint wavefield (zero per shot, reuse) ----
    GpuBuffer<float> d_vx_adj, d_vz_adj;
    GpuBuffer<float> d_sigmaxx_adj, d_sigmazz_adj, d_sigmaxz_adj;
    GpuBuffer<float> d_phi_vx_adj_x, d_phi_vz_adj_z, d_phi_vx_adj_z, d_phi_vz_adj_x;
    GpuBuffer<float> d_phi_sigmaxx_adj_x, d_phi_sigmaxz_adj_z;
    GpuBuffer<float> d_phi_sigmaxz_adj_x, d_phi_sigmazz_adj_z;
    GpuBuffer<float> d_phi_sigmaxx_adj_z, d_phi_sigmazz_adj_x;  // extra for mine_backward
    // Residual seismograms (adjoint source)
    GpuBuffer<float> d_seismo_vx_rms, d_seismo_vz_rms;

    // ---- Reconstructed forward wavefield (time-reversed, for gradient) ----
    GpuBuffer<float> d_vx_rec, d_vz_rec;
    GpuBuffer<float> d_sigmaxx_rec, d_sigmazz_rec, d_sigmaxz_rec;

    // ---- Gradient images (accumulated across all shots, zero once per iter) ----
    GpuBuffer<float> d_image_lambda, d_image_mu;
    GpuBuffer<float> d_image_sources, d_image_receivers;

    // ---- Convenience zero methods ----
    void zero_forward_wavefield(cudaStream_t s = 0);
    void zero_adjoint_wavefield(cudaStream_t s = 0);
    void zero_rec_wavefield(cudaStream_t s = 0);
    void zero_gradients(cudaStream_t s = 0);

    // ---- Upload helpers ----
    void upload_model(const ElasticModel& m, cudaStream_t s = 0);
    void upload_cpml(const CpmlParams& c, cudaStream_t s = 0);
    void upload_rick(const float* r, int n, cudaStream_t s = 0);
    void upload_borders(
        const float* vx_up,  const float* vx_bot,
        const float* vx_left,const float* vx_right,
        const float* vz_up,  const float* vz_bot,
        const float* vz_left,const float* vz_right,
        const GridParams& g, int itmax_, cudaStream_t s = 0);

    // ---- Download helpers ----
    void download_borders(
        float* vx_up,  float* vx_bot,
        float* vx_left,float* vx_right,
        float* vz_up,  float* vz_bot,
        float* vz_left,float* vz_right,
        const GridParams& g, int itmax_, cudaStream_t s = 0) const;
    void download_seismograms(float* svx, float* svz, int nx, int itmax_,
                               cudaStream_t s = 0) const;
    void download_gradients(float* gl, float* gmu, float* gsrc, float* grec,
                             int ntp_, cudaStream_t s = 0) const;

private:
    GridParams g_;
    int itmax_;
};
