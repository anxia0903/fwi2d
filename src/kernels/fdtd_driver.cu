/*
 * fdtd_driver.cu
 *
 * KEY PERFORMANCE FILE: replaces per-call cudaMalloc/cudaFree with GpuArena.
 *
 * Original code: fdtd_cpml_2d_GPU()  did 34 cudaMalloc + 34 cudaFree per call.
 *                fdtd_2d_GPU_backward() did ~45 cudaMalloc + ~45 cudaFree per call.
 * 30 shots × 60 iterations = 1800 calls each → ~284,400 total allocations.
 *
 * New code: GpuArena allocates everything once at startup (~50 mallocs total).
 *           Per-call cost is only cudaMemsetAsync (zero) + cudaMemcpyAsync.
 */

#include "fwi2d/device_memory.h"
#include "fwi2d/cuda_utils.h"
#include "fwi2d/grid.h"
#include <cuda_runtime.h>
#include <cstdio>

#define BLOCK_SIZE 16

// ---------------------------------------------------------------------------
// Forward declarations of all kernels (defined in their respective .cu files)
// ---------------------------------------------------------------------------

// forward_kernels.cu
__global__ void fdtd_cpml_2d_GPU_kernel_vx(
    float *rho, float *a_x_half, float *a_z, float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt,
    float *seismogram_vx, int it, int pml, int receiver_z, int inv_flag,
    float *vx_borders_up, float *vx_borders_bottom,
    float *vx_borders_left, float *vx_borders_right);

__global__ void fdtd_cpml_2d_GPU_kernel_vz(
    float *rho, float *a_x, float *a_z_half, float *b_x, float *b_z_half,
    float *vz, float *sigmaxz, float *sigmazz,
    float *phi_sigmaxz_x, float *phi_sigmazz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt,
    float *seismogram_vz, int it, int pml, int receiver_z, int inv_flag,
    float *vz_borders_up, float *vz_borders_bottom,
    float *vz_borders_left, float *vz_borders_right);

__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz(
    float *rick, float *lambda, float *lambda_plus_two_mu,
    float *a_x, float *a_z, float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt,
    int s_ix, int s_iz, int it, int inv_flag);

__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz(
    float *mu, float *a_x_half, float *a_z_half, float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz, float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz, float dx, float dz, float dt, int inv_flag);

// backward_kernels.cu
__global__ void fdtd_2d_GPU_kernel_sigmaxx_sigmazz_backward(
    float *rick, float *lambda, float *lambda_plus_two_mu,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    int ntp, int ntx, int ntz, int pml,
    float dx, float dz, float dt, int s_ix, int s_iz, int it);

__global__ void fdtd_2d_GPU_kernel_sigmaxz_backward(
    float *mu, float *vx, float *vz, float *sigmaxz,
    int ntp, int ntx, int ntz, int pml, float dx, float dz, float dt);

__global__ void fdtd_2d_GPU_kernel_vx_backward(
    float *rho, float *vx, float *sigmaxx, float *sigmaxz,
    int ntp, int ntx, int ntz, int pml, float dx, float dz, float dt);

__global__ void fdtd_2d_GPU_kernel_vz_backward(
    float *rho, float *vz, float *sigmaxz, float *sigmazz,
    int ntp, int ntx, int ntz, int pml, float dx, float dz, float dt);

// border_kernels.cu
__global__ void fdtd_2d_GPU_kernel_borders_backward(
    float *vx, float *vx_borders_up, float *vx_borders_bottom,
    float *vx_borders_left, float *vx_borders_right,
    float *vz, float *vz_borders_up, float *vz_borders_bottom,
    float *vz_borders_left, float *vz_borders_right,
    int ntp, int ntx, int ntz, int pml, int it);

// adjoint_kernels.cu
__global__ void fdtd_cpml_2d_GPU_kernel_vx_backward(
    float *rho, float *a_x_half, float *a_z, float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt,
    float *seismogram_vx_rms, int it, int pml, int receiver_z);

__global__ void fdtd_cpml_2d_GPU_kernel_vz_backward(
    float *rho, float *a_x, float *a_z_half, float *b_x, float *b_z_half,
    float *vz, float *sigmaxz, float *sigmazz,
    float *phi_sigmaxz_x, float *phi_sigmazz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt,
    float *seismogram_vz_rms, int it, int pml, int receiver_z);

__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz_backward(
    float *lambda, float *lambda_plus_two_mu,
    float *a_x, float *a_z, float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz, float dx, float dz, float dt);

__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz_backward(
    float *mu, float *a_x_half, float *a_z_half, float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz, float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz, float dx, float dz, float dt);

// gradient_kernels.cu
__global__ void sum_image_GPU_kernel_lambda(
    float *vx_inv, float *vz_inv, float *vx, float *vz,
    float *sigmaxx, float *sigmazz,
    float *image_lambda, float *image_sources, float *image_receivers,
    int ntx, int ntz, int pml, float dx, float dz);

__global__ void sum_image_GPU_kernel_mu(
    float *vx_inv, float *vz_inv,
    float *sigmaxx, float *sigmazz, float *sigmaxz,
    float *image, int ntx, int ntz, int pml, float dx, float dz);

// ---------------------------------------------------------------------------
// Forward FDTD with CPML — uses GpuArena instead of per-call malloc/free
//
// inv_flag == 0: observe only (record seismograms, no border save)
// inv_flag == 1: inversion   (record seismograms + save border strips)
// ---------------------------------------------------------------------------
void fdtd_cpml_2d_GPU_arena(
    GpuArena& arena,
    const GridParams& g,
    int itmax, float dt,
    int s_ix, int s_iz,
    int inv_flag,
    float* seismogram_vx_out,
    float* seismogram_vz_out,
    float* vx_borders_up,   float* vx_borders_bottom,
    float* vx_borders_left, float* vx_borders_right,
    float* vz_borders_up,   float* vz_borders_bottom,
    float* vz_borders_left, float* vz_borders_right,
    cudaStream_t stream)
{
    const int ntx = g.ntx, ntz = g.ntz, ntp = g.ntp;
    const int nx = g.nx,   nz = g.nz,   pml = g.pml;
    const float dx = g.dx, dz = g.dz;
    const int receiver_z = pml + 5;

    // Zero wavefield buffers (no malloc — just async memset)
    arena.zero_forward_wavefield(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    dim3 dimBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 dimGrid((ntx + BLOCK_SIZE - 1) / BLOCK_SIZE,
                 (ntz + BLOCK_SIZE - 1) / BLOCK_SIZE);

    for (int it = 0; it < itmax; ++it) {

        fdtd_cpml_2d_GPU_kernel_vx<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(), arena.d_a_x_half.data(), arena.d_a_z.data(),
            arena.d_b_x_half.data(), arena.d_b_z.data(),
            arena.d_vx.data(), arena.d_sigmaxx.data(), arena.d_sigmaxz.data(),
            arena.d_phi_sigmaxx_x.data(), arena.d_phi_sigmaxz_z.data(),
            ntp, ntx, ntz, dx, dz, dt,
            arena.d_seismo_vx_syn.data(), it, pml, receiver_z, inv_flag,
            arena.d_vx_bup.data(), arena.d_vx_bbot.data(),
            arena.d_vx_bleft.data(), arena.d_vx_bright.data());
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_vz<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(), arena.d_a_x.data(), arena.d_a_z_half.data(),
            arena.d_b_x.data(), arena.d_b_z_half.data(),
            arena.d_vz.data(), arena.d_sigmaxz.data(), arena.d_sigmazz.data(),
            arena.d_phi_sigmaxz_x.data(), arena.d_phi_sigmazz_z.data(),
            ntp, ntx, ntz, dx, dz, dt,
            arena.d_seismo_vz_syn.data(), it, pml, receiver_z, inv_flag,
            arena.d_vz_bup.data(), arena.d_vz_bbot.data(),
            arena.d_vz_bleft.data(), arena.d_vz_bright.data());
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rick.data(),
            arena.d_lambda.data(), arena.d_lambda_plus_two_mu.data(),
            arena.d_a_x.data(), arena.d_a_z.data(),
            arena.d_b_x.data(), arena.d_b_z.data(),
            arena.d_vx.data(), arena.d_vz.data(),
            arena.d_sigmaxx.data(), arena.d_sigmazz.data(),
            arena.d_phi_vx_x.data(), arena.d_phi_vz_z.data(),
            ntp, ntx, ntz, dx, dz, dt, s_ix, s_iz, it, inv_flag);
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_sigmaxz<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_mu.data(),
            arena.d_a_x_half.data(), arena.d_a_z_half.data(),
            arena.d_b_x_half.data(), arena.d_b_z_half.data(),
            arena.d_vx.data(), arena.d_vz.data(), arena.d_sigmaxz.data(),
            arena.d_phi_vx_z.data(), arena.d_phi_vz_x.data(),
            ntp, ntx, ntz, dx, dz, dt, inv_flag);
        CUDA_CHECK_KERNEL();
    }

    // Synchronize before D2H transfers
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Download synthetic seismograms
    CUDA_CHECK(cudaMemcpy(seismogram_vx_out, arena.d_seismo_vx_syn.data(),
                          sizeof(float) * nx * itmax, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(seismogram_vz_out, arena.d_seismo_vz_syn.data(),
                          sizeof(float) * nx * itmax, cudaMemcpyDeviceToHost));

    // Download border strips (only needed for inversion forward pass)
    if (inv_flag == 1) {
        CUDA_CHECK(cudaMemcpy(vx_borders_up, arena.d_vx_bup.data(),
                              sizeof(float) * (nx + 1) * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vx_borders_bottom, arena.d_vx_bbot.data(),
                              sizeof(float) * (nx + 1) * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vx_borders_left, arena.d_vx_bleft.data(),
                              sizeof(float) * (nz - 2) * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vx_borders_right, arena.d_vx_bright.data(),
                              sizeof(float) * (nz - 2) * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vz_borders_up, arena.d_vz_bup.data(),
                              sizeof(float) * nx * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vz_borders_bottom, arena.d_vz_bbot.data(),
                              sizeof(float) * nx * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vz_borders_left, arena.d_vz_bleft.data(),
                              sizeof(float) * (nz - 1) * itmax, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vz_borders_right, arena.d_vz_bright.data(),
                              sizeof(float) * (nz - 1) * itmax, cudaMemcpyDeviceToHost));

        // Save final wavefield for backward reconstruction
        // (same as original: written to ./output/wavefield_itmax.dat)
        // Download vx, vz, sigmaxx, sigmazz, sigmaxz at it==itmax-1
        // These were already computed above; we need them for fdtd_2d_GPU_backward_arena
        // The original saves to file; we keep in-arena for direct reuse.
        // No action needed here — d_vx/d_vz already hold t=itmax state.
    }
}

// ---------------------------------------------------------------------------
// Backward FDTD — reconstructs forward wavefield + propagates adjoint
// Gradient images are accumulated in arena.d_image_lambda / d_image_mu
// (must be pre-zeroed before calling for first shot of each iteration)
// ---------------------------------------------------------------------------
void fdtd_2d_GPU_backward_arena(
    GpuArena& arena,
    const GridParams& g,
    int itmax, float dt,
    int s_ix, int s_iz,
    const float* seismogram_vx_rms,
    const float* seismogram_vz_rms,
    const float* vx_borders_up,   const float* vx_borders_bottom,
    const float* vx_borders_left, const float* vx_borders_right,
    const float* vz_borders_up,   const float* vz_borders_bottom,
    const float* vz_borders_left, const float* vz_borders_right,
    cudaStream_t stream)
{
    const int ntx = g.ntx, ntz = g.ntz, ntp = g.ntp;
    const int nx = g.nx,   nz = g.nz,   pml = g.pml;
    const float dx = g.dx, dz = g.dz;
    const int receiver_z = pml + 5;

    // Upload residual seismograms (adjoint source)
    CUDA_CHECK(cudaMemcpy(arena.d_seismo_vx_rms.data(), seismogram_vx_rms,
                          sizeof(float) * nx * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_seismo_vz_rms.data(), seismogram_vz_rms,
                          sizeof(float) * nx * itmax, cudaMemcpyHostToDevice));

    // Upload border strips for reconstruction
    CUDA_CHECK(cudaMemcpy(arena.d_vx_bup.data(), vx_borders_up,
                          sizeof(float) * (nx + 1) * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vx_bbot.data(), vx_borders_bottom,
                          sizeof(float) * (nx + 1) * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vx_bleft.data(), vx_borders_left,
                          sizeof(float) * (nz - 2) * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vx_bright.data(), vx_borders_right,
                          sizeof(float) * (nz - 2) * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vz_bup.data(), vz_borders_up,
                          sizeof(float) * nx * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vz_bbot.data(), vz_borders_bottom,
                          sizeof(float) * nx * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vz_bleft.data(), vz_borders_left,
                          sizeof(float) * (nz - 1) * itmax, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arena.d_vz_bright.data(), vz_borders_right,
                          sizeof(float) * (nz - 1) * itmax, cudaMemcpyHostToDevice));

    // The reconstructed forward wavefield starts from the state at t=itmax
    // (already in d_vx, d_vz, d_sigmaxx, d_sigmazz, d_sigmaxz from forward pass)
    // Copy to _rec buffers so adjoint fields can use the main d_vx/d_vz slots
    CUDA_CHECK(cudaMemcpyAsync(arena.d_vx_rec.data(), arena.d_vx.data(),
                               sizeof(float) * ntp, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(arena.d_vz_rec.data(), arena.d_vz.data(),
                               sizeof(float) * ntp, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(arena.d_sigmaxx_rec.data(), arena.d_sigmaxx.data(),
                               sizeof(float) * ntp, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(arena.d_sigmazz_rec.data(), arena.d_sigmazz.data(),
                               sizeof(float) * ntp, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(arena.d_sigmaxz_rec.data(), arena.d_sigmaxz.data(),
                               sizeof(float) * ntp, cudaMemcpyDeviceToDevice, stream));

    // Zero adjoint wavefield
    arena.zero_adjoint_wavefield(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    dim3 dimBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 dimGrid((ntx + BLOCK_SIZE - 1) / BLOCK_SIZE,
                 (ntz + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Time-reversed loop: reconstruct forward + propagate adjoint + accumulate gradient
    for (int it = itmax - 2; it >= 0; --it) {

        // --- Reconstruct forward wavefield (no CPML, free-space interior) ---
        fdtd_2d_GPU_kernel_sigmaxx_sigmazz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rick.data(),
            arena.d_lambda.data(), arena.d_lambda_plus_two_mu.data(),
            arena.d_vx_rec.data(), arena.d_vz_rec.data(),
            arena.d_sigmaxx_rec.data(), arena.d_sigmazz_rec.data(),
            ntp, ntx, ntz, pml, dx, dz, -dt, s_ix, s_iz, it);
        CUDA_CHECK_KERNEL();

        fdtd_2d_GPU_kernel_sigmaxz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_mu.data(),
            arena.d_vx_rec.data(), arena.d_vz_rec.data(), arena.d_sigmaxz_rec.data(),
            ntp, ntx, ntz, pml, dx, dz, -dt);
        CUDA_CHECK_KERNEL();

        fdtd_2d_GPU_kernel_vx_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(),
            arena.d_vx_rec.data(), arena.d_sigmaxx_rec.data(), arena.d_sigmaxz_rec.data(),
            ntp, ntx, ntz, pml, dx, dz, -dt);
        CUDA_CHECK_KERNEL();

        fdtd_2d_GPU_kernel_vz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(),
            arena.d_vz_rec.data(), arena.d_sigmaxz_rec.data(), arena.d_sigmazz_rec.data(),
            ntp, ntx, ntz, pml, dx, dz, -dt);
        CUDA_CHECK_KERNEL();

        // Inject border conditions to correct reconstruction
        fdtd_2d_GPU_kernel_borders_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_vx_rec.data(),
            arena.d_vx_bup.data(), arena.d_vx_bbot.data(),
            arena.d_vx_bleft.data(), arena.d_vx_bright.data(),
            arena.d_vz_rec.data(),
            arena.d_vz_bup.data(), arena.d_vz_bbot.data(),
            arena.d_vz_bleft.data(), arena.d_vz_bright.data(),
            ntp, ntx, ntz, pml, it);
        CUDA_CHECK_KERNEL();

        // --- Adjoint wavefield propagation (with CPML) ---
        fdtd_cpml_2d_GPU_kernel_vx_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(), arena.d_a_x_half.data(), arena.d_a_z.data(),
            arena.d_b_x_half.data(), arena.d_b_z.data(),
            arena.d_vx_adj.data(), arena.d_sigmaxx_adj.data(), arena.d_sigmaxz_adj.data(),
            arena.d_phi_sigmaxx_adj_x.data(), arena.d_phi_sigmaxz_adj_z.data(),
            ntp, ntx, ntz, -dx, -dz, dt,
            arena.d_seismo_vx_rms.data(), it, pml, receiver_z);
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_vz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_rho.data(), arena.d_a_x.data(), arena.d_a_z_half.data(),
            arena.d_b_x.data(), arena.d_b_z_half.data(),
            arena.d_vz_adj.data(), arena.d_sigmaxz_adj.data(), arena.d_sigmazz_adj.data(),
            arena.d_phi_sigmaxz_adj_x.data(), arena.d_phi_sigmazz_adj_z.data(),
            ntp, ntx, ntz, -dx, -dz, dt,
            arena.d_seismo_vz_rms.data(), it, pml, receiver_z);
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_lambda.data(), arena.d_lambda_plus_two_mu.data(),
            arena.d_a_x.data(), arena.d_a_z.data(),
            arena.d_b_x.data(), arena.d_b_z.data(),
            arena.d_vx_adj.data(), arena.d_vz_adj.data(),
            arena.d_sigmaxx_adj.data(), arena.d_sigmazz_adj.data(),
            arena.d_phi_vx_adj_x.data(), arena.d_phi_vz_adj_z.data(),
            ntp, ntx, ntz, -dx, -dz, dt);
        CUDA_CHECK_KERNEL();

        fdtd_cpml_2d_GPU_kernel_sigmaxz_backward<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_mu.data(),
            arena.d_a_x_half.data(), arena.d_a_z_half.data(),
            arena.d_b_x_half.data(), arena.d_b_z_half.data(),
            arena.d_vx_adj.data(), arena.d_vz_adj.data(), arena.d_sigmaxz_adj.data(),
            arena.d_phi_vx_adj_z.data(), arena.d_phi_vz_adj_x.data(),
            ntp, ntx, ntz, -dx, -dz, dt);
        CUDA_CHECK_KERNEL();

        // --- Gradient cross-correlation (accumulates across time steps) ---
        // vx_adj/vz_adj = adjoint wavefields
        // vx_rec/vz_rec = reconstructed forward wavefields
        // sigmaxx_rec/sigmazz_rec/sigmaxz_rec = reconstructed forward stresses
        sum_image_GPU_kernel_lambda<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_vx_adj.data(), arena.d_vz_adj.data(),
            arena.d_vx_rec.data(), arena.d_vz_rec.data(),
            arena.d_sigmaxx_rec.data(), arena.d_sigmazz_rec.data(),
            arena.d_image_lambda.data(), arena.d_image_sources.data(),
            arena.d_image_receivers.data(),
            ntx, ntz, pml, dx, dz);
        CUDA_CHECK_KERNEL();

        sum_image_GPU_kernel_mu<<<dimGrid, dimBlock, 0, stream>>>(
            arena.d_vx_adj.data(), arena.d_vz_adj.data(),
            arena.d_sigmaxx_rec.data(), arena.d_sigmazz_rec.data(),
            arena.d_sigmaxz_rec.data(),
            arena.d_image_mu.data(),
            ntx, ntz, pml, dx, dz);
        CUDA_CHECK_KERNEL();
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
}
