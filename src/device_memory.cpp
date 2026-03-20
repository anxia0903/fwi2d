#include "fwi2d/device_memory.h"
#include "fwi2d/model.h"
#include "fwi2d/cpml.h"
#include "fwi2d/cuda_utils.h"

GpuArena::GpuArena(const GridParams& g, int itmax)
    : g_(g), itmax_(itmax)
{
    const int ntp = g.ntp;
    const int ntx = g.ntx, ntz = g.ntz;
    const int nx = g.nx,   nz = g.nz;

    // Model parameters
    d_lambda.allocate(ntp);
    d_mu.allocate(ntp);
    d_rho.allocate(ntp);
    d_lambda_plus_two_mu.allocate(ntp);

    // CPML coefficients
    d_a_x.allocate(ntx);      d_a_x_half.allocate(ntx);
    d_a_z.allocate(ntz);      d_a_z_half.allocate(ntz);
    d_b_x.allocate(ntx);      d_b_x_half.allocate(ntx);
    d_b_z.allocate(ntz);      d_b_z_half.allocate(ntz);

    // Source wavelet
    d_rick.allocate(itmax);

    // Forward wavefield (13 ntp arrays + 2 seismogram + 8 border)
    d_vx.allocate(ntp);       d_vz.allocate(ntp);
    d_sigmaxx.allocate(ntp);  d_sigmazz.allocate(ntp);  d_sigmaxz.allocate(ntp);
    d_phi_vx_x.allocate(ntp); d_phi_vz_z.allocate(ntp);
    d_phi_vx_z.allocate(ntp); d_phi_vz_x.allocate(ntp);
    d_phi_sigmaxx_x.allocate(ntp); d_phi_sigmaxz_z.allocate(ntp);
    d_phi_sigmaxz_x.allocate(ntp); d_phi_sigmazz_z.allocate(ntp);

    d_seismo_vx_syn.allocate((size_t)nx * itmax);
    d_seismo_vz_syn.allocate((size_t)nx * itmax);

    // Border checkpoints: sizes match original code
    d_vx_bup.allocate((size_t)(nx + 1) * itmax);
    d_vx_bbot.allocate((size_t)(nx + 1) * itmax);
    d_vx_bleft.allocate((size_t)(nz - 2) * itmax);
    d_vx_bright.allocate((size_t)(nz - 2) * itmax);
    d_vz_bup.allocate((size_t)nx * itmax);
    d_vz_bbot.allocate((size_t)nx * itmax);
    d_vz_bleft.allocate((size_t)(nz - 1) * itmax);
    d_vz_bright.allocate((size_t)(nz - 1) * itmax);

    // Adjoint wavefield (15 ntp arrays + 2 seismogram)
    d_vx_adj.allocate(ntp);       d_vz_adj.allocate(ntp);
    d_sigmaxx_adj.allocate(ntp);  d_sigmazz_adj.allocate(ntp);  d_sigmaxz_adj.allocate(ntp);
    d_phi_vx_adj_x.allocate(ntp); d_phi_vz_adj_z.allocate(ntp);
    d_phi_vx_adj_z.allocate(ntp); d_phi_vz_adj_x.allocate(ntp);
    d_phi_sigmaxx_adj_x.allocate(ntp); d_phi_sigmaxz_adj_z.allocate(ntp);
    d_phi_sigmaxz_adj_x.allocate(ntp); d_phi_sigmazz_adj_z.allocate(ntp);
    d_phi_sigmaxx_adj_z.allocate(ntp); d_phi_sigmazz_adj_x.allocate(ntp);

    d_seismo_vx_rms.allocate((size_t)nx * itmax);
    d_seismo_vz_rms.allocate((size_t)nx * itmax);

    // Reconstructed forward wavefield (5 arrays)
    d_vx_rec.allocate(ntp);      d_vz_rec.allocate(ntp);
    d_sigmaxx_rec.allocate(ntp); d_sigmazz_rec.allocate(ntp); d_sigmaxz_rec.allocate(ntp);

    // Gradient images (4 arrays)
    d_image_lambda.allocate(ntp);    d_image_mu.allocate(ntp);
    d_image_sources.allocate(ntp);   d_image_receivers.allocate(ntp);
}

void GpuArena::zero_forward_wavefield(cudaStream_t s) {
    d_vx.zero(s); d_vz.zero(s);
    d_sigmaxx.zero(s); d_sigmazz.zero(s); d_sigmaxz.zero(s);
    d_phi_vx_x.zero(s); d_phi_vz_z.zero(s);
    d_phi_vx_z.zero(s); d_phi_vz_x.zero(s);
    d_phi_sigmaxx_x.zero(s); d_phi_sigmaxz_z.zero(s);
    d_phi_sigmaxz_x.zero(s); d_phi_sigmazz_z.zero(s);
    d_seismo_vx_syn.zero(s); d_seismo_vz_syn.zero(s);
    d_vx_bup.zero(s); d_vx_bbot.zero(s);
    d_vx_bleft.zero(s); d_vx_bright.zero(s);
    d_vz_bup.zero(s); d_vz_bbot.zero(s);
    d_vz_bleft.zero(s); d_vz_bright.zero(s);
}

void GpuArena::zero_adjoint_wavefield(cudaStream_t s) {
    d_vx_adj.zero(s); d_vz_adj.zero(s);
    d_sigmaxx_adj.zero(s); d_sigmazz_adj.zero(s); d_sigmaxz_adj.zero(s);
    d_phi_vx_adj_x.zero(s); d_phi_vz_adj_z.zero(s);
    d_phi_vx_adj_z.zero(s); d_phi_vz_adj_x.zero(s);
    d_phi_sigmaxx_adj_x.zero(s); d_phi_sigmaxz_adj_z.zero(s);
    d_phi_sigmaxz_adj_x.zero(s); d_phi_sigmazz_adj_z.zero(s);
    d_phi_sigmaxx_adj_z.zero(s); d_phi_sigmazz_adj_x.zero(s);
    d_seismo_vx_rms.zero(s); d_seismo_vz_rms.zero(s);
}

void GpuArena::zero_rec_wavefield(cudaStream_t s) {
    d_vx_rec.zero(s); d_vz_rec.zero(s);
    d_sigmaxx_rec.zero(s); d_sigmazz_rec.zero(s); d_sigmaxz_rec.zero(s);
}

void GpuArena::zero_gradients(cudaStream_t s) {
    d_image_lambda.zero(s); d_image_mu.zero(s);
    d_image_sources.zero(s); d_image_receivers.zero(s);
}

void GpuArena::upload_model(const ElasticModel& m, cudaStream_t s) {
    d_lambda.upload(m.lambda.data(), g_.ntp, s);
    d_mu.upload(m.mu.data(), g_.ntp, s);
    d_rho.upload(m.rho.data(), g_.ntp, s);
    d_lambda_plus_two_mu.upload(m.lambda_plus_two_mu.data(), g_.ntp, s);
}

void GpuArena::upload_cpml(const CpmlParams& c, cudaStream_t s) {
    d_a_x.upload(c.a_x.data(), g_.ntx, s);
    d_a_x_half.upload(c.a_x_half.data(), g_.ntx, s);
    d_a_z.upload(c.a_z.data(), g_.ntz, s);
    d_a_z_half.upload(c.a_z_half.data(), g_.ntz, s);
    d_b_x.upload(c.b_x.data(), g_.ntx, s);
    d_b_x_half.upload(c.b_x_half.data(), g_.ntx, s);
    d_b_z.upload(c.b_z.data(), g_.ntz, s);
    d_b_z_half.upload(c.b_z_half.data(), g_.ntz, s);
}

void GpuArena::upload_rick(const float* r, int n, cudaStream_t s) {
    d_rick.upload(r, n, s);
}

void GpuArena::upload_borders(
    const float* vx_up, const float* vx_bot,
    const float* vx_left, const float* vx_right,
    const float* vz_up, const float* vz_bot,
    const float* vz_left, const float* vz_right,
    const GridParams& g, int itmax_, cudaStream_t s)
{
    d_vx_bup.upload(vx_up,    (size_t)(g.nx+1)*itmax_, s);
    d_vx_bbot.upload(vx_bot,  (size_t)(g.nx+1)*itmax_, s);
    d_vx_bleft.upload(vx_left, (size_t)(g.nz-2)*itmax_, s);
    d_vx_bright.upload(vx_right,(size_t)(g.nz-2)*itmax_, s);
    d_vz_bup.upload(vz_up,    (size_t)g.nx*itmax_, s);
    d_vz_bbot.upload(vz_bot,  (size_t)g.nx*itmax_, s);
    d_vz_bleft.upload(vz_left, (size_t)(g.nz-1)*itmax_, s);
    d_vz_bright.upload(vz_right,(size_t)(g.nz-1)*itmax_, s);
}

void GpuArena::download_borders(
    float* vx_up, float* vx_bot,
    float* vx_left, float* vx_right,
    float* vz_up, float* vz_bot,
    float* vz_left, float* vz_right,
    const GridParams& g, int itmax_, cudaStream_t s) const
{
    d_vx_bup.download(vx_up,    (size_t)(g.nx+1)*itmax_, s);
    d_vx_bbot.download(vx_bot,  (size_t)(g.nx+1)*itmax_, s);
    d_vx_bleft.download(vx_left, (size_t)(g.nz-2)*itmax_, s);
    d_vx_bright.download(vx_right,(size_t)(g.nz-2)*itmax_, s);
    d_vz_bup.download(vz_up,    (size_t)g.nx*itmax_, s);
    d_vz_bbot.download(vz_bot,  (size_t)g.nx*itmax_, s);
    d_vz_bleft.download(vz_left, (size_t)(g.nz-1)*itmax_, s);
    d_vz_bright.download(vz_right,(size_t)(g.nz-1)*itmax_, s);
}

void GpuArena::download_seismograms(float* svx, float* svz, int nx, int itmax_,
                                     cudaStream_t s) const {
    d_seismo_vx_syn.download(svx, (size_t)nx * itmax_, s);
    d_seismo_vz_syn.download(svz, (size_t)nx * itmax_, s);
}

void GpuArena::download_gradients(float* gl, float* gmu, float* gsrc, float* grec,
                                   int ntp_, cudaStream_t s) const {
    d_image_lambda.download(gl,   ntp_, s);
    d_image_mu.download(gmu,      ntp_, s);
    d_image_sources.download(gsrc, ntp_, s);
    d_image_receivers.download(grec,ntp_, s);
}
