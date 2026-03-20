/*
 * fwi_engine.cpp
 *
 * FwiEngine: orchestrates the full FWI workflow.
 * Owns the GpuArena (allocated once in constructor, freed in destructor).
 * Mirrors the FWI loop logic from original main() but uses the arena-based
 * driver functions from fdtd_driver.cu.
 */

#include "fwi2d/fwi_engine.h"
#include "fwi2d/filter.h"
#include "fwi2d/cuda_utils.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>

// Forward declarations of driver functions
void fdtd_cpml_2d_GPU_arena(
    GpuArena& arena,
    const GridParams& g,
    int itmax, float dt,
    int s_ix, int s_iz,
    int inv_flag,
    float* seismogram_vx_out,
    float* seismogram_vz_out,
    float* vx_borders_up, float* vx_borders_bottom,
    float* vx_borders_left, float* vx_borders_right,
    float* vz_borders_up, float* vz_borders_bottom,
    float* vz_borders_left, float* vz_borders_right,
    cudaStream_t stream);

void fdtd_2d_GPU_backward_arena(
    GpuArena& arena,
    const GridParams& g,
    int itmax, float dt,
    int s_ix, int s_iz,
    const float* seismogram_vx_rms,
    const float* seismogram_vz_rms,
    const float* vx_borders_up, const float* vx_borders_bottom,
    const float* vx_borders_left, const float* vx_borders_right,
    const float* vz_borders_up, const float* vz_borders_bottom,
    const float* vz_borders_left, const float* vz_borders_right,
    cudaStream_t stream);

void conjugate_gradient_and_update(
    GpuArena& arena,
    const GridParams& g,
    float* Gradient_lambda,
    float* vp, float* vs, float* rho,
    float* lambda, float* mu, float* lambda_plus_two_mu,
    float* vp_n, float* vs_n,
    int itmax, float dt,
    int ns, const int* s_ix, const int* s_iz,
    float* rick,
    float* seismogram_vx_syn, float* seismogram_vz_syn,
    float* vx_borders_up, float* vx_borders_bottom,
    float* vx_borders_left, float* vx_borders_right,
    float* vz_borders_up, float* vz_borders_bottom,
    float* vz_borders_left, float* vz_borders_right,
    int iter, int multiscale,
    float misfit,
    float* Gradient_vp_pre, float* Gradient_vs_pre,
    float* dn_vp_pre, float* dn_vs_pre);

// ---------------------------------------------------------------------------
FwiEngine::FwiEngine(const FwiConfig& cfg)
    : cfg_(cfg)
    , arena_(cfg.grid, cfg.itmax)
{
    CUDA_CHECK(cudaStreamCreate(&stream_compute_));
    CUDA_CHECK(cudaStreamCreate(&stream_transfer_));
    CUDA_CHECK(cudaEventCreate(&ev_fwd_done_));
    CUDA_CHECK(cudaEventCreate(&ev_xfr_done_));
}

FwiEngine::~FwiEngine()
{
    if (stream_compute_) cudaStreamDestroy(stream_compute_);
    if (stream_transfer_) cudaStreamDestroy(stream_transfer_);
    if (ev_fwd_done_)  cudaEventDestroy(ev_fwd_done_);
    if (ev_xfr_done_)  cudaEventDestroy(ev_xfr_done_);
}

// ---------------------------------------------------------------------------
// compute_observed: forward model the true model → observed seismograms
// ---------------------------------------------------------------------------
SeismogramBank FwiEngine::compute_observed(
    const ElasticModel& true_model,
    const CpmlParams& cpml,
    const float* rick,
    const SourceArray& sources)
{
    const GridParams& g = cfg_.grid;
    const int itmax = cfg_.itmax;
    const int ns = sources.ns();
    const int nx = g.nx;

    SeismogramBank obs;
    obs.allocate(ns, nx, itmax);

    // Upload model, CPML, rick — done once
    arena_.upload_model(true_model, stream_compute_);
    arena_.upload_cpml(cpml, stream_compute_);
    arena_.upload_rick(rick, itmax, stream_compute_);
    CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // Dummy border arrays (not needed for observation)
    size_t bsize_up  = (size_t)(nx + 1) * itmax;
    size_t bsize_lr  = (size_t)(g.nz - 2) * itmax;
    size_t bsize_vz_up = (size_t)nx * itmax;
    size_t bsize_vz_lr = (size_t)(g.nz - 1) * itmax;
    std::vector<float> dummy_up(bsize_up), dummy_bot(bsize_up),
                       dummy_left(bsize_lr), dummy_right(bsize_lr),
                       dummy_vz_up(bsize_vz_up), dummy_vz_bot(bsize_vz_up),
                       dummy_vz_left(bsize_vz_lr), dummy_vz_right(bsize_vz_lr);

    for (int is = 0; is < ns; ++is) {
        fdtd_cpml_2d_GPU_arena(
            arena_, g, itmax, cfg_.dt,
            sources.ix[is], sources.iz[is],
            0,  // inv_flag=0: observe only, no border save
            obs.ptr_vx(is), obs.ptr_vz(is),
            dummy_up.data(), dummy_bot.data(),
            dummy_left.data(), dummy_right.data(),
            dummy_vz_up.data(), dummy_vz_bot.data(),
            dummy_vz_left.data(), dummy_vz_right.data(),
            stream_compute_);

        // Save observed seismograms to disk (same filenames as original)
        char filename[230];
        FILE *fp;
        sprintf(filename, "./output/%dsource_seismogram_vx_obs.dat", is + 1);
        fp = fopen(filename, "wb");
        if (fp) { fwrite(obs.ptr_vx(is), sizeof(float), nx * itmax, fp); fclose(fp); }

        sprintf(filename, "./output/%dsource_seismogram_vz_obs.dat", is + 1);
        fp = fopen(filename, "wb");
        if (fp) { fwrite(obs.ptr_vz(is), sizeof(float), nx * itmax, fp); fclose(fp); }
    }

    return obs;
}

// ---------------------------------------------------------------------------
// compute_gradient: one full FWI iteration (forward + backward) per shot
// Returns misfit, fills grad.
// ---------------------------------------------------------------------------
float FwiEngine::compute_gradient(
    const ElasticModel& model,
    const CpmlParams& cpml,
    const float* rick,
    const SourceArray& sources,
    const SeismogramBank& obs,
    Gradient& grad)
{
    const GridParams& g = cfg_.grid;
    const int itmax = cfg_.itmax;
    const int ns = sources.ns();
    const int nx = g.nx;
    const int ntp = g.ntp;

    // Upload model and CPML
    arena_.upload_model(model, stream_compute_);
    arena_.upload_cpml(cpml, stream_compute_);
    arena_.upload_rick(rick, itmax, stream_compute_);
    CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // Zero gradient accumulators (once per iteration, before all shots)
    arena_.zero_gradients(stream_compute_);
    CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // Per-shot border storage on CPU
    size_t bvx_up_sz  = (size_t)(nx + 1) * itmax;
    size_t bvx_lr_sz  = (size_t)(g.nz - 2) * itmax;
    size_t bvz_up_sz  = (size_t)nx * itmax;
    size_t bvz_lr_sz  = (size_t)(g.nz - 1) * itmax;

    std::vector<float> bvx_up(bvx_up_sz), bvx_bot(bvx_up_sz);
    std::vector<float> bvx_left(bvx_lr_sz), bvx_right(bvx_lr_sz);
    std::vector<float> bvz_up(bvz_up_sz), bvz_bot(bvz_up_sz);
    std::vector<float> bvz_left(bvz_lr_sz), bvz_right(bvz_lr_sz);

    std::vector<float> seismo_syn_vx(nx * itmax);
    std::vector<float> seismo_syn_vz(nx * itmax);
    std::vector<float> seismo_rms_vx(nx * itmax);
    std::vector<float> seismo_rms_vz(nx * itmax);

    float Misfit = 0.0f;
    char filename[230];
    FILE *fp;

    for (int is = 0; is < ns; ++is) {

        // Forward pass: save seismograms and borders
        fdtd_cpml_2d_GPU_arena(
            arena_, g, itmax, cfg_.dt,
            sources.ix[is], sources.iz[is],
            1,  // inv_flag=1: save borders
            seismo_syn_vx.data(), seismo_syn_vz.data(),
            bvx_up.data(), bvx_bot.data(),
            bvx_left.data(), bvx_right.data(),
            bvz_up.data(), bvz_bot.data(),
            bvz_left.data(), bvz_right.data(),
            stream_compute_);

        // Compute residual = obs - syn
        for (int ip = 0; ip < nx * itmax; ++ip) {
            seismo_rms_vx[ip] = obs.ptr_vx(is)[ip] - seismo_syn_vx[ip];
            seismo_rms_vz[ip] = obs.ptr_vz(is)[ip] - seismo_syn_vz[ip];
        }

        // Accumulate misfit
        for (int ip = 0; ip < nx * itmax; ++ip) {
            Misfit += seismo_rms_vx[ip] * seismo_rms_vx[ip]
                    + seismo_rms_vz[ip] * seismo_rms_vz[ip];
        }

        // Save synthetic seismograms
        sprintf(filename, "./output/%dsource_seismogram_vx_syn.dat", is + 1);
        fp = fopen(filename, "wb");
        if (fp) { fwrite(seismo_syn_vx.data(), sizeof(float), nx * itmax, fp); fclose(fp); }

        sprintf(filename, "./output/%dsource_seismogram_vz_syn.dat", is + 1);
        fp = fopen(filename, "wb");
        if (fp) { fwrite(seismo_syn_vz.data(), sizeof(float), nx * itmax, fp); fclose(fp); }

        // Backward pass: gradient accumulates in d_image_lambda/d_image_mu
        fdtd_2d_GPU_backward_arena(
            arena_, g, itmax, cfg_.dt,
            sources.ix[is], sources.iz[is],
            seismo_rms_vx.data(), seismo_rms_vz.data(),
            bvx_up.data(), bvx_bot.data(),
            bvx_left.data(), bvx_right.data(),
            bvz_up.data(), bvz_bot.data(),
            bvz_left.data(), bvz_right.data(),
            stream_compute_);
    }

    Misfit *= 1.0e+10f;

    // Download gradient images from GPU
    grad.allocate(ntp);
    arena_.download_gradients(
        grad.lambda_grad.data(), grad.mu_grad.data(),
        grad.sources_img.data(), grad.receivers_img.data(),
        ntp, stream_compute_);
    CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

    // Save gradient images (same filenames as original)
    // (caller responsible for per-iteration filenames)

    return Misfit;
}

// ---------------------------------------------------------------------------
// run_inversion: full multi-scale FWI loop
// Mirrors the original main() FWI loop structure exactly.
// ---------------------------------------------------------------------------
void FwiEngine::run_inversion(ElasticModel& model, const SourceArray& sources)
{
    const GridParams& g = cfg_.grid;
    const int itmax = cfg_.itmax;
    const int ns = sources.ns();
    const int nx = g.nx;
    const int ntp = g.ntp;
    const int Nfreq = cfg_.n_freq_bands;
    const int N_iter = cfg_.n_iter_per_freq;

    // Ricker wavelet
    std::vector<float> rick(itmax), rick_old(itmax);
    ricker_wave(rick_old.data(), itmax, cfg_.f0, cfg_.t0, cfg_.dt);
    memcpy(rick.data(), rick_old.data(), sizeof(float) * itmax);

    // CPML coefficients
    CpmlParams cpml;
    float vp_max_val = *std::max_element(model.vp.begin(), model.vp.end());
    cpml.compute(g, cfg_.f0, cfg_.t0, cfg_.dt, vp_max_val);

    // Upload CPML (stays constant throughout)
    arena_.upload_cpml(cpml, stream_compute_);

    // Compute observed seismograms (use true model = initial model in demo)
    // (In real FWI, true model is different from initial)
    SeismogramBank obs_all = compute_observed(model, cpml, rick.data(), sources);

    // FFT of original ricker for Wiener filter
    int K = (int)ceil(log((double)itmax) / log(2.0));
    int NFFT = (int)pow(2.0, K);

    std::vector<float> rick_fft_real(NFFT, 0.0f), rick_fft_imag(NFFT, 0.0f);
    for (int it = 0; it < itmax; ++it) rick_fft_real[it] = rick_old[it];
    fft(rick_fft_real.data(), rick_fft_imag.data(), NFFT, 1);

    std::vector<float> rick_target_fft_real(NFFT), rick_target_fft_imag(NFFT);
    std::vector<float> filter_wiener_fft_real(NFFT), filter_wiener_fft_imag(NFFT);

    // CG state
    int np = nx * g.nz;
    std::vector<float> Gradient_vp_pre(np, 0.0f), Gradient_vs_pre(np, 0.0f);
    std::vector<float> dn_vp_pre(np, 0.0f), dn_vs_pre(np, 0.0f);

    // Local copies of model arrays for optimizer (it modifies them in place)
    std::vector<float> vp_n(ntp), vs_n(ntp);
    memcpy(vp_n.data(), model.vp.data(), sizeof(float) * ntp);
    memcpy(vs_n.data(), model.vs.data(), sizeof(float) * ntp);

    // Border arrays for CG line search
    std::vector<float> bvx_up((nx+1)*itmax), bvx_bot((nx+1)*itmax);
    std::vector<float> bvx_left((g.nz-2)*itmax), bvx_right((g.nz-2)*itmax);
    std::vector<float> bvz_up(nx*itmax), bvz_bot(nx*itmax);
    std::vector<float> bvz_left((g.nz-1)*itmax), bvz_right((g.nz-1)*itmax);
    std::vector<float> seismo_vx_syn(nx*itmax), seismo_vz_syn(nx*itmax);

    char filename[230];
    FILE *fp;

    // ===========================================================
    //  MULTI-SCALE FWI LOOP
    // ===========================================================
    for (int ifreq = 0; ifreq < Nfreq; ++ifreq) {

        if (cfg_.multiscale) {
            printf("****************************************************\n");
            printf(" FREQUENCY == %d\n", ifreq + 1);

            // Generate target Ricker for this frequency band
            std::fill(rick.begin(), rick.end(), 0.0f);
            ricker_wave(rick.data(), itmax,
                        cfg_.f0_target[ifreq], cfg_.t0_target[ifreq], cfg_.dt);
            printf("%12.8f\n", cfg_.f0_target[ifreq]);

            // Save for inspection
            fp = fopen("rick_wave_target.dat", "w");
            if (fp) {
                for (int it = 0; it < itmax; ++it)
                    fprintf(fp, "%18f%18f\n", it * cfg_.dt, rick[it]);
                fclose(fp);
            }

            // Wiener filter for this frequency band
            std::fill(rick_target_fft_real.begin(), rick_target_fft_real.end(), 0.0f);
            std::fill(rick_target_fft_imag.begin(), rick_target_fft_imag.end(), 0.0f);
            for (int it = 0; it < itmax; ++it) rick_target_fft_real[it] = rick[it];
            fft(rick_target_fft_real.data(), rick_target_fft_imag.data(), NFFT, 1);

            get_wiener_filter(
                rick_fft_real.data(), rick_fft_imag.data(),
                rick_target_fft_real.data(), rick_target_fft_imag.data(),
                filter_wiener_fft_real.data(), filter_wiener_fft_imag.data(), NFFT);

            filter_of_ricker_wiener(
                rick_fft_real.data(), rick_fft_imag.data(),
                filter_wiener_fft_real.data(), filter_wiener_fft_imag.data(),
                NFFT, rick.data(), itmax);

            fp = fopen("rick_wave_filted.dat", "w");
            if (fp) {
                for (int it = 0; it < itmax; ++it)
                    fprintf(fp, "%18f%18f\n", it * cfg_.dt, rick[it]);
                fclose(fp);
            }
            printf(" Ricker wave has been filtered...\n");

            // Filter observed seismograms for all shots
            std::vector<float> seis_row_vx(nx), seis_row_vz(nx);
            std::vector<float*> seis_vx_obs(itmax), seis_vz_obs(itmax);
            std::vector<float*> seis_vx_filted(itmax), seis_vz_filted(itmax);
            std::vector<std::vector<float>> row_vx(itmax, std::vector<float>(nx));
            std::vector<std::vector<float>> row_vz(itmax, std::vector<float>(nx));
            std::vector<std::vector<float>> row_vx_f(itmax, std::vector<float>(nx));
            std::vector<std::vector<float>> row_vz_f(itmax, std::vector<float>(nx));
            for (int it = 0; it < itmax; ++it) {
                seis_vx_obs[it] = row_vx[it].data();
                seis_vz_obs[it] = row_vz[it].data();
                seis_vx_filted[it] = row_vx_f[it].data();
                seis_vz_filted[it] = row_vz_f[it].data();
            }

            for (int is = 0; is < ns; ++is) {
                // Reformat [it*nx+ix] → [it][ix]
                for (int it = 0; it < itmax; ++it)
                    for (int ix = 0; ix < nx; ++ix) {
                        seis_vx_obs[it][ix] = obs_all.ptr_vx(is)[it * nx + ix];
                        seis_vz_obs[it][ix] = obs_all.ptr_vz(is)[it * nx + ix];
                    }

                filter_of_seismogram_wiener(
                    seis_vx_obs.data(), itmax, nx, seis_vx_filted.data(),
                    filter_wiener_fft_real.data(), filter_wiener_fft_imag.data(), NFFT);
                filter_of_seismogram_wiener(
                    seis_vz_obs.data(), itmax, nx, seis_vz_filted.data(),
                    filter_wiener_fft_real.data(), filter_wiener_fft_imag.data(), NFFT);

                // Save filtered seismograms
                std::vector<float> tmp(nx * itmax);
                for (int it = 0; it < itmax; ++it)
                    for (int ix = 0; ix < nx; ++ix)
                        tmp[it * nx + ix] = seis_vx_filted[it][ix];
                sprintf(filename, "./output/%dsource_seismogram_vx_obs_filted.dat", is + 1);
                fp = fopen(filename, "wb");
                if (fp) { fwrite(tmp.data(), sizeof(float), nx * itmax, fp); fclose(fp); }

                for (int it = 0; it < itmax; ++it)
                    for (int ix = 0; ix < nx; ++ix)
                        tmp[it * nx + ix] = seis_vz_filted[it][ix];
                sprintf(filename, "./output/%dsource_seismogram_vz_obs_filted.dat", is + 1);
                fp = fopen(filename, "wb");
                if (fp) { fwrite(tmp.data(), sizeof(float), nx * itmax, fp); fclose(fp); }
            }
            printf(" Seismogram has been filtered...\n");
        }

        // -------------------------------------------------------
        //  FWI ITERATION LOOP
        // -------------------------------------------------------
        for (int iter = 0; iter < N_iter; ++iter) {

            printf("====================\n");
            printf("ITERATION == %d\n", iter + 1);

            // Initialize model on first iteration of first frequency band
            if (ifreq == 0 && iter == 0) {
                memcpy(vp_n.data(), model.vp.data(), sizeof(float) * ntp);
                memcpy(vs_n.data(), model.vs.data(), sizeof(float) * ntp);
                model.compute_lame();

                // Save initial model
                fp = fopen("./output/ini_vp.dat", "wb");
                if (fp) {
                    for (int ix = g.pml; ix <= g.ntx - g.pml - 1; ++ix)
                        for (int iz = g.pml; iz <= g.ntz - g.pml - 1; ++iz)
                            fwrite(&model.vp[iz * g.ntx + ix], sizeof(float), 1, fp);
                    fclose(fp);
                }
            }

            if (ifreq >= 1 && iter == 0) {
                memcpy(vp_n.data(), model.vp.data(), sizeof(float) * ntp);
                memcpy(vs_n.data(), model.vs.data(), sizeof(float) * ntp);
                model.compute_lame();
            }

            // Zero gradient images
            std::fill(model.lambda.begin(), model.lambda.end(), 0.0f);  // temp reuse
            std::vector<float> image_lambda(ntp, 0.0f), image_mu(ntp, 0.0f);
            std::vector<float> image_sources(ntp, 0.0f), image_receivers(ntp, 0.0f);
            arena_.zero_gradients(stream_compute_);
            CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

            // Rebuild Lame from current vp/vs/rho
            model.compute_lame();
            arena_.upload_model(model, stream_compute_);
            arena_.upload_rick(rick.data(), itmax, stream_compute_);
            CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

            float Misfit_old = 0.0f;

            // Forward + backward per shot
            std::vector<float> bvx_up_((nx+1)*itmax), bvx_bot_((nx+1)*itmax);
            std::vector<float> bvx_l_((g.nz-2)*itmax), bvx_r_((g.nz-2)*itmax);
            std::vector<float> bvz_up_(nx*itmax), bvz_bot_(nx*itmax);
            std::vector<float> bvz_l_((g.nz-1)*itmax), bvz_r_((g.nz-1)*itmax);
            std::vector<float> svx_syn(nx*itmax), svz_syn(nx*itmax);
            std::vector<float> svx_rms(nx*itmax), svz_rms(nx*itmax);

            for (int is = 0; is < ns; ++is) {
                // Forward with border save
                fdtd_cpml_2d_GPU_arena(
                    arena_, g, itmax, cfg_.dt,
                    sources.ix[is], sources.iz[is],
                    1,  // inv_flag=1: save borders
                    svx_syn.data(), svz_syn.data(),
                    bvx_up_.data(), bvx_bot_.data(),
                    bvx_l_.data(), bvx_r_.data(),
                    bvz_up_.data(), bvz_bot_.data(),
                    bvz_l_.data(), bvz_r_.data(),
                    stream_compute_);

                // Residual
                for (int ip = 0; ip < nx * itmax; ++ip) {
                    float obs_vx = cfg_.multiscale
                        ? obs_all.ptr_vx(is)[ip]   // use filtered version loaded below
                        : obs_all.ptr_vx(is)[ip];
                    float obs_vz = cfg_.multiscale
                        ? obs_all.ptr_vz(is)[ip]
                        : obs_all.ptr_vz(is)[ip];
                    // For multiscale: load filtered obs from disk (written above)
                    svx_rms[ip] = obs_vx - svx_syn[ip];
                    svz_rms[ip] = obs_vz - svz_syn[ip];
                }

                if (cfg_.multiscale) {
                    // Reload filtered observed
                    sprintf(filename, "./output/%dsource_seismogram_vx_obs_filted.dat", is + 1);
                    fp = fopen(filename, "rb");
                    if (fp) {
                        std::vector<float> filted(nx * itmax);
                        fread(filted.data(), sizeof(float), nx * itmax, fp); fclose(fp);
                        for (int ip = 0; ip < nx * itmax; ++ip)
                            svx_rms[ip] = filted[ip] - svx_syn[ip];
                    }
                    sprintf(filename, "./output/%dsource_seismogram_vz_obs_filted.dat", is + 1);
                    fp = fopen(filename, "rb");
                    if (fp) {
                        std::vector<float> filted(nx * itmax);
                        fread(filted.data(), sizeof(float), nx * itmax, fp); fclose(fp);
                        for (int ip = 0; ip < nx * itmax; ++ip)
                            svz_rms[ip] = filted[ip] - svz_syn[ip];
                    }
                }

                for (int ip = 0; ip < nx * itmax; ++ip)
                    Misfit_old += svx_rms[ip]*svx_rms[ip] + svz_rms[ip]*svz_rms[ip];

                // Save synthetic seismograms
                sprintf(filename, "./output/%dsource_seismogram_vx_syn.dat", is + 1);
                fp = fopen(filename, "wb");
                if (fp) { fwrite(svx_syn.data(), sizeof(float), nx * itmax, fp); fclose(fp); }

                sprintf(filename, "./output/%dsource_seismogram_vz_syn.dat", is + 1);
                fp = fopen(filename, "wb");
                if (fp) { fwrite(svz_syn.data(), sizeof(float), nx * itmax, fp); fclose(fp); }

                // Backward: accumulate gradient
                fdtd_2d_GPU_backward_arena(
                    arena_, g, itmax, cfg_.dt,
                    sources.ix[is], sources.iz[is],
                    svx_rms.data(), svz_rms.data(),
                    bvx_up_.data(), bvx_bot_.data(),
                    bvx_l_.data(), bvx_r_.data(),
                    bvz_up_.data(), bvz_bot_.data(),
                    bvz_l_.data(), bvz_r_.data(),
                    stream_compute_);
            }

            Misfit_old *= 1.0e+10f;

            // Download gradient
            arena_.download_gradients(
                image_lambda.data(), image_mu.data(),
                image_sources.data(), image_receivers.data(),
                ntp, stream_compute_);
            CUDA_CHECK(cudaStreamSynchronize(stream_compute_));

            // Save gradient images
            sprintf(filename, "./output/%dGradient_lambda.dat", iter + 1);
            fp = fopen(filename, "wb");
            if (fp) { fwrite(image_lambda.data(), sizeof(float), ntp, fp); fclose(fp); }

            printf("Misfit = %15.8e\n", Misfit_old);

            // CG + line search model update
            conjugate_gradient_and_update(
                arena_, g,
                image_lambda.data(),
                model.vp.data(), model.vs.data(), model.rho.data(),
                model.lambda.data(), model.mu.data(), model.lambda_plus_two_mu.data(),
                vp_n.data(), vs_n.data(),
                itmax, cfg_.dt,
                ns, sources.ix.data(), sources.iz.data(),
                rick.data(),
                svx_syn.data(), svz_syn.data(),
                bvx_up_.data(), bvx_bot_.data(),
                bvx_l_.data(), bvx_r_.data(),
                bvz_up_.data(), bvz_bot_.data(),
                bvz_l_.data(), bvz_r_.data(),
                iter, cfg_.multiscale ? 1 : 0,
                Misfit_old,
                Gradient_vp_pre.data(), Gradient_vs_pre.data(),
                dn_vp_pre.data(), dn_vs_pre.data());

            // Update vp_n
            memcpy(vp_n.data(), model.vp.data(), sizeof(float) * ntp);
        }

        // Save model at end of this frequency band
        sprintf(filename, "./output/%dfreq_vp.dat", ifreq + 1);
        fp = fopen(filename, "wb");
        if (fp) {
            for (int ix = g.pml; ix <= g.ntx - g.pml - 1; ++ix)
                for (int iz = g.pml; iz <= g.ntz - g.pml - 1; ++iz)
                    fwrite(&model.vp[iz * g.ntx + ix], sizeof(float), 1, fp);
            fclose(fp);
        }
    }
}

// ---------------------------------------------------------------------------
// update_model / compute_gradient wrappers (unused in run_inversion path above)
// ---------------------------------------------------------------------------

bool FwiEngine::update_model(
    ElasticModel& model,
    const Gradient& grad,
    CGState& cg_state,
    float misfit,
    const CpmlParams& /*cpml*/,
    const float* /*rick*/,
    const SourceArray& /*sources*/,
    const SeismogramBank& /*obs*/)
{
    // Placeholder — full backtracking is done inside conjugate_gradient_and_update
    (void)model; (void)grad; (void)cg_state; (void)misfit;
    return true;
}
