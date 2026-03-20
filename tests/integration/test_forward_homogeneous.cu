/*
 * test_forward_homogeneous.cu
 *
 * Integration test: run one forward shot in a homogeneous medium and verify
 * that the first P-wave arrival in the recorded seismogram matches the
 * expected travel time: t_arrival = offset / vp.
 *
 * Medium: vp=3000 m/s, vs=1700 m/s, rho=2200 kg/m³
 * Grid:   nz=60, nx=120, pml=10, dx=dz=15 m
 * Source: center of grid, z=pml+5
 * Receiver row: z=pml+5, x=[pml ... ntx-pml)
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

#include "fwi2d/grid.h"
#include "fwi2d/config.h"
#include "fwi2d/model.h"
#include "fwi2d/cpml.h"
#include "fwi2d/data.h"
#include "fwi2d/device_memory.h"
#include "fwi2d/filter.h"

// Arena-based forward driver declaration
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

static GridParams make_grid()
{
    GridParams g;
    g.nz = 60; g.nx = 120; g.pml = 10;
    g.dz = 15.0f; g.dx = 15.0f;
    g.compute();
    return g;
}

TEST(ForwardHomogeneous, PWaveArrivalTime)
{
    const float vp_val  = 3000.0f;
    const float vs_val  = 1700.0f;
    const float rho_val = 2200.0f;
    const float dt      = 5.0e-4f;   // 0.5 ms for better time resolution
    const int   itmax   = 600;        // 0.3 s total, enough for far offsets

    GridParams g = make_grid();

    // Build homogeneous model
    ElasticModel model;
    model.grid = g;
    model.vp.assign(g.ntp, vp_val);
    model.vs.assign(g.ntp, vs_val);
    model.rho.assign(g.ntp, rho_val);
    model.lambda.resize(g.ntp);
    model.mu.resize(g.ntp);
    model.lambda_plus_two_mu.resize(g.ntp);
    model.compute_lame();

    // CPML
    CpmlParams cpml;
    cpml.compute(g, 20.0f, 0.2f, dt, vp_val);

    // Source wavelet
    std::vector<float> rick(itmax, 0.0f);
    ricker_wave(rick.data(), itmax, dt, 20.0f, 0.05f);

    // Arena
    GpuArena arena(g, itmax);
    arena.upload_model(model);
    arena.upload_cpml(cpml);
    arena.upload_rick(rick.data(), itmax);

    // Source position: center column, shallow row
    int s_iz = g.pml + 5;
    int s_ix = g.ntx / 2;

    // Receiver row same depth
    int r_iz = s_iz;

    // Borders (not needed for inv_flag=0 but allocate anyway)
    int border_size_x = g.ntx * 4;   // 4 strips: up/bot/left/right, each width=4
    int border_size_z = g.ntz * 4;
    std::vector<float> vx_bup   (border_size_x * itmax, 0.0f);
    std::vector<float> vx_bbot  (border_size_x * itmax, 0.0f);
    std::vector<float> vx_bleft (border_size_z * itmax, 0.0f);
    std::vector<float> vx_bright(border_size_z * itmax, 0.0f);
    std::vector<float> vz_bup   (border_size_x * itmax, 0.0f);
    std::vector<float> vz_bbot  (border_size_x * itmax, 0.0f);
    std::vector<float> vz_bleft (border_size_z * itmax, 0.0f);
    std::vector<float> vz_bright(border_size_z * itmax, 0.0f);

    // Seismograms
    std::vector<float> seis_vx(g.ntx * itmax, 0.0f);
    std::vector<float> seis_vz(g.ntx * itmax, 0.0f);

    arena.zero_forward_wavefield();
    arena.zero_gradients();

    fdtd_cpml_2d_GPU_arena(
        arena, g, itmax, dt,
        s_ix, s_iz,
        0,   // inv_flag = 0: observe only, no border save
        seis_vx.data(), seis_vz.data(),
        vx_bup.data(), vx_bbot.data(), vx_bleft.data(), vx_bright.data(),
        vz_bup.data(), vz_bbot.data(), vz_bleft.data(), vz_bright.data(),
        nullptr);

    cudaDeviceSynchronize();

    // Download seismograms from arena
    arena.download_seismograms(seis_vx.data(), seis_vz.data(),
                               g.ntx, itmax);

    // Check P-wave arrival at 5 receivers at different offsets
    // Receiver is at row r_iz; seismogram layout: seis_vx[ix * itmax + it]
    const float tol_dt = 3.0f * dt;   // ± 3 time steps

    for(int offset_cells : {5, 10, 15, 20, 25}) {
        int rx = s_ix + offset_cells;
        if(rx >= g.ntx - g.pml) continue;

        float offset_m = offset_cells * g.dx;
        float expected_t = offset_m / vp_val;
        int   expected_it = static_cast<int>(expected_t / dt);

        // Find first non-trivial amplitude in vx seismogram at this receiver
        const float* trace = seis_vx.data() + rx * itmax;
        float        max_amp = 0.0f;
        for(int it = 0; it < itmax; ++it)
            if(std::fabs(trace[it]) > max_amp)
                max_amp = std::fabs(trace[it]);

        float threshold = 0.05f * max_amp;   // 5% of peak
        int   first_arrival_it = -1;
        for(int it = 0; it < itmax; ++it) {
            if(std::fabs(trace[it]) > threshold) {
                first_arrival_it = it;
                break;
            }
        }

        ASSERT_GE(first_arrival_it, 0)
            << "No arrival detected at offset=" << offset_cells << " cells";

        EXPECT_NEAR(static_cast<float>(first_arrival_it),
                    static_cast<float>(expected_it),
                    tol_dt / dt)
            << "P-wave arrival time mismatch at offset=" << offset_m << " m"
            << " (expected it=" << expected_it
            << " got it=" << first_arrival_it << ")";
    }
}
