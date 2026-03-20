/*
 * main.cpp
 *
 * Entry point for the refactored fwi2d executable.
 * Mirrors the parameter setup in the original main() but delegates
 * all FWI logic to FwiEngine.
 *
 * Grid / model settings match the 2D Overthrust example from the
 * original elastic_fdtd_2d_cpml_GPU_border_4rd_multiscale.cu.
 */

#include "fwi2d/config.h"
#include "fwi2d/grid.h"
#include "fwi2d/model.h"
#include "fwi2d/fwi_engine.h"
#include <cstdio>

int main(int argc, char** argv)
{
    (void)argc; (void)argv;

    // -----------------------------------------------------------------------
    // 1. Configure grid (Overthrust 2D model)
    // -----------------------------------------------------------------------
    FwiConfig cfg;
    cfg.grid.nz  = 187;
    cfg.grid.nx  = 801;
    cfg.grid.pml = 20;
    cfg.grid.dz  = 15.0f;
    cfg.grid.dx  = 15.0f;
    cfg.grid.compute();       // derives ntz, ntx, ntp

    cfg.itmax = 3000;
    cfg.dt    = 1.0e-3f;
    cfg.f0    = 20.0f;
    cfg.t0    = 0.20f;

    cfg.ns               = 30;
    cfg.multiscale       = true;
    cfg.n_freq_bands     = 6;
    cfg.n_iter_per_freq  = 10;

    cfg.f0_target[0] =  5.0f;
    cfg.f0_target[1] =  8.0f;
    cfg.f0_target[2] = 10.0f;
    cfg.f0_target[3] = 13.0f;
    cfg.f0_target[4] = 16.0f;
    cfg.f0_target[5] = 20.0f;
    for(int i = 0; i < 6; ++i) cfg.t0_target[i] = 0.20f;

    // -----------------------------------------------------------------------
    // 2. Source array: 30 sources, evenly spaced horizontally
    // -----------------------------------------------------------------------
    SourceArray sources;
    {
        int s_iz = cfg.grid.pml + 5;   // shallow row inside PML boundary
        int spacing = cfg.grid.ntx / (cfg.ns + 1);
        for(int is = 0; is < cfg.ns; ++is) {
            sources.iz.push_back(s_iz);
            sources.ix.push_back(spacing * (is + 1));
        }
    }

    // -----------------------------------------------------------------------
    // 3. Load initial velocity model
    // -----------------------------------------------------------------------
    ElasticModel model = ElasticModel::load("input/ini_vp_cut.dat",
                                            "input/ini_vs_cut.dat",
                                            "input/ini_rho_cut.dat",
                                            cfg.grid);
    model.compute_lame();
    model.extend_pml_halos();

    // -----------------------------------------------------------------------
    // 4. Run FWI
    // -----------------------------------------------------------------------
    printf("Starting FWI with %d sources, %d time steps\n", cfg.ns, cfg.itmax);

    FwiEngine engine(cfg);
    engine.run_inversion(model, sources);

    printf("FWI complete. Results written to output/\n");
    return 0;
}
