#pragma once
#include "grid.h"

struct FwiConfig {
    GridParams grid;

    // Time marching
    int   itmax{3000};
    float dt{1.0e-3f};

    // Source wavelet (original Ricker)
    float f0{20.0f};
    float t0{0.20f};

    // Sources
    int ns{30};

    // Multiscale FWI
    bool  multiscale{true};
    int   n_freq_bands{6};
    float f0_target[10]{5.0f, 8.0f, 10.0f, 13.0f, 16.0f, 20.0f};
    float t0_target[10]{0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f};
    int   n_iter_per_freq{10};

    // Kernel options
    bool  use_shared_memory{false};   // Phase 2: enable after completing shared kernels
    bool  output_snapshots{false};

    // Receiver depth: pml + receiver_z_offset
    int   receiver_z_offset{5};
};
