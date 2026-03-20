#pragma once
#include "grid.h"
#include <vector>
#include <string>

struct ElasticModel {
    std::vector<float> vp, vs, rho;
    std::vector<float> lambda, mu, lambda_plus_two_mu;
    GridParams grid;

    void allocate();
    void compute_lame();
    void smooth(int window_size = 1);
    void save_vp(const std::string& path) const;

    // Load from flat binary files (row-major, ntz rows x ntx cols)
    static ElasticModel load(const std::string& vp_path,
                             const std::string& vs_path,
                             const std::string& rho_path,
                             const GridParams& g);
};

// Standalone utilities
void ricker_wave(float *rick, int itmax, float f0, float t0, float dt);
void maximum_vector(float *vector, int n, float *maximum_value);
void minimum_vector(float *vector, int n, float *minimum_value);
