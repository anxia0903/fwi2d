#include "fwi2d/model.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <stdexcept>

void ElasticModel::allocate() {
    const int n = grid.ntp;
    vp.resize(n, 0.0f);
    vs.resize(n, 0.0f);
    rho.resize(n, 0.0f);
    lambda.resize(n, 0.0f);
    mu.resize(n, 0.0f);
    lambda_plus_two_mu.resize(n, 0.0f);
}

void ElasticModel::compute_lame() {
    const int ntp = grid.ntp;
    // lambda_plus_two_mu = rho * vp^2
    for (int ip = 0; ip < ntp; ++ip)
        lambda_plus_two_mu[ip] = vp[ip] * vp[ip] * 2.0f * rho[ip];
    // mu = rho * vs^2
    for (int ip = 0; ip < ntp; ++ip)
        mu[ip] = vs[ip] * vs[ip] * 2.0f * rho[ip];
    // lambda = lambda_plus_two_mu - 2*mu
    for (int ip = 0; ip < ntp; ++ip)
        lambda[ip] = lambda_plus_two_mu[ip] - 2.0f * mu[ip];
}

void ElasticModel::smooth(int window_size) {
    const int pml = grid.pml;
    const int ntx = grid.ntx;
    const int ntz = grid.ntz;
    const int ntp = grid.ntp;
    const int w = window_size;

    std::vector<float> vp_old(vp);

    for (int iz = pml; iz <= ntz - pml - 1; ++iz) {
        for (int ix = pml; ix <= ntx - pml - 1; ++ix) {
            float sum = 0.0f;
            int number = 0;
            for (int izw = iz - w; izw < iz + w; ++izw) {
                for (int ixw = ix - w; ixw < ix + w; ++ixw) {
                    int ip = izw * ntx + ixw;
                    sum += vp_old[ip];
                    ++number;
                }
            }
            int ip = iz * ntx + ix;
            vp[ip] = sum / number;
        }
    }
}

void ElasticModel::save_vp(const std::string& path) const {
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open " + path);
    const int pml = grid.pml;
    const int ntx = grid.ntx;
    const int ntz = grid.ntz;
    for (int ix = pml; ix <= ntx - pml - 1; ++ix) {
        for (int iz = pml; iz <= ntz - pml - 1; ++iz) {
            float v = vp[iz * ntx + ix];
            fwrite(&v, sizeof(float), 1, fp);
        }
    }
    fclose(fp);
}

ElasticModel ElasticModel::load(const std::string& vp_path,
                                 const std::string& vs_path,
                                 const std::string& rho_path,
                                 const GridParams& g)
{
    ElasticModel m;
    m.grid = g;
    m.allocate();

    const int ntz = g.ntz, ntx = g.ntx, ntp = g.ntp;

    auto read_model = [&](const std::string& path, std::vector<float>& arr) {
        FILE* fp = fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("Cannot open " + path);
        // Original files stored row-by-row: ntz rows, each ntx floats
        std::vector<float> row(ntx);
        for (int iz = 0; iz < ntz; ++iz) {
            size_t nr = fread(row.data(), sizeof(float), ntx, fp);
            if ((int)nr != ntx) {
                fclose(fp);
                throw std::runtime_error("Short read in " + path);
            }
            for (int ix = 0; ix < ntx; ++ix)
                arr[iz * ntx + ix] = row[ix];
        }
        fclose(fp);
    };

    read_model(vp_path,  m.vp);
    read_model(vs_path,  m.vs);
    read_model(rho_path, m.rho);

    return m;
}

// ============================================================
// Standalone utilities (verbatim from original)
// ============================================================

void ricker_wave(float *rick, int itmax, float f0, float t0, float dt)
{
    const float pi = 3.1415927f;
    FILE *fp;

    for (int it = 0; it < itmax; ++it) {
        float temp = pi * f0 * (it * dt - t0);
        temp = temp * temp;
        rick[it] = (1.0f - 2.0f * temp) * expf(-temp);
    }

    fp = fopen("./output/rick.dat", "w");
    if (fp) {
        for (int it = 0; it < itmax; ++it)
            fprintf(fp, "%18f%18f\n", it * dt, rick[it]);
        fclose(fp);
    }
}

void maximum_vector(float *vector, int n, float *maximum_value)
{
    *maximum_value = 1.0e-20f;
    for (int i = 0; i < n; ++i) {
        if (fabsf(vector[i]) > *maximum_value)
            *maximum_value = fabsf(vector[i]);
    }
    printf("maximum_value=%f\n", *maximum_value);
}

void minimum_vector(float *vector, int n, float *minimum_value)
{
    *minimum_value = 1.0e+20f;
    for (int i = 0; i < n; ++i) {
        if (vector[i] < *minimum_value)
            *minimum_value = vector[i];
    }
    printf("minimum_value=%f\n", *minimum_value);
}
