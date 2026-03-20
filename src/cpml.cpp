#include "fwi2d/cpml.h"
#include <cstdlib>
#include <cmath>

void CpmlParams::compute(const GridParams& g, float f0, float t0, float dt, float vp_max)
{
    const int ntz = g.ntz, ntx = g.ntx;
    const int nz = g.nz,   nx = g.nx;
    const int pml = g.pml;
    const float dx = g.dx;

    int   N = 2;
    float thickness_of_pml;
    float Rc  = 1.0e-3f;
    float d0;
    const float pi = 3.1415927f;
    float alpha_max = pi * 15.0f;

    // Force Vpmax as in original code
    float Vpmax = 5000.0f;

    if (dx >= 5.0f && dx <= 10.0f) thickness_of_pml = pml * 3.0f;
    if (dx > 10.0f)                 thickness_of_pml = pml * 10.0f;

    d0 = -(N + 1) * Vpmax * logf(Rc) / (2.0f * thickness_of_pml);

    // Allocate
    a_x.assign(ntx, 0.0f);      a_x_half.assign(ntx, 0.0f);
    a_z.assign(ntz, 0.0f);      a_z_half.assign(ntz, 0.0f);
    b_x.assign(ntx, 0.0f);      b_x_half.assign(ntx, 0.0f);
    b_z.assign(ntz, 0.0f);      b_z_half.assign(ntz, 0.0f);
    k_x.assign(ntx, 1.0f);      k_x_half.assign(ntx, 1.0f);
    k_z.assign(ntz, 1.0f);      k_z_half.assign(ntz, 1.0f);
    d_x.assign(ntx, 0.0f);      d_x_half.assign(ntx, 0.0f);
    d_z.assign(ntz, 0.0f);      d_z_half.assign(ntz, 0.0f);

    std::vector<float> alpha_x(ntx, 0.0f),      alpha_x_half(ntx, 0.0f);
    std::vector<float> alpha_z(ntz, 0.0f),      alpha_z_half(ntz, 0.0f);

    // X direction
    float x_start = pml * dx;
    float x_end   = (ntx - pml - 1) * dx;

    for (int ix = 0; ix < ntx; ++ix) {
        float x_current = ix * dx;
        if (x_current <= x_start) {
            float delta_x = x_start - x_current;
            d_x[ix] = d0 * powf(delta_x / thickness_of_pml, 2);
            k_x[ix] = 1.0f;
            alpha_x[ix] = alpha_max * (1.0f - (delta_x / thickness_of_pml)) + 0.1f * alpha_max;
        }
        if (x_current >= x_end) {
            float delta_x = x_current - x_end;
            d_x[ix] = d0 * powf(delta_x / thickness_of_pml, 2);
            k_x[ix] = 1.0f;
            alpha_x[ix] = alpha_max * (1.0f - (delta_x / thickness_of_pml)) + 0.1f * alpha_max;
        }
    }

    for (int ix = 0; ix < ntx; ++ix) {
        float x_current = (ix + 0.5f) * dx;
        if (x_current <= x_start) {
            float delta_x = x_start - x_current;
            d_x_half[ix] = d0 * powf(delta_x / thickness_of_pml, 2);
            k_x_half[ix] = 1.0f;
            alpha_x_half[ix] = alpha_max * (1.0f - (delta_x / thickness_of_pml)) + 0.1f * alpha_max;
        }
        if (x_current >= x_end) {
            float delta_x = x_current - x_end;
            d_x_half[ix] = d0 * powf(delta_x / thickness_of_pml, 2);
            k_x_half[ix] = 1.0f;
            alpha_x_half[ix] = alpha_max * (1.0f - (delta_x / thickness_of_pml)) + 0.1f * alpha_max;
        }
    }

    for (int ix = 0; ix < ntx; ++ix) {
        if (alpha_x[ix] < 0.0f)      alpha_x[ix] = 0.0f;
        if (alpha_x_half[ix] < 0.0f) alpha_x_half[ix] = 0.0f;

        b_x[ix] = expf(-(d_x[ix] / k_x[ix] + alpha_x[ix]) * dt);
        if (d_x[ix] > 1.0e-6f)
            a_x[ix] = d_x[ix] / (k_x[ix] * (d_x[ix] + k_x[ix] * alpha_x[ix])) * (b_x[ix] - 1.0f);

        b_x_half[ix] = expf(-(d_x_half[ix] / k_x_half[ix] + alpha_x_half[ix]) * dt);
        if (d_x_half[ix] > 1.0e-6f)
            a_x_half[ix] = d_x_half[ix] / (k_x_half[ix] * (d_x_half[ix] + k_x_half[ix] * alpha_x_half[ix])) * (b_x_half[ix] - 1.0f);
    }

    // Z direction
    float z_start = pml * dx;
    float z_end   = (ntz - pml - 1) * dx;

    for (int iz = 0; iz < ntz; ++iz) {
        float z_current = iz * dx;
        if (z_current <= z_start) {
            float delta_z = z_start - z_current;
            d_z[iz] = d0 * powf(delta_z / thickness_of_pml, 2);
            k_z[iz] = 1.0f;
            alpha_z[iz] = alpha_max * (1.0f - (delta_z / thickness_of_pml)) + 0.1f * alpha_max;
        }
        if (z_current >= z_end) {
            float delta_z = z_current - z_end;
            d_z[iz] = d0 * powf(delta_z / thickness_of_pml, 2);
            k_z[iz] = 1.0f;
            alpha_z[iz] = alpha_max * (1.0f - (delta_z / thickness_of_pml)) + 0.1f * alpha_max;
        }
    }

    for (int iz = 0; iz < ntz; ++iz) {
        float z_current = (iz + 0.5f) * dx;
        if (z_current <= z_start) {
            float delta_z = z_start - z_current;
            d_z_half[iz] = d0 * powf(delta_z / thickness_of_pml, 2);
            k_z_half[iz] = 1.0f;
            alpha_z_half[iz] = alpha_max * (1.0f - (delta_z / thickness_of_pml)) + 0.1f * alpha_max;
        }
        if (z_current >= z_end) {
            float delta_z = z_current - z_end;
            d_z_half[iz] = d0 * powf(delta_z / thickness_of_pml, 2);
            k_z_half[iz] = 1.0f;
            alpha_z_half[iz] = alpha_max * (1.0f - (delta_z / thickness_of_pml)) + 0.1f * alpha_max;
        }
    }

    for (int iz = 0; iz < ntz; ++iz) {
        if (alpha_z[iz] < 0.0f)      alpha_z[iz] = 0.0f;
        if (alpha_z_half[iz] < 0.0f) alpha_z_half[iz] = 0.0f;

        b_z[iz] = expf(-(d_z[iz] / k_z[iz] + alpha_z[iz]) * dt);
        if (d_z[iz] > 1.0e-6f)
            a_z[iz] = d_z[iz] / (k_z[iz] * (d_z[iz] + k_z[iz] * alpha_z[iz])) * (b_z[iz] - 1.0f);

        b_z_half[iz] = expf(-(d_z_half[iz] / k_z_half[iz] + alpha_z_half[iz]) * dt);
        if (d_z_half[iz] > 1.0e-6f)
            a_z_half[iz] = d_z_half[iz] / (k_z_half[iz] * (d_z_half[iz] + k_z_half[iz] * alpha_z_half[iz])) * (b_z_half[iz] - 1.0f);
    }
}
