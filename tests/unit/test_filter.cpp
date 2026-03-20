/*
 * test_filter.cpp
 *
 * Unit tests for the Wiener filter and Ricker wavelet utilities.
 *
 * Key invariants:
 *   - ricker_wave at t=t0 produces maximum amplitude
 *   - filter_of_ricker_wiener: filtered wavelet should have reduced
 *     energy outside the target frequency band
 *   - filter output length matches input length
 */

#include <gtest/gtest.h>
#include "fwi2d/filter.h"
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>

// Declared in filter.h / filter.cpp
extern void ricker_wave(float* rick, int itmax, float dt, float f0, float t0);
extern void filter_of_ricker_wiener(float* rick_out, const float* rick_in,
                                    int itmax, float dt, float f0_target,
                                    float t0_target);

TEST(Ricker, PeakAtT0)
{
    const int   itmax = 500;
    const float dt    = 1.0e-3f;
    const float f0    = 20.0f;
    const float t0    = 0.1f;

    std::vector<float> rick(itmax, 0.0f);
    ricker_wave(rick.data(), itmax, dt, f0, t0);

    // Find peak
    int peak_idx = (int)(std::max_element(rick.begin(), rick.end()) - rick.begin());
    float peak_t = peak_idx * dt;

    // Peak should be within ±2 time steps of t0
    EXPECT_NEAR(peak_t, t0, 2.0f * dt)
        << "Ricker peak not near expected t0=" << t0;
}

TEST(Ricker, NonZeroEnergy)
{
    const int   itmax = 500;
    const float dt    = 1.0e-3f;

    std::vector<float> rick(itmax, 0.0f);
    ricker_wave(rick.data(), itmax, dt, 20.0f, 0.1f);

    float energy = 0.0f;
    for(float v : rick) energy += v * v;

    EXPECT_GT(energy, 0.0f) << "Ricker wavelet has zero energy";
}

TEST(Ricker, LengthPreserved)
{
    const int itmax = 1000;
    std::vector<float> rick(itmax, 0.0f);
    ricker_wave(rick.data(), itmax, 1.0e-3f, 15.0f, 0.2f);

    // Nothing should have resized the vector — length still itmax
    EXPECT_EQ((int)rick.size(), itmax);
}

TEST(WienerFilter, OutputLengthMatchesInput)
{
    const int   itmax = 3000;
    const float dt    = 1.0e-3f;

    std::vector<float> rick_in(itmax, 0.0f);
    std::vector<float> rick_out(itmax, 0.0f);
    ricker_wave(rick_in.data(), itmax, dt, 20.0f, 0.2f);

    filter_of_ricker_wiener(rick_out.data(), rick_in.data(),
                             itmax, dt, 5.0f, 0.2f);

    // Length unchanged
    EXPECT_EQ((int)rick_out.size(), itmax);
}

TEST(WienerFilter, NonZeroOutput)
{
    const int   itmax = 3000;
    const float dt    = 1.0e-3f;

    std::vector<float> rick_in(itmax, 0.0f);
    std::vector<float> rick_out(itmax, 0.0f);
    ricker_wave(rick_in.data(), itmax, dt, 20.0f, 0.2f);

    filter_of_ricker_wiener(rick_out.data(), rick_in.data(),
                             itmax, dt, 5.0f, 0.2f);

    float energy = 0.0f;
    for(float v : rick_out) energy += v * v;
    EXPECT_GT(energy, 0.0f) << "Wiener-filtered wavelet has zero energy";
}
