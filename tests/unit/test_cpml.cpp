/*
 * test_cpml.cpp
 *
 * Unit tests for CPML absorbing-boundary coefficient calculation.
 *
 * Key invariants:
 *   - b_x inside the model interior (i >= pml && i < ntx-pml) should equal 1.0
 *     (no attenuation inside the domain — d_x == 0 there)
 *   - b_x at the PML edges should be < 1.0 (absorbing decay)
 *   - a_x should be >= 0.0 everywhere
 *   - Coefficients are monotonic: b_x[0] <= b_x[pml] == 1.0
 */

#include <gtest/gtest.h>
#include "fwi2d/cpml.h"
#include "fwi2d/grid.h"
#include <cmath>
#include <algorithm>

static GridParams make_grid()
{
    GridParams g;
    g.nz = 50; g.nx = 80; g.pml = 10;
    g.dz = 15.0f; g.dx = 15.0f;
    g.compute();
    return g;
}

TEST(CPML, InteriorHasNoAttenuation)
{
    GridParams g = make_grid();
    CpmlParams cpml;
    cpml.compute(g, 20.0f, 0.2f, 1.0e-3f, 3000.0f);

    // Interior x-direction: indices [pml, ntx-pml)
    for(int ix = g.pml; ix < g.ntx - g.pml; ++ix) {
        EXPECT_NEAR(cpml.b_x[ix], 1.0f, 1e-5f)
            << "b_x should be 1 in interior, ix=" << ix;
        EXPECT_NEAR(cpml.b_x_half[ix], 1.0f, 1e-5f)
            << "b_x_half should be 1 in interior, ix=" << ix;
    }

    // Interior z-direction: indices [pml, ntz-pml)
    for(int iz = g.pml; iz < g.ntz - g.pml; ++iz) {
        EXPECT_NEAR(cpml.b_z[iz], 1.0f, 1e-5f)
            << "b_z should be 1 in interior, iz=" << iz;
    }
}

TEST(CPML, BoundaryAbsorbs)
{
    GridParams g = make_grid();
    CpmlParams cpml;
    cpml.compute(g, 20.0f, 0.2f, 1.0e-3f, 3000.0f);

    // The outermost PML cell should attenuate (b < 1.0)
    EXPECT_LT(cpml.b_x[0], 1.0f)
        << "b_x at outer PML edge should attenuate";
    EXPECT_LT(cpml.b_z[0], 1.0f)
        << "b_z at outer PML edge should attenuate";
    EXPECT_LT(cpml.b_x[g.ntx - 1], 1.0f)
        << "b_x at right PML edge should attenuate";
    EXPECT_LT(cpml.b_z[g.ntz - 1], 1.0f)
        << "b_z at bottom PML edge should attenuate";
}

TEST(CPML, CoefficientsNonNegative)
{
    GridParams g = make_grid();
    CpmlParams cpml;
    cpml.compute(g, 20.0f, 0.2f, 1.0e-3f, 3000.0f);

    for(int i = 0; i < g.ntx; ++i) {
        EXPECT_GE(cpml.a_x[i], 0.0f) << "a_x negative at i=" << i;
        EXPECT_GE(cpml.b_x[i], 0.0f) << "b_x negative at i=" << i;
        EXPECT_LE(cpml.b_x[i], 1.0f) << "b_x > 1 at i=" << i;
    }
    for(int i = 0; i < g.ntz; ++i) {
        EXPECT_GE(cpml.a_z[i], 0.0f) << "a_z negative at i=" << i;
        EXPECT_GE(cpml.b_z[i], 0.0f) << "b_z negative at i=" << i;
        EXPECT_LE(cpml.b_z[i], 1.0f) << "b_z > 1 at i=" << i;
    }
}

TEST(CPML, VectorSizesMatchGrid)
{
    GridParams g = make_grid();
    CpmlParams cpml;
    cpml.compute(g, 20.0f, 0.2f, 1.0e-3f, 3000.0f);

    EXPECT_EQ((int)cpml.a_x.size(),      g.ntx);
    EXPECT_EQ((int)cpml.a_x_half.size(), g.ntx);
    EXPECT_EQ((int)cpml.b_x.size(),      g.ntx);
    EXPECT_EQ((int)cpml.b_x_half.size(), g.ntx);
    EXPECT_EQ((int)cpml.k_x.size(),      g.ntx);
    EXPECT_EQ((int)cpml.a_z.size(),      g.ntz);
    EXPECT_EQ((int)cpml.b_z.size(),      g.ntz);
    EXPECT_EQ((int)cpml.k_z.size(),      g.ntz);
}
