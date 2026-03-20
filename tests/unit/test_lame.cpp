/*
 * test_lame.cpp
 *
 * Unit tests for Lame parameter conversion (ElasticModel::compute_lame).
 *
 * Known values for a homogeneous medium:
 *   vp=2000 m/s, vs=1000 m/s, rho=2000 kg/m³
 *   => mu = rho * vs^2 = 2000 * 1e6 = 2e9 Pa
 *   => lambda = rho * vp^2 - 2*mu = 2000*4e6 - 2*2e9 = 8e9 - 4e9 = 4e9 Pa
 *   => lambda + 2*mu = 8e9 Pa
 */

#include <gtest/gtest.h>
#include "fwi2d/model.h"
#include "fwi2d/grid.h"
#include <cmath>

static GridParams make_tiny_grid()
{
    GridParams g;
    g.nz = 5; g.nx = 5; g.pml = 1;
    g.dz = 15.0f; g.dx = 15.0f;
    g.compute();
    return g;
}

TEST(Lame, HomogeneousMedium)
{
    GridParams g = make_tiny_grid();
    ElasticModel m;
    m.grid = g;

    const float vp  = 2000.0f;
    const float vs  = 1000.0f;
    const float rho = 2000.0f;

    m.vp.assign(g.ntp, vp);
    m.vs.assign(g.ntp, vs);
    m.rho.assign(g.ntp, rho);
    m.lambda.resize(g.ntp);
    m.mu.resize(g.ntp);
    m.lambda_plus_two_mu.resize(g.ntp);

    m.compute_lame();

    const float expected_mu         = rho * vs * vs;           // 2e9
    const float expected_lambda     = rho * vp * vp - 2.0f * expected_mu; // 4e9
    const float expected_lp2mu      = expected_lambda + 2.0f * expected_mu; // 8e9

    const float tol = 1.0f;   // 1 Pa tolerance (exact float arithmetic expected)

    for(int i = 0; i < g.ntp; ++i) {
        EXPECT_NEAR(m.mu[i],               expected_mu,     tol) << "mu mismatch at i=" << i;
        EXPECT_NEAR(m.lambda[i],           expected_lambda, tol) << "lambda mismatch at i=" << i;
        EXPECT_NEAR(m.lambda_plus_two_mu[i], expected_lp2mu, tol) << "lp2mu mismatch at i=" << i;
    }
}

TEST(Lame, MuNonNegative)
{
    GridParams g = make_tiny_grid();
    ElasticModel m;
    m.grid = g;

    m.vp.assign(g.ntp, 3000.0f);
    m.vs.assign(g.ntp, 1700.0f);
    m.rho.assign(g.ntp, 2200.0f);
    m.lambda.resize(g.ntp);
    m.mu.resize(g.ntp);
    m.lambda_plus_two_mu.resize(g.ntp);

    m.compute_lame();

    for(int i = 0; i < g.ntp; ++i) {
        EXPECT_GE(m.mu[i], 0.0f)  << "mu negative at i=" << i;
        EXPECT_GE(m.lambda[i], 0.0f) << "lambda negative at i=" << i;
    }
}

TEST(Lame, LambdaPlusTwoMuConsistency)
{
    GridParams g = make_tiny_grid();
    ElasticModel m;
    m.grid = g;

    m.vp.assign(g.ntp, 2500.0f);
    m.vs.assign(g.ntp, 1200.0f);
    m.rho.assign(g.ntp, 1800.0f);
    m.lambda.resize(g.ntp);
    m.mu.resize(g.ntp);
    m.lambda_plus_two_mu.resize(g.ntp);

    m.compute_lame();

    for(int i = 0; i < g.ntp; ++i) {
        float expected = m.lambda[i] + 2.0f * m.mu[i];
        EXPECT_NEAR(m.lambda_plus_two_mu[i], expected, 1.0f)
            << "lambda_plus_two_mu inconsistency at i=" << i;
    }
}
