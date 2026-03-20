#pragma once
#include "config.h"
#include "model.h"
#include "data.h"
#include "device_memory.h"
#include "cpml.h"

// Apply gradient depth weighting / preconditioning
void Preprocess(int nz, int nx, float dx, float dz, float *P);
void Preprocess_vs(int nz, int nx, float dx, float dz, float *P);

// Initial step size estimation based on maximum search direction amplitude
void ini_step(float *dn, int np, float *un0);

// Update Vp/Vs model in the PML-extended domain along search direction
// with step size *un_vp (scalar pointer, matches original signature)
void update_model(float *vp, float *vs, float *rho,
                  float *vp_n, float *vs_n,
                  float *dn_vp, float *un_vp, float *dn_vs, float *un_vs,
                  int ntp, int ntz, int ntx, int pml);

// Full conjugate gradient step including line search.
// Uses fdtd_cpml_2d_GPU_arena internally.
void conjugate_gradient(
       float *Gradient_lambda, float *Gradient_mu,
       float *vp, float *vs, float *rho,
       float *lambda, float *mu, float *lambda_plus_two_mu,
       float *vp_n, float *vs_n,
       int ntp, int ntz, int ntx, int nz, int nx, int pml, float dz, float dx,
       float *rick, int itmax, float dt,
       int ns, int *s_ix, int *s_iz,
       float *k_x, float *k_x_half, float *k_z, float *k_z_half,
       float *a_x, float *a_x_half, float *a_z, float *a_z_half,
       float *b_x, float *b_x_half, float *b_z, float *b_z_half,
       float *seismogram_vx_syn, float *seismogram_vz_syn,
       float *vx_borders_up, float *vx_borders_bottom,
       float *vx_borders_left, float *vx_borders_right,
       float *vz_borders_up, float *vz_borders_bottom,
       float *vz_borders_left, float *vz_borders_right,
       int iter, int inv_flag,
       float misfit,
       float *Gradient_vp_pre, float *Gradient_vs_pre,
       float *dn_vp_pre, float *dn_vs_pre,
       GpuArena& arena, const GridParams& g);
