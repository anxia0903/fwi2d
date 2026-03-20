/*
 * optimizer.cpp
 *
 * Conjugate gradient optimizer, model update, gradient preprocessing.
 * Extracted and adapted from original elastic_fdtd_2d_cpml_GPU_border_4rd_multiscale.cu
 * (lines ~4566-5144).
 *
 * Key adaptation: conjugate_gradient_and_update() uses fdtd_cpml_2d_GPU_arena()
 * from fdtd_driver.cu instead of the old per-call-malloc fdtd_cpml_2d_GPU().
 */

#include "fwi2d/optimizer.h"
#include "fwi2d/model.h"
#include "fwi2d/filter.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cstring>

// Forward declaration of the arena-based forward driver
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

// ---------------------------------------------------------------------------
// Gradient depth weighting (Preprocess from original)
// ---------------------------------------------------------------------------

void preprocess_gradient(float* P, int nz, int nx, float dx, float dz)
{
    int iz;
    float z,delta1,a,temp,z1,z2;
    (void)dx;

    int iz_depth_one=10;
    int iz_depth_two=15;
    a=3.0f;
    delta1=(float)(iz_depth_two-iz_depth_one)*dz;
    z1=(float)(iz_depth_one-1)*dz;
    z2=(float)(iz_depth_two-1)*dz;

    for(iz=0;iz<nz;iz++)
    {
        z=(float)iz*dz;
        if(z>=0.0f&&z<=z1)   P[iz]=0.0f;
        if(z>z1&&z<=z2)
        {
            temp=z-z1-delta1;
            temp=a*temp*2.0f/delta1;
            temp=temp*temp;
            P[iz]=(float)exp(-0.5f*temp);
        }
        if(z>z2) P[iz]=(float)z/(float)z2*1.5f;
    }

    // Simpler overwrite (same as original code)
    for(iz=0;iz<nz;iz++)
    {
        z=(float)iz*dz;
        if(z>=0.0f&&z<=z1) P[iz]=0.0f;
        if(z>z1)            P[iz]=1.0f;
    }
}

void preprocess_gradient_vs(float* P, int nz, int nx, float dx, float dz)
{
    // Same as vp version in the original code
    preprocess_gradient(P, nz, nx, dx, dz);
}

// ---------------------------------------------------------------------------
// ini_step: initial step size estimation
// ---------------------------------------------------------------------------

void ini_step(float *dn, int np, float *un0)
{
    float vpmax=5500.0f;
    float dnmax=-1.0e20f;
    int ip;
    for(ip=0;ip<np;ip++)
    {
        float v = (float)fabs((double)dn[ip]);
        if(dnmax < v) dnmax = v;
    }
    *un0=vpmax*0.01f/dnmax;
}

// ---------------------------------------------------------------------------
// update_model: apply search direction step to vp (and PML halos)
// ---------------------------------------------------------------------------

void update_model(float *vp, float *vs, float *rho,
                  float *vp_n, float *vs_n,
                  float *dn_vp, float *un_vp,
                  float *dn_vs, float *un_vs,
                  const GridParams& g)
{
    int ip,ipp;
    int iz,ix;
    int ntp=g.ntp, ntz=g.ntz, ntx=g.ntx, pml=g.pml;
    int nx=g.nx;
    (void)vs; (void)rho; (void)vs_n; (void)dn_vs; (void)un_vs;

    // Update interior
    for(iz=pml;iz<=ntz-pml-1;iz++)
    {
        for(ix=pml;ix<=ntx-pml-1;ix++)
        {
            ip=iz*ntx+ix;
            ipp=(iz-pml)*nx+ix-pml;
            vp[ip]=vp_n[ip]+(*un_vp)*dn_vp[ipp];
        }
    }

    // Extrapolate into PML halos (same as original update_model)

    // Top PML
    for(iz=0;iz<=pml-1;iz++)
    {
        for(ix=0;ix<=pml-1;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[pml*ntx+pml];
        }
        for(ix=pml;ix<=ntx-pml-1;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[pml*ntx+ix];
        }
        for(ix=ntx-pml;ix<ntx;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[pml*ntx+ntx-pml-1];
        }
    }

    // Left/right PML
    for(iz=pml;iz<=ntz-pml-1;iz++)
    {
        for(ix=0;ix<=pml-1;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[iz*ntx+pml];
        }
        for(ix=ntx-pml;ix<ntx;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[iz*ntx+ntx-pml-1];
        }
    }

    // Bottom PML
    for(iz=ntz-pml;iz<ntz;iz++)
    {
        for(ix=0;ix<=pml-1;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[(ntz-pml-1)*ntx+pml];
        }
        for(ix=pml;ix<=ntx-pml-1;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[(ntz-pml-1)*ntx+ix];
        }
        for(ix=ntx-pml;ix<ntx;ix++)
        {
            ip=iz*ntx+ix;
            vp[ip]=vp[(ntz-pml-1)*ntx+ntx-pml-1];
        }
    }

    (void)ntp;
}

// ---------------------------------------------------------------------------
// clip_gradient: remove outlier points (same as original logic)
// ---------------------------------------------------------------------------

void clip_gradient(float* grad, int np, float threshold_factor, int iter)
{
    int ip;
    float sum_gradient=0.0f;
    for(ip=0;ip<np;ip++) sum_gradient+=(float)fabs((double)grad[ip]);
    sum_gradient=sum_gradient/(float)np;

    for(ip=0;ip<np;ip++)
    {
        if((float)fabs((double)grad[ip]) > threshold_factor*sum_gradient)
        {
            float sign = (grad[ip] > 0.0f) ? 1.0f : -1.0f;
            grad[ip] = sign * threshold_factor * sum_gradient;
        }
    }

    if(iter>30)
    {
        for(ip=0;ip<np;ip++)
        {
            if((float)fabs((double)grad[ip]) > 5.0f*sum_gradient)
            {
                float sign = (grad[ip] > 0.0f) ? 1.0f : -1.0f;
                grad[ip] = sign * 5.0f * sum_gradient;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// conjugate_gradient_step: Fletcher-Reeves CG direction update
// ---------------------------------------------------------------------------

void conjugate_gradient_step(
    const float* grad_current, const float* grad_prev,
    const float* dn_prev, float* dn_current, int np, int iter)
{
    int ip;
    if(iter==0)
    {
        for(ip=0;ip<np;ip++) dn_current[ip]=-grad_current[ip];
        return;
    }

    float sum1=0.0f, sum2=0.0f;
    for(ip=0;ip<np;ip++)
    {
        sum1+=grad_current[ip]*grad_current[ip];
        sum2+=grad_prev[ip]*grad_prev[ip];
    }
    float beta = (sum2 > 0.0f) ? sum1/sum2 : 0.0f;

    for(ip=0;ip<np;ip++)
        dn_current[ip]=-grad_current[ip]+beta*dn_prev[ip];
}

// ---------------------------------------------------------------------------
// Full conjugate gradient + backtracking line search step
// (combines CG direction + model update with backtracking)
//
// This replaces the original conjugate_gradient() function.
// Uses arena-based forward modeling via fdtd_cpml_2d_GPU_arena.
// ---------------------------------------------------------------------------

void conjugate_gradient_and_update(
    GpuArena& arena,
    const GridParams& g,
    float* Gradient_lambda,
    float* vp, float* vs, float* rho,
    float* lambda, float* mu, float* lambda_plus_two_mu,
    float* vp_n, float* vs_n,
    int itmax, float dt,
    int ns, const int* s_ix, const int* s_iz,
    float* rick,
    float* seismogram_vx_syn, float* seismogram_vz_syn,
    float* vx_borders_up, float* vx_borders_bottom,
    float* vx_borders_left, float* vx_borders_right,
    float* vz_borders_up, float* vz_borders_bottom,
    float* vz_borders_left, float* vz_borders_right,
    int iter, int multiscale,
    float misfit,
    float* Gradient_vp_pre, float* Gradient_vs_pre,
    float* dn_vp_pre, float* dn_vs_pre)
{
    int ntp=g.ntp, ntx=g.ntx, ntz=g.ntz, pml=g.pml;
    int nx=g.nx, nz=g.nz;
    int ip,ipp,iz,ix,is;

    float P[1024]; // max nz
    if(nz > 1024) {
        fprintf(stderr, "ERROR: nz > 1024, increase P buffer in optimizer.cpp\n");
        return;
    }

    int np=nx*nz;

    float *Gradient_vp_all = (float*)malloc(sizeof(float)*ntp);
    float *Gradient_vp     = (float*)malloc(sizeof(float)*np);
    float *dn_vp            = (float*)malloc(sizeof(float)*np);
    float *un0_vp           = (float*)malloc(sizeof(float)*1);
    float *un0_vs           = (float*)malloc(sizeof(float)*1);

    float *seismogram_vx_obs = (float*)malloc(sizeof(float)*nx*itmax);
    float *seismogram_vz_obs = (float*)malloc(sizeof(float)*nx*itmax);
    float *seismogram_vx_rms = (float*)malloc(sizeof(float)*nx*itmax);
    float *seismogram_vz_rms = (float*)malloc(sizeof(float)*nx*itmax);

    float amp_scale=1.0f;

    // Compute vp gradient from lambda gradient
    for(ip=0;ip<ntp;ip++)
        Gradient_vp_all[ip]=-2.0f*rho[ip]*vp_n[ip]*Gradient_lambda[ip]*amp_scale;

    // Extract interior gradient
    for(iz=pml;iz<=ntz-pml-1;iz++)
        for(ix=pml;ix<=ntx-pml-1;ix++)
        {
            ip=iz*ntx+ix;
            ipp=(iz-pml)*nx+ix-pml;
            Gradient_vp[ipp]=Gradient_vp_all[ip];
        }

    // Depth weighting
    preprocess_gradient(P, nz, nx, g.dx, g.dz);
    for(ip=0;ip<np;ip++)
    {
        iz=ip/nx;
        Gradient_vp[ip]=Gradient_vp[ip]*P[iz];
    }

    // Clip outliers
    clip_gradient(Gradient_vp, np, 10.0f, iter);

    // Save gradient
    char filename[230];
    FILE *fp;
    sprintf(filename,"./output/%dGradient_vp.dat",iter+1);
    fp=fopen(filename,"wb");
    if(fp) { fwrite(&Gradient_vp[0],sizeof(float),np,fp); fclose(fp); }

    // Conjugate gradient direction
    conjugate_gradient_step(Gradient_vp, Gradient_vp_pre, dn_vp_pre, dn_vp, np, iter);

    // Save CG state for next iteration
    memcpy(Gradient_vp_pre, Gradient_vp, sizeof(float)*np);
    memcpy(dn_vp_pre, dn_vp, sizeof(float)*np);

    // Initial step size
    ini_step(dn_vp, np, un0_vp);
    *un0_vs = *un0_vp;

    // Backtracking line search
    float Misfit_pre = misfit;
    float Misfit_new = 1.0e+20f;

    printf("Misfit_pre == %15.12f\n", Misfit_pre);
    printf("\n");

    // Temporarily set inv_flag=0 for line search (no border save needed)
    int inv_flag_ls = 0;

    while(Misfit_new > Misfit_pre)
    {
        // Update model
        update_model(vp, vs, rho, vp_n, vs_n, dn_vp, un0_vp, nullptr, un0_vs, g);

        // Recompute Lame parameters
        for(ip=0;ip<ntp;ip++)
        {
            mu[ip]  = rho[ip]*(vs[ip]*vs[ip]);
            lambda[ip] = rho[ip]*(vp[ip]*vp[ip])-2.0f*mu[ip];
            lambda_plus_two_mu[ip] = lambda[ip]+2.0f*mu[ip];
        }

        // Upload updated model to GPU (manual cudaMemcpy to avoid ElasticModel dependency)
        CUDA_CHECK(cudaMemcpy(arena.d_lambda.data(), lambda, sizeof(float)*ntp, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena.d_mu.data(), mu, sizeof(float)*ntp, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena.d_rho.data(), rho, sizeof(float)*ntp, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena.d_lambda_plus_two_mu.data(), lambda_plus_two_mu, sizeof(float)*ntp, cudaMemcpyHostToDevice));

        Misfit_new = 0.0f;

        for(is=0;is<ns;is++)
        {
            fdtd_cpml_2d_GPU_arena(
                arena, g, itmax, dt, s_ix[is], s_iz[is],
                inv_flag_ls,
                seismogram_vx_syn, seismogram_vz_syn,
                vx_borders_up, vx_borders_bottom,
                vx_borders_left, vx_borders_right,
                vz_borders_up, vz_borders_bottom,
                vz_borders_left, vz_borders_right,
                nullptr);

            if(Misfit_new > 1.0f)
            {
                printf("Attention!!!,Misfit is too large!!!\n");
                goto cleanup;
            }

            // Read observed seismograms for this shot
            if(multiscale==1)
            {
                sprintf(filename,"./output/%dsource_seismogram_vx_obs_filted.dat",is+1);
                fp=fopen(filename,"rb");
                if(fp) { fread(&seismogram_vx_obs[0],sizeof(float),nx*itmax,fp); fclose(fp); }

                sprintf(filename,"./output/%dsource_seismogram_vz_obs_filted.dat",is+1);
                fp=fopen(filename,"rb");
                if(fp) { fread(&seismogram_vz_obs[0],sizeof(float),nx*itmax,fp); fclose(fp); }
            }
            else
            {
                sprintf(filename,"./output/%dsource_seismogram_vx_obs.dat",is+1);
                fp=fopen(filename,"rb");
                if(fp) { fread(&seismogram_vx_obs[0],sizeof(float),nx*itmax,fp); fclose(fp); }

                sprintf(filename,"./output/%dsource_seismogram_vz_obs.dat",is+1);
                fp=fopen(filename,"rb");
                if(fp) { fread(&seismogram_vz_obs[0],sizeof(float),nx*itmax,fp); fclose(fp); }
            }

            for(ip=0;ip<nx*itmax;ip++)
            {
                seismogram_vx_rms[ip]=seismogram_vx_obs[ip]-seismogram_vx_syn[ip];
                seismogram_vz_rms[ip]=seismogram_vz_obs[ip]-seismogram_vz_syn[ip];
            }

            for(ip=0;ip<nx*itmax;ip++)
            {
                Misfit_new+=seismogram_vx_rms[ip]*seismogram_vx_rms[ip]+
                            seismogram_vz_rms[ip]*seismogram_vz_rms[ip];
            }
        }

        Misfit_new = Misfit_new * 1.0e+10f;
        printf("Misfit_new == %15.12f\n", Misfit_new);

        *un0_vp = *un0_vp / 2.0f;
    }

cleanup:
    free(seismogram_vx_obs); free(seismogram_vz_obs);
    free(seismogram_vx_rms); free(seismogram_vz_rms);
    free(dn_vp);
    free(un0_vp); free(un0_vs);
    free(Gradient_vp);
    free(Gradient_vp_all);
}
