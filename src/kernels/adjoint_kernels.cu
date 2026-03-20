/*
 * adjoint_kernels.cu
 *
 * Adjoint (backward-propagated) wavefield kernels for FWI gradient computation.
 * Extracted verbatim from original source.
 * Includes both standard CPML adjoint kernels and "mine" variants.
 */

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__constant__ float c[2] = {9.0f/8.0f, -1.0f/24.0f};


// ============================================================
// Reconstruction kernels: reconstruct forward wavefield
// time-reversed from borders (no CPML, with boundary handling)
// ============================================================

__global__ void fdtd_2d_GPU_kernel_sigmaxx_sigmazz_backward(
    float *rick,
    float *lambda, float *lambda_plus_two_mu,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    int ntp, int ntx, int ntz, int pml,
    float dx, float dz, float dt, int s_ix, int s_iz, int it
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dvx_dx,dvz_dz;
    int ip;

    if(iz>=pml+1&&iz<ntz-pml-1&&ix>=pml+1&&ix<ntx-pml-1)
    {
       ip=ntx*iz+ix;
       dvx_dx=(c[0]*(vx[ip]-vx[ip-1])+
               c[1]*(vx[ip+1]-vx[ip-2]))*one_over_dx;
       dvz_dz=(c[0]*(vz[ip]-vz[ip-ntx])+
               c[1]*(vz[ip+ntx]-vz[ip-2*ntx]))*one_over_dz;

       sigmaxx[ip]=(lambda_plus_two_mu[ip]*(dvx_dx)+
                    lambda[ip]*(dvz_dz))*dt+
                    sigmaxx[ip];

       sigmazz[ip]=(lambda_plus_two_mu[ip]*(dvz_dz)+
                    lambda[ip]*(dvx_dx))*dt+
                    sigmazz[ip];

       if(iz==s_iz&&ix==s_ix)
       {
          sigmaxx[ip]=sigmaxx[ip]-rick[it+1];
          sigmazz[ip]=sigmazz[ip]-rick[it+1];
       }
    }

    if(iz==pml&&ix>=pml&&ix<=ntx-pml-1||
       iz==ntz-pml-1&&ix>=pml&&ix<=ntx-pml-1||
       ix==pml&&iz>=pml+1&&iz<=ntz-pml-2||
       ix==ntx-pml-1&&iz>=pml+1&&iz<=ntz-pml-2)
    {
       ip=ntx*iz+ix;

       dvx_dx=(vx[ip]-vx[ip-1])*one_over_dx;
       dvz_dz=(vz[ip]-vz[ip-ntx])*one_over_dz;

       sigmaxx[ip]=(lambda_plus_two_mu[ip]*(dvx_dx)+
                    lambda[ip]*(dvz_dz))*dt+
                    sigmaxx[ip];

       sigmazz[ip]=(lambda_plus_two_mu[ip]*(dvz_dz)+
                    lambda[ip]*(dvx_dx))*dt+
                    sigmazz[ip];
    }

    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_sigmaxz_backward(
    float *mu,
    float *vx, float *vz, float *sigmaxz,
    int ntp, int ntx, int ntz, int pml,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;
    float dvx_dz,dvz_dx;
    float mu_half_x_half_z;

    int ip;

    if(iz>=pml+1&&iz<ntz-pml-2&&ix>=pml+1&&ix<ntx-pml-2)
    {
       ip=ntx*iz+ix;

       dvz_dx=(c[0]*(vz[ip+1]-vz[ip])+
               c[1]*(vz[ip+2]-vz[ip-1]))*one_over_dx;
       dvx_dz=(c[0]*(vx[ip+ntx]-vx[ip])+
               c[1]*(vx[ip+2*ntx]-vx[ip-ntx]))*one_over_dz;

       mu_half_x_half_z=0.25f*(mu[ip]+mu[ip+ntx]+mu[ip+1]+mu[ip+ntx+1]);

       sigmaxz[ip]=mu_half_x_half_z*(dvz_dx+
                                     dvx_dz)*dt+
                                     sigmaxz[ip];
    }

    if(iz==pml&&ix>=pml&&ix<=ntx-pml-2||
       iz==ntz-pml-2&&ix>=pml&&ix<=ntx-pml-2||
       ix==pml&&iz>=pml+1&&iz<=ntz-pml-3||
       ix==ntx-pml-2&&iz>=pml+1&&iz<=ntz-pml-3)
    {
       ip=ntx*iz+ix;

       dvz_dx=(vz[ip+1]-vz[ip])*one_over_dx;
       dvx_dz=(vx[ip+ntx]-vx[ip])*one_over_dz;

       mu_half_x_half_z=0.25f*(mu[ip]+mu[ip+ntx]+mu[ip+1]+mu[ip+ntx+1]);

       sigmaxz[ip]=mu_half_x_half_z*(dvz_dx+
                                     dvx_dz)*dt+
                                     sigmaxz[ip];
    }

    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_vx_backward(
    float *rho,
    float *vx, float *sigmaxx, float *sigmaxz,
    int ntp, int ntx, int ntz, int pml,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    int ip;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dx,dsigmaxz_dz;
    float one_over_rho_half_x;

    if(iz>=pml+2&&iz<=ntz-pml-3&&ix>=pml+1&&ix<=ntx-pml-3)
    {
       ip=(iz*ntx+ix);
       dsigmaxx_dx=(c[0]*(sigmaxx[ip+1]-sigmaxx[ip])+
                    c[1]*(sigmaxx[ip+2]-sigmaxx[ip-1]))*one_over_dx;
       dsigmaxz_dz=(c[0]*(sigmaxz[ip]-sigmaxz[ip-ntx])+
                    c[1]*(sigmaxz[ip+ntx]-sigmaxz[ip-2*ntx]))*one_over_dz;

       one_over_rho_half_x=1.0f/(0.5f*(rho[ip]+rho[ip+1]));

       vx[ip]=dt*one_over_rho_half_x*(dsigmaxx_dx
                                     +dsigmaxz_dz)
                                     +vx[ip];
    }

    if(iz==pml+1&&ix>=pml&&ix<=ntx-pml-2||
       iz==ntz-pml-2&&ix>=pml&&ix<=ntx-pml-2||
       ix==pml&&iz>=pml+2&&iz<=ntz-pml-3||
       ix==ntx-pml-2&&iz>=pml+2&&iz<=ntz-pml-3)
    {
       ip=(iz*ntx+ix);
       dsigmaxx_dx=(sigmaxx[ip+1]-sigmaxx[ip])*one_over_dx;
       dsigmaxz_dz=(sigmaxz[ip]-sigmaxz[ip-ntx])*one_over_dz;

       one_over_rho_half_x=1.0f/(0.5f*(rho[ip]+rho[ip+1]));

       vx[ip]=dt*one_over_rho_half_x*(dsigmaxx_dx
                                     +dsigmaxz_dz)
                                     +vx[ip];
    }
    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_vz_backward(
    float *rho,
    float *vz, float *sigmaxz, float *sigmazz,
    int ntp, int ntx, int ntz, int pml,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxz_dx,dsigmazz_dz;

    float one_over_rho_half_z;

    int ip;

    if(iz>=pml+1&&iz<=ntz-pml-3&&ix>=pml+2&&ix<=ntx-pml-3)
    {
       ip=iz*ntx+ix;
       dsigmaxz_dx=(c[0]*(sigmaxz[ip]-sigmaxz[ip-1])+
                    c[1]*(sigmaxz[ip+1]-sigmaxz[ip-2]))*one_over_dx;
       dsigmazz_dz=(c[0]*(sigmazz[ip+ntx]-sigmazz[ip])+
                    c[1]*(sigmazz[ip+2*ntx]-sigmazz[ip-ntx]))*one_over_dz;

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));

       vz[ip]=dt*one_over_rho_half_z*(dsigmaxz_dx
                                     +dsigmazz_dz)
                                     +vz[ip];
    }

    if(iz==pml&&ix>=pml+1&&ix<=ntx-pml-2||
       iz==ntz-pml-2&&ix>=pml+1&&ix<=ntx-pml-2||
       ix==pml+1&&iz>=pml+1&&iz<=ntz-pml-3||
       ix==ntx-pml-2&&iz>=pml+1&&iz<=ntz-pml-3)
    {
       ip=iz*ntx+ix;
       dsigmaxz_dx=(sigmaxz[ip]-sigmaxz[ip-1])*one_over_dx;
       dsigmazz_dz=(sigmazz[ip+ntx]-sigmazz[ip])*one_over_dz;

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));

       vz[ip]=dt*one_over_rho_half_z*(dsigmaxz_dx
                                     +dsigmazz_dz)
                                     +vz[ip];
    }

    __syncthreads();
}


// ============================================================
// CPML adjoint kernels (propagate adjoint wavefield backward)
// ============================================================

__global__ void fdtd_cpml_2d_GPU_kernel_vx_backward(
    float *rho,
    float *a_x_half, float *a_z,
    float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vx_rms, int it, int pml,
    int receiver_z
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    int ip;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dx,dsigmaxz_dz;
    float one_over_rho_half_x;

    if(iz>=2&&iz<ntz-1&&ix>=1&&ix<ntx-2)
    {
       ip=iz*ntx+ix;
       dsigmaxx_dx=(c[0]*(sigmaxx[ip+1]-sigmaxx[ip])+
                    c[1]*(sigmaxx[ip+2]-sigmaxx[ip-1]))*one_over_dx;
       dsigmaxz_dz=(c[0]*(sigmaxz[ip]-sigmaxz[ip-ntx])+
                    c[1]*(sigmaxz[ip+ntx]-sigmaxz[ip-2*ntx]))*one_over_dz;

       phi_sigmaxx_x[ip]=b_x_half[ix]*phi_sigmaxx_x[ip]+a_x_half[ix]*dsigmaxx_dx;
       phi_sigmaxz_z[ip]=b_z[iz]*phi_sigmaxz_z[ip]+a_z[iz]*dsigmaxz_dz;

       one_over_rho_half_x=1.0f/(0.5f*(rho[ip]+rho[ip+1]));

       vx[ip]=dt*one_over_rho_half_x*(dsigmaxx_dx+phi_sigmaxx_x[ip]
                                     +dsigmaxz_dz+phi_sigmaxz_z[ip])
                                     +vx[ip];
    }
    __syncthreads();

    // Seismogram injection
    if(ix>=pml&&ix<=ntx-pml-1&&iz==receiver_z)
    {
       vx[ip]=seismogram_vx_rms[it*(ntx-2*pml)+ix-pml];
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_vz_backward(
    float *rho,
    float *a_x, float *a_z_half,
    float *b_x, float *b_z_half,
    float *vz, float *sigmaxz, float *sigmazz,
    float *phi_sigmaxz_x, float *phi_sigmazz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vz_rms, int it, int pml,
    int receiver_z
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxz_dx,dsigmazz_dz;

    float one_over_rho_half_z;

    int ip;

    if(iz>=1&&iz<ntz-2&&ix>=2&&ix<ntx-1)
    {
       ip=iz*ntx+ix;
       dsigmaxz_dx=(c[0]*(sigmaxz[ip]-sigmaxz[ip-1])+
                    c[1]*(sigmaxz[ip+1]-sigmaxz[ip-2]))*one_over_dx;
       dsigmazz_dz=(c[0]*(sigmazz[ip+ntx]-sigmazz[ip])+
                    c[1]*(sigmazz[ip+2*ntx]-sigmazz[ip-ntx]))*one_over_dz;

       phi_sigmaxz_x[ip]=b_x[ix]*phi_sigmaxz_x[ip]+a_x[ix]*dsigmaxz_dx;
       phi_sigmazz_z[ip]=b_z_half[iz]*phi_sigmazz_z[ip]+a_z_half[iz]*dsigmazz_dz;

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));

       vz[ip]=dt*one_over_rho_half_z*(dsigmaxz_dx+phi_sigmaxz_x[ip]
                                     +dsigmazz_dz+phi_sigmazz_z[ip])
                                     +vz[ip];
    }
    __syncthreads();

    if(ix>=pml&&ix<=ntx-pml-1&&iz==receiver_z)
    {
       vz[ip]=seismogram_vz_rms[it*(ntx-2*pml)+ix-pml];
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz_backward(
    float *lambda, float *lambda_plus_two_mu,
    float *a_x, float *a_z,
    float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dvx_dx,dvz_dz;
    int ip;

    if(iz>=2&&iz<ntz-1&&ix>=2&&ix<ntx-1)
    {
       ip=iz*ntx+ix;
       dvx_dx=(c[0]*(vx[ip]-vx[ip-1])+
               c[1]*(vx[ip+1]-vx[ip-2]))*one_over_dx;
       dvz_dz=(c[0]*(vz[ip]-vz[ip-ntx])+
               c[1]*(vz[ip+ntx]-vz[ip-2*ntx]))*one_over_dz;

       phi_vx_x[ip]=b_x[ix]*phi_vx_x[ip]+a_x[ix]*dvx_dx;
       phi_vz_z[ip]=b_z[iz]*phi_vz_z[ip]+a_z[iz]*dvz_dz;


       sigmaxx[ip]=(lambda_plus_two_mu[ip]*(dvx_dx+phi_vx_x[ip])+
                    lambda[ip]*(dvz_dz+phi_vz_z[ip]))*dt+
                    sigmaxx[ip];

       sigmazz[ip]=(lambda_plus_two_mu[ip]*(dvz_dz+phi_vz_z[ip])+
                    lambda[ip]*(dvx_dx+phi_vx_x[ip]))*dt+
                    sigmazz[ip];
    }

    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz_backward(
    float *mu,
    float *a_x_half, float *a_z_half,
    float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz,
    float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;
    float dvx_dz,dvz_dx;
    float mu_half_x_half_z;

    int ip;

     if(iz>=1&&iz<ntz-2&&ix>=1&&ix<ntx-2)
     {
        ip=iz*ntx+ix;
        dvz_dx=(c[0]*(vz[ip+1]-vz[ip])+
                c[1]*(vz[ip+2]-vz[ip-1]))*one_over_dx;
        dvx_dz=(c[0]*(vx[ip+ntx]-vx[ip])+
                c[1]*(vx[ip+2*ntx]-vx[ip-ntx]))*one_over_dz;

        phi_vz_x[ip]=b_x_half[ix]*phi_vz_x[ip]+a_x_half[ix]*dvz_dx;
        phi_vx_z[ip]=b_z_half[iz]*phi_vx_z[ip]+a_z_half[iz]*dvx_dz;

        mu_half_x_half_z=0.25f*(mu[ip]+mu[ip+ntx]+mu[ip+1]+mu[ip+ntx+1]);

        sigmaxz[ip]=mu_half_x_half_z*(dvz_dx+phi_vz_x[ip]+
                                      dvx_dz+phi_vx_z[ip])*dt+
                                      sigmaxz[ip];
     }

     __syncthreads();
}


// ============================================================
// "mine" backward variants (alternative adjoint formulation)
// ============================================================

__global__ void fdtd_cpml_2d_GPU_kernel_vx_mine_backward(
    float *rho, float *lambda, float *mu, float *lambda_plus_two_mu,
    float *a_x_half, float *a_z,
    float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmazz, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmazz_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vx_rms, int it, int pml,
    int receiver_z
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    int ip;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dx,dsigmazz_dx,dsigmaxz_dz;
    float one_over_rho_half_x;
    float lambda_half_x, mu_half_x, lambda_plus_two_mu_half_x;

    if(iz>=2&&iz<ntz-1&&ix>=1&&ix<ntx-2)
    {
       ip=iz*ntx+ix;
       dsigmaxx_dx=(c[0]*(sigmaxx[ip+1]-sigmaxx[ip])+
                    c[1]*(sigmaxx[ip+2]-sigmaxx[ip-1]))*one_over_dx;
       dsigmazz_dx=(c[0]*(sigmazz[ip+1]-sigmazz[ip])+
                    c[1]*(sigmazz[ip+2]-sigmazz[ip-1]))*one_over_dx;
       dsigmaxz_dz=(c[0]*(sigmaxz[ip]-sigmaxz[ip-ntx])+
                    c[1]*(sigmaxz[ip+ntx]-sigmaxz[ip-2*ntx]))*one_over_dz;

       phi_sigmaxx_x[ip]=b_x_half[ix]*phi_sigmaxx_x[ip]+a_x_half[ix]*dsigmaxx_dx;
       phi_sigmazz_x[ip]=b_x_half[ix]*phi_sigmazz_x[ip]+a_x_half[ix]*dsigmazz_dx;
       phi_sigmaxz_z[ip]=b_z[iz]*phi_sigmaxz_z[ip]+a_z[iz]*dsigmaxz_dz;

       one_over_rho_half_x=1.0f/(0.5f*(rho[ip]+rho[ip+1]));
       lambda_half_x=(lambda[ip]+lambda[ip+1])/2.0f;
       mu_half_x=(mu[ip]+mu[ip+1])/2.0f;
       lambda_plus_two_mu_half_x=(lambda_plus_two_mu[ip]+lambda_plus_two_mu[ip+1])/2.0f;

       vx[ip]=dt*one_over_rho_half_x*(lambda_plus_two_mu_half_x*(dsigmaxx_dx+phi_sigmaxx_x[ip])
                                     +lambda_half_x*(dsigmazz_dx+phi_sigmazz_x[ip])
                                     +mu_half_x*(dsigmaxz_dz+phi_sigmaxz_z[ip]))
                                     +vx[ip];
    }
    __syncthreads();

    // Seismogram injection
    if(ix>=pml&&ix<=ntx-pml-1&&iz==receiver_z)
    {
       vx[ip]=seismogram_vx_rms[it*(ntx-2*pml)+ix-pml];
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_vz_mine_backward(
    float *rho, float *lambda, float *mu, float *lambda_plus_two_mu,
    float *a_x, float *a_z_half,
    float *b_x, float *b_z_half,
    float *vz, float *sigmaxx, float *sigmazz, float *sigmaxz,
    float *phi_sigmaxx_z, float *phi_sigmazz_z, float *phi_sigmaxz_x,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vz_rms, int it, int pml,
    int receiver_z
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dz,dsigmazz_dz,dsigmaxz_dx;
    float one_over_rho_half_z;
    float lambda_half_z, mu_half_z, lambda_plus_two_mu_half_z;

    int ip;

    if(iz>=1&&iz<ntz-2&&ix>=2&&ix<ntx-1)
    {
       ip=iz*ntx+ix;

       dsigmaxx_dz=(c[0]*(sigmaxx[ip+ntx]-sigmaxx[ip])+
                    c[1]*(sigmaxx[ip+2*ntx]-sigmaxx[ip-ntx]))*one_over_dz;
       dsigmaxz_dx=(c[0]*(sigmaxz[ip]-sigmaxz[ip-1])+
                    c[1]*(sigmaxz[ip+1]-sigmaxz[ip-2]))*one_over_dx;
       dsigmazz_dz=(c[0]*(sigmazz[ip+ntx]-sigmazz[ip])+
                    c[1]*(sigmazz[ip+2*ntx]-sigmazz[ip-ntx]))*one_over_dz;

       phi_sigmaxz_x[ip]=b_x[ix]*phi_sigmaxz_x[ip]+a_x[ix]*dsigmaxz_dx;
       phi_sigmaxx_z[ip]=b_z_half[iz]*phi_sigmaxx_z[ip]+a_z_half[iz]*dsigmaxx_dz;
       phi_sigmazz_z[ip]=b_z_half[iz]*phi_sigmazz_z[ip]+a_z_half[iz]*dsigmazz_dz;

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));
       lambda_half_z=(lambda[ip]+lambda[ip+ntx])/2.0f;
       mu_half_z=(mu[ip]+mu[ip+ntx])/2.0f;
       lambda_plus_two_mu_half_z=(lambda_plus_two_mu[ip]+lambda_plus_two_mu[ip+ntx])/2.0f;

       vz[ip]=dt*one_over_rho_half_z*(mu_half_z*(dsigmaxz_dx+phi_sigmaxz_x[ip])
                                     +lambda_half_z*(dsigmaxx_dz+phi_sigmaxx_z[ip])
                                     +lambda_plus_two_mu_half_z*(dsigmazz_dz+phi_sigmazz_z[ip]))
                                     +vz[ip];
    }
    __syncthreads();

    if(ix>=pml&&ix<=ntx-pml-1&&iz==receiver_z)
    {
       vz[ip]=seismogram_vz_rms[it*(ntx-2*pml)+ix-pml];
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz_mine_backward(
    float *a_x, float *a_z,
    float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dvx_dx,dvz_dz;
    int ip;

    if(iz>=2&&iz<ntz-1&&ix>=2&&ix<ntx-1)
    {
       ip=iz*ntx+ix;
       dvx_dx=(c[0]*(vx[ip]-vx[ip-1])+
               c[1]*(vx[ip+1]-vx[ip-2]))*one_over_dx;
       dvz_dz=(c[0]*(vz[ip]-vz[ip-ntx])+
               c[1]*(vz[ip+ntx]-vz[ip-2*ntx]))*one_over_dz;

       phi_vx_x[ip]=b_x[ix]*phi_vx_x[ip]+a_x[ix]*dvx_dx;
       phi_vz_z[ip]=b_z[iz]*phi_vz_z[ip]+a_z[iz]*dvz_dz;

       sigmaxx[ip]=(dvx_dx+phi_vx_x[ip])*dt+sigmaxx[ip];

       sigmazz[ip]=(dvz_dz+phi_vz_z[ip])*dt+sigmazz[ip];
    }

    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz_mine_backward(
    float *a_x_half, float *a_z_half,
    float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz,
    float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;
    float dvx_dz,dvz_dx;

    int ip;

     if(iz>=1&&iz<ntz-2&&ix>=1&&ix<ntx-2)
     {
        ip=iz*ntx+ix;
        dvz_dx=(c[0]*(vz[ip+1]-vz[ip])+
                c[1]*(vz[ip+2]-vz[ip-1]))*one_over_dx;
        dvx_dz=(c[0]*(vx[ip+ntx]-vx[ip])+
                c[1]*(vx[ip+2*ntx]-vx[ip-ntx]))*one_over_dz;

        phi_vz_x[ip]=b_x_half[ix]*phi_vz_x[ip]+a_x_half[ix]*dvz_dx;
        phi_vx_z[ip]=b_z_half[iz]*phi_vx_z[ip]+a_z_half[iz]*dvx_dz;

        sigmaxz[ip]=(dvz_dx+phi_vz_x[ip]+
                     dvx_dz+phi_vx_z[ip])*dt+
                     sigmaxz[ip];
     }

     __syncthreads();
}
