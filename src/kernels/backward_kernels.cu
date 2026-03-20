/*
 * backward_kernels.cu
 *
 * Free-space (no CPML) FDTD kernels used to reconstruct the forward
 * wavefield from stored border checkpoints during the backward pass.
 * Extracted verbatim from original source.
 */

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

// Stencil coefficients defined in forward_kernels.cu via __constant__
// but each .cu translation unit needs its own declaration when compiling
// as separate files. Redeclare here for independent compilation.
__constant__ float c[2] = {9.0f/8.0f, -1.0f/24.0f};


__global__ void fdtd_2d_GPU_kernel_vx(
    float *rho,
    float *a_x_half, float *a_z,
    float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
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

    int ip;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dx,dsigmaxz_dz;
    float one_over_rho_half_x;

    if(iz>=2&&iz<ntz-1&&ix>=1&&ix<ntx-2)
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

    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_vz(
    float *rho,
    float *vz, float *sigmaxz, float *sigmazz,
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

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));

       vz[ip]=dt*one_over_rho_half_z*(dsigmaxz_dx
                                     +dsigmazz_dz)
                                     +vz[ip];
    }
    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_sigmaxx_sigmazz(
    float *rick,
    float *lambda, float *lambda_plus_two_mu,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    int ntp, int ntx, int ntz,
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

    if(iz>=2&&iz<ntz-1&&ix>=2&&ix<ntx-1)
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
          sigmaxx[ip]=sigmaxx[ip]+rick[it];
          sigmazz[ip]=sigmazz[ip]+rick[it];
       }
    }
    __syncthreads();
}


__global__ void fdtd_2d_GPU_kernel_sigmaxz(
    float *mu,
    float *vx, float *vz, float *sigmaxz,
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

    __syncthreads();
}
