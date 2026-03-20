/*
 * forward_kernels.cu
 *
 * Forward FDTD kernels with CPML absorbing boundaries.
 * Extracted verbatim from original elastic_fdtd_2d_cpml_GPU_border_4rd_multiscale.cu.
 * Only change: local float c[2] declarations removed; __constant__ used instead.
 *
 * Phase 2 TODO: shared-memory kernels are missing seismogram recording and
 * border saving logic — they were incomplete in the original as well.
 */

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

// 4th-order finite-difference stencil coefficients (constant memory)
__constant__ float c[2] = {9.0f/8.0f, -1.0f/24.0f};

// ============================================================
// Standard (global memory) forward kernels
// ============================================================

__global__ void fdtd_cpml_2d_GPU_kernel_vx(
    float *rho,
    float *a_x_half, float *a_z,
    float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vx, int it, int pml,
    int receiver_z, int inv_flag,
    float *vx_borders_up, float *vx_borders_bottom,
    float *vx_borders_left, float *vx_borders_right
    )
{
    int nx=ntx-2*pml;
    int nz=ntz-2*pml;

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

    // Seismogram
    if(ix>=pml&&ix<=ntx-pml-1&&iz==receiver_z)
    {
       seismogram_vx[it*(ntx-2*pml)+ix-pml]=vx[ip];
    }
    __syncthreads();

    // Borders
    if(inv_flag==1)
    {
       if(ix>=pml-1&&ix<=ntx-pml-1&&iz==pml)
       {
          vx_borders_up[it*(nx+1)+ix-pml+1]=vx[ip];
       }
       if(ix>=pml-1&&ix<=ntx-pml-1&&iz==ntz-pml-1)
       {
          vx_borders_bottom[it*(nx+1)+ix-pml+1]=vx[ip];
       }

       if(iz>=pml+1&&iz<=ntz-pml-2&&ix==pml-1)
       {
          vx_borders_left[it*(nz-2)+iz-pml-1]=vx[ip];
       }
       if(iz>=pml+1&&iz<=ntz-pml-2&&ix==ntx-pml-1)
       {
          vx_borders_right[it*(nz-2)+iz-pml-1]=vx[ip];
       }
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_vz(
    float *rho,
    float *a_x, float *a_z_half,
    float *b_x, float *b_z_half,
    float *vz, float *sigmaxz, float *sigmazz,
    float *phi_sigmaxz_x, float *phi_sigmazz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *seismogram_vz, int it, int pml,
    int receiver_z, int inv_flag,
    float *vz_borders_up, float *vz_borders_bottom,
    float *vz_borders_left, float *vz_borders_right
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
    int nx=ntx-2*pml;
    int nz=ntz-2*pml;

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
       seismogram_vz[it*(ntx-2*pml)+ix-pml]=vz[ip];
    }
    __syncthreads();

    // Borders
    if(inv_flag==1)
    {
       if(ix>=pml&&ix<=ntx-pml-1&&iz==pml-1)
       {
          vz_borders_up[it*(nx)+ix-pml]=vz[ip];
       }
       if(ix>=pml&&ix<=ntx-pml-1&&iz==ntz-pml-1)
       {
          vz_borders_bottom[it*(nx)+ix-pml]=vz[ip];
       }

       if(iz>=pml&&iz<=ntz-pml-2&&ix==pml)
       {
          vz_borders_left[it*(nz-1)+iz-pml]=vz[ip];
       }
       if(iz>=pml&&iz<=ntz-pml-2&&ix==ntx-pml-1)
       {
          vz_borders_right[it*(nz-1)+iz-pml]=vz[ip];
       }
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz(
    float *rick,
    float *lambda, float *lambda_plus_two_mu,
    float *a_x, float *a_z,
    float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt, int s_ix, int s_iz, int it,
    int inv_flag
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

     if(iz==s_iz&&ix==s_ix)
     {
        sigmaxx[ip]=sigmaxx[ip]+rick[it];
        sigmazz[ip]=sigmazz[ip]+rick[it];
     }

    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz(
    float *mu,
    float *a_x_half, float *a_z_half,
    float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz,
    float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    int inv_flag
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
// Shared-memory forward kernels (Phase 2: seismogram/border
// recording not yet implemented — matching original status)
// ============================================================

__global__ void fdtd_cpml_2d_GPU_kernel_vx_shared(
    float *rho,
    float *a_x_half, float *a_z,
    float *b_x_half, float *b_z,
    float *vx, float *sigmaxx, float *sigmaxz,
    float *phi_sigmaxx_x, float *phi_sigmaxz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt,
    float *snap
    )
{
    int radius=2;
    __shared__ float s_sigmaxx[BLOCK_SIZE+4][BLOCK_SIZE+4];
    __shared__ float s_sigmaxz[BLOCK_SIZE+4][BLOCK_SIZE+4];

    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int s_tx=tx+radius;
    int s_ty=ty+radius;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    int ip;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxx_dx,dsigmaxz_dz;
    float one_over_rho_half_x;

    if(iz>=2&&iz<ntz-1&&ix>=1&&ix<ntx-2)
    {
    ip=ntx*iz+ix;
    if(tx<radius)
    {
       s_sigmaxx[s_ty][tx+BLOCK_SIZE+radius]=sigmaxx[ip+BLOCK_SIZE];
       s_sigmaxx[s_ty][tx]=sigmaxx[ip-radius];
    }

    s_sigmaxx[s_ty][s_tx]=sigmaxx[ip];

    if(ty<radius)
    {
       s_sigmaxz[ty+BLOCK_SIZE+radius][s_tx]=sigmaxz[ip+BLOCK_SIZE*ntx];
       s_sigmaxz[ty][s_tx]=sigmaxz[ip-radius*ntx];
    }

    s_sigmaxz[s_ty][s_tx]=sigmaxz[ip];

    __syncthreads();

       dsigmaxx_dx=(c[0]*(s_sigmaxx[s_ty][s_tx+1]-s_sigmaxx[s_ty][s_tx])+
                    c[1]*(s_sigmaxx[s_ty][s_tx+2]-s_sigmaxx[s_ty][s_tx-1]))*one_over_dx;

       dsigmaxz_dz=(c[0]*(s_sigmaxz[s_ty][s_tx]-s_sigmaxz[s_ty-1][s_tx])+
                    c[1]*(s_sigmaxz[s_ty+1][s_tx]-s_sigmaxz[s_ty-2][s_tx]))*one_over_dz;

       phi_sigmaxx_x[ip]=b_x_half[ix]*phi_sigmaxx_x[ip]+a_x_half[ix]*dsigmaxx_dx;
       phi_sigmaxz_z[ip]=b_z[iz]*phi_sigmaxz_z[ip]+a_z[iz]*dsigmaxz_dz;

       one_over_rho_half_x=1.0f/(0.5f*(rho[ip]+rho[ip+1]));

       vx[ip]=dt*one_over_rho_half_x*(dsigmaxx_dx+phi_sigmaxx_x[ip]
                                     +dsigmaxz_dz+phi_sigmaxz_z[ip])
                                     +vx[ip];
    }

    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_vz_shared(
    float *rho,
    float *a_x, float *a_z_half,
    float *b_x, float *b_z_half,
    float *vz, float *sigmaxz, float *sigmazz,
    float *phi_sigmaxz_x, float *phi_sigmazz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int radius=2;
    __shared__ float s_sigmaxz[BLOCK_SIZE+4][BLOCK_SIZE+4];
    __shared__ float s_sigmazz[BLOCK_SIZE+4][BLOCK_SIZE+4];

    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int s_tx=tx+radius;
    int s_ty=ty+radius;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dsigmaxz_dx,dsigmazz_dz;

    float one_over_rho_half_z;

    int ip;

    if(iz>=1&&iz<ntz-2&&ix>=2&&ix<ntx-1)
    {
    ip=ntx*iz+ix;
    if(tx<radius)
    {
       s_sigmaxz[s_ty][tx+BLOCK_SIZE+radius]=sigmaxz[ip+BLOCK_SIZE];
       s_sigmaxz[s_ty][tx]=sigmaxz[ip-radius];
    }

    s_sigmaxz[s_ty][s_tx]=sigmaxz[ip];

    if(ty<radius)
    {
       s_sigmazz[ty+BLOCK_SIZE+radius][s_tx]=sigmazz[ip+BLOCK_SIZE*ntx];
       s_sigmazz[ty][s_tx]=sigmazz[ip-radius*ntx];
    }

    s_sigmazz[s_ty][s_tx]=sigmazz[ip];

    __syncthreads();

       dsigmaxz_dx=(c[0]*(s_sigmaxz[s_ty][s_tx]-s_sigmaxz[s_ty][s_tx-1])+
                    c[1]*(s_sigmaxz[s_ty][s_tx+1]-s_sigmaxz[s_ty][s_tx-2]))*one_over_dx;
       dsigmazz_dz=(c[0]*(s_sigmazz[s_ty+1][s_tx]-s_sigmazz[s_ty][s_tx])+
                    c[1]*(s_sigmazz[s_ty+2][s_tx]-s_sigmazz[s_ty-1][s_tx]))*one_over_dz;

       phi_sigmaxz_x[ip]=b_x[ix]*phi_sigmaxz_x[ip]+a_x[ix]*dsigmaxz_dx;
       phi_sigmazz_z[ip]=b_z_half[iz]*phi_sigmazz_z[ip]+a_z_half[iz]*dsigmazz_dz;

       one_over_rho_half_z=1.0f/(0.5f*(rho[ip]+rho[ip+ntx]));

       vz[ip]=dt*one_over_rho_half_z*(dsigmaxz_dx+phi_sigmaxz_x[ip]
                                     +dsigmazz_dz+phi_sigmazz_z[ip])
                                     +vz[ip];
    }
    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxx_sigmazz_shared(
    float *rick,
    float *lambda, float *lambda_plus_two_mu,
    float *a_x, float *a_z,
    float *b_x, float *b_z,
    float *vx, float *vz, float *sigmaxx, float *sigmazz,
    float *phi_vx_x, float *phi_vz_z,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt, int s_ix, int s_iz, int it
    )
{
    int radius=2;
    __shared__ float s_vx[BLOCK_SIZE+4][BLOCK_SIZE+4];
    __shared__ float s_vz[BLOCK_SIZE+4][BLOCK_SIZE+4];

    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int s_tx=tx+radius;
    int s_ty=ty+radius;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    float one_over_dx=1.0f/dx;
    float one_over_dz=1.0f/dx;

    float dvx_dx,dvz_dz;
    int ip;

    if(iz>=2&&iz<ntz-1&&ix>=2&&ix<ntx-1)
    {
    ip=ntx*iz+ix;
    if(tx<radius)
    {
       s_vx[s_ty][tx+BLOCK_SIZE+radius]=vx[ip+BLOCK_SIZE];
       s_vx[s_ty][tx]=vx[ip-radius];
    }

    s_vx[s_ty][s_tx]=vx[ip];

    if(ty<radius)
    {
       s_vz[ty+BLOCK_SIZE+radius][s_tx]=vz[ip+BLOCK_SIZE*ntx];
       s_vz[ty][s_tx]=vz[ip-radius*ntx];
    }

    s_vz[s_ty][s_tx]=vz[ip];

    __syncthreads();

       dvx_dx=(c[0]*(s_vx[s_ty][s_tx]-s_vx[s_ty][s_tx-1])+
               c[1]*(s_vx[s_ty][s_tx+1]-s_vx[s_ty][s_tx-2]))*one_over_dx;
       dvz_dz=(c[0]*(s_vz[s_ty][s_tx]-s_vz[s_ty-1][s_tx])+
               c[1]*(s_vz[s_ty+1][s_tx]-s_vz[s_ty-2][s_tx]))*one_over_dz;

       phi_vx_x[ip]=b_x[ix]*phi_vx_x[ip]+a_x[ix]*dvx_dx;
       phi_vz_z[ip]=b_z[iz]*phi_vz_z[ip]+a_z[iz]*dvz_dz;


       sigmaxx[ip]=(lambda_plus_two_mu[ip]*(dvx_dx+phi_vx_x[ip])+
                    lambda[ip]*(dvz_dz+phi_vz_z[ip]))*dt+
                    sigmaxx[ip];

       sigmazz[ip]=(lambda_plus_two_mu[ip]*(dvz_dz+phi_vz_z[ip])+
                    lambda[ip]*(dvx_dx+phi_vx_x[ip]))*dt+
                    sigmazz[ip];
    }

     if(iz==s_iz&&ix==s_ix)
     {
        sigmaxx[ip]=sigmaxx[ip]+rick[it];
        sigmazz[ip]=sigmazz[ip]+rick[it];
     }

    __syncthreads();
}


__global__ void fdtd_cpml_2d_GPU_kernel_sigmaxz_shared(
    float *mu,
    float *a_x_half, float *a_z_half,
    float *b_x_half, float *b_z_half,
    float *vx, float *vz, float *sigmaxz,
    float *phi_vx_z, float *phi_vz_x,
    int ntp, int ntx, int ntz,
    float dx, float dz, float dt
    )
{
    int radius=2;
    __shared__ float s_vx[BLOCK_SIZE+4][BLOCK_SIZE+4];
    __shared__ float s_vz[BLOCK_SIZE+4][BLOCK_SIZE+4];

    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int s_tx=tx+radius;
    int s_ty=ty+radius;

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
    if(tx<radius)
    {
       s_vz[s_ty][tx+BLOCK_SIZE+radius]=vz[ip+BLOCK_SIZE];
       s_vz[s_ty][tx]=vz[ip-radius];
    }

    s_vz[s_ty][s_tx]=vz[ip];

    if(ty<radius)
    {
       s_vx[ty+BLOCK_SIZE+radius][s_tx]=vx[ip+BLOCK_SIZE*ntx];
       s_vx[ty][s_tx]=vx[ip-radius*ntx];
    }

    s_vx[s_ty][s_tx]=vx[ip];

    __syncthreads();

        dvz_dx=(c[0]*(s_vz[s_ty][s_tx+1]-s_vz[s_ty][s_tx])+
                c[1]*(s_vz[s_ty][s_tx+2]-s_vz[s_ty][s_tx-1]))*one_over_dx;
        dvx_dz=(c[0]*(s_vx[s_ty+1][s_tx]-s_vx[s_ty][s_tx])+
                c[1]*(s_vx[s_ty+2][s_tx]-s_vx[s_ty-1][s_tx]))*one_over_dz;

        phi_vz_x[ip]=b_x_half[ix]*phi_vz_x[ip]+a_x_half[ix]*dvz_dx;
        phi_vx_z[ip]=b_z_half[iz]*phi_vx_z[ip]+a_z_half[iz]*dvx_dz;

        mu_half_x_half_z=0.25f*(mu[ip]+mu[ip+ntx]+mu[ip+1]+mu[ip+ntx+1]);

        sigmaxz[ip]=mu_half_x_half_z*(dvz_dx+phi_vz_x[ip]+
                                      dvx_dz+phi_vx_z[ip])*dt+
                                      sigmaxz[ip];
     }

     __syncthreads();
}
