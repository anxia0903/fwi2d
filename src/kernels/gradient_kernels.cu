/*
 * gradient_kernels.cu
 *
 * Cross-correlation gradient kernels for lambda and mu.
 * Extracted verbatim from original elastic_fdtd_2d_cpml_GPU_border_4rd_multiscale.cu.
 *
 * vx_inv / vz_inv  = adjoint wavefields (backward propagated residual)
 * vx / vz          = reconstructed forward wavefields
 * sigmaxx / sigmazz / sigmaxz = reconstructed forward stress fields
 */

#include <cuda_runtime.h>
#define BLOCK_SIZE 16

__global__ void sum_image_GPU_kernel_lambda
(
  float *vx_inv, float *vz_inv,
  float *vx, float *vz,
  float *sigmaxx, float *sigmazz,
  float *image_lambda, float *image_sources, float *image_receivers,
  int ntx, int ntz, int pml, float dx, float dz
)
{
  int bx=blockIdx.x;
  int by=blockIdx.y;

  int tx=threadIdx.x;
  int ty=threadIdx.y;

  int iz=by*BLOCK_SIZE+ty;
  int ix=bx*BLOCK_SIZE+tx;

  int ip=iz*ntx+ix;

  float dvx_dx,dvz_dz;

  if(iz>=pml+1&&iz<=ntz-pml-1&&ix>=pml+1&&ix<=ntx-pml-1)
  {
     dvx_dx=(vx_inv[ip]-vx_inv[ip-1])/dx;
     dvz_dz=(vz_inv[ip]-vz_inv[ip-ntx])/dz;
     image_lambda[ip]=image_lambda[ip]+
               (sigmaxx[ip]+sigmazz[ip])*(dvx_dx+dvz_dz);
     image_sources[ip]=image_sources[ip]+(dvx_dx+dvz_dz)*(dvx_dx+dvz_dz);
     image_receivers[ip]=image_receivers[ip]+
               (sigmaxx[ip]+sigmazz[ip])*(sigmaxx[ip]+sigmazz[ip]);
  }
  __syncthreads();
}


__global__ void sum_image_GPU_kernel_mu
(
  float *vx_inv, float *vz_inv,
  float *sigmaxx, float *sigmazz, float *sigmaxz,
  float *image,
  int ntx, int ntz, int pml, float dx, float dz
)
{
  int bx=blockIdx.x;
  int by=blockIdx.y;

  int tx=threadIdx.x;
  int ty=threadIdx.y;

  int iz=by*BLOCK_SIZE+ty;
  int ix=bx*BLOCK_SIZE+tx;

  int ip=iz*ntx+ix;

  float dvx_dx,dvz_dz;
  float dvz_dx,dvx_dz;

  if(iz>=pml+1&&iz<=ntz-pml-1&&ix>=pml+1&&ix<=ntx-pml-1)
  {
     dvx_dx=(vx_inv[ip]-vx_inv[ip-1])/dx;
     dvz_dz=(vz_inv[ip]-vz_inv[ip-ntx])/dz;
     dvx_dz=(vx_inv[ip+ntx]-vx_inv[ip])/dz;
     dvz_dx=(vz_inv[ip+1]-vz_inv[ip])/dx;
     image[ip]=image[ip]+(sigmaxz[ip]*(dvx_dz+dvz_dx))-
               2.0f*(sigmaxx[ip]*dvz_dz+sigmazz[ip]*dvx_dx);
  }
  __syncthreads();
}


__global__ void sum_image_GPU_kernel_sources
(
  float *vx_inv, float *vz_inv,
  float *image,
  int ntx, int ntz, int pml, float dx, float dz
)
{
  int bx=blockIdx.x;
  int by=blockIdx.y;

  int tx=threadIdx.x;
  int ty=threadIdx.y;

  int iz=by*BLOCK_SIZE+ty;
  int ix=bx*BLOCK_SIZE+tx;

  int ip=iz*ntx+ix;

  float dvx_dx,dvz_dz;

  if(iz>=pml+1&&iz<=ntz-pml-1&&ix>=pml+1&&ix<=ntx-pml-1)
  {
     dvx_dx=(vx_inv[ip]-vx_inv[ip-1])/dx;
     dvz_dz=(vz_inv[ip]-vz_inv[ip-ntx])/dz;
     image[ip]=image[ip]+(dvx_dx+dvz_dz)*(dvx_dx+dvz_dz);
  }
  __syncthreads();
}


__global__ void sum_image_GPU_kernel_receivers
(
  float *sigmaxx, float *sigmazz, float *image,
  int ntx, int ntz, int pml, float dx, float dz
)
{
  int bx=blockIdx.x;
  int by=blockIdx.y;

  int tx=threadIdx.x;
  int ty=threadIdx.y;

  int iz=by*BLOCK_SIZE+ty;
  int ix=bx*BLOCK_SIZE+tx;

  int ip=iz*ntx+ix;

  if(iz>=pml+1&&iz<=ntz-pml-1&&ix>=pml+1&&ix<=ntx-pml-1)
  {
     image[ip]=image[ip]+
               (sigmaxx[ip]+sigmazz[ip])*(sigmaxx[ip]+sigmazz[ip]);
  }
  __syncthreads();
}
