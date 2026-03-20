/*
 * border_kernels.cu
 *
 * Border injection kernel: restores reconstructed forward wavefield
 * boundary values from stored checkpoints during backward pass.
 * Extracted verbatim from original source.
 */

#include <cuda_runtime.h>

#define BLOCK_SIZE 16


__global__ void fdtd_2d_GPU_kernel_borders_backward
(
   float *vx,
   float *vx_borders_up, float *vx_borders_bottom,
   float *vx_borders_left, float *vx_borders_right,
   float *vz,
   float *vz_borders_up, float *vz_borders_bottom,
   float *vz_borders_left, float *vz_borders_right,
   int ntp, int ntx, int ntz, int pml, int it
)
{
    int bx=blockIdx.x;
    int by=blockIdx.y;

    int tx=threadIdx.x;
    int ty=threadIdx.y;

    int iz=by*BLOCK_SIZE+ty;
    int ix=bx*BLOCK_SIZE+tx;

    int ip=iz*ntx+ix;
    int nx=ntx-2*pml;
    int nz=ntz-2*pml;

      if(ix>=pml-1&&ix<=ntx-pml-1&&iz==pml)
       {
          vx[ip]=vx_borders_up[it*(nx+1)+ix-pml+1];
       }
       if(ix>=pml-1&&ix<=ntx-pml-1&&iz==ntz-pml-1)
       {
          vx[ip]=vx_borders_bottom[it*(nx+1)+ix-pml+1];
       }

       if(iz>=pml+1&&iz<=ntz-pml-2&&ix==pml-1)
       {
          vx[ip]=vx_borders_left[it*(nz-2)+iz-pml-1];
       }
       if(iz>=pml+1&&iz<=ntz-pml-2&&ix==ntx-pml-1)
       {
          vx[ip]=vx_borders_right[it*(nz-2)+iz-pml-1];
       }

    __syncthreads();

       if(ix>=pml&&ix<=ntx-pml-1&&iz==pml-1)
       {
          vz[ip]=vz_borders_up[it*(nx)+ix-pml];
       }
       if(ix>=pml&&ix<=ntx-pml-1&&iz==ntz-pml-1)
       {
          vz[ip]=vz_borders_bottom[it*(nx)+ix-pml];
       }

       if(iz>=pml&&iz<=ntz-pml-2&&ix==pml)
       {
          vz[ip]=vz_borders_left[it*(nz-1)+iz-pml];
       }
       if(iz>=pml&&iz<=ntz-pml-2&&ix==ntx-pml-1)
       {
          vz[ip]=vz_borders_right[it*(nz-1)+iz-pml];
       }
    __syncthreads();
}
