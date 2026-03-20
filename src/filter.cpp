/*
 * filter.cpp
 *
 * CPU filter routines extracted verbatim from:
 *   elastic_fdtd_2d_cpml_GPU_border_4rd_multiscale.cu (lines ~5359-6216)
 *
 * Functions: Hamming, Blackman_harris, hdn, hh, con,
 *            filter_of_ricker, filter_of_seismogram,
 *            fre_filter, fre_filter_P, fft,
 *            filter_of_ricker_frequency, filter_of_seismogram_frequency,
 *            get_wiener_filter, filter_of_ricker_wiener,
 *            filter_of_seismogram_wiener, ricker_wave
 */

#include "fwi2d/filter.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define PI 3.1415927f
#define EPS 0.0001f

void ricker_wave(float *rick, int itmax, float f0, float t0, float dt)
{
    int it;
    float temp;
    for(it=0;it<itmax;it++)
    {
        temp=(float)(it)*dt-t0;
        rick[it]=(1.0f-2.0f*(float)PI*(float)PI*f0*f0*temp*temp)*
                 (float)exp(-(float)PI*(float)PI*f0*f0*temp*temp);
    }
}

void filter_of_ricker(
     float fpp, float fs, float *rick,
     int itmax, float *rick_filted, float dt)
{
    int  it;
    int   K,N,NFFT;
    int   window_flag;
    float df,fc,f_total,wp,ws,wc,d_w;
    float *win;
    float *hd;
    float *hhh;
    float *rick_fft_real;
    float *rick_fft_imag;
    float *rick_new;
    float *data_out;

    window_flag=1;
    K=(int)ceil(log(1.0*itmax)/log(2.0));
    NFFT=(int)(pow(2.0,K));

    df=1.0f/(NFFT*dt);
    fc=(fpp+fs)/3.0f;

    f_total=(NFFT-1)*df;
    wp=(2*PI*fpp)/f_total;
    ws=(2*PI*fs)/f_total;
    wc=(2*PI*fc)/f_total;

    d_w=ws-wp;
    N=(int)ceil(12.0*PI/d_w)+1;

    win=(float*)malloc(sizeof(float)*N);
    hd =(float*)malloc(sizeof(float)*N);
    hhh=(float*)malloc(sizeof(float)*N);
    rick_fft_real=(float*)malloc(sizeof(float)*NFFT);
    rick_fft_imag=(float*)malloc(sizeof(float)*NFFT);
    rick_new=(float*)malloc(sizeof(float)*NFFT);
    data_out=(float*)malloc(sizeof(float)*NFFT);

    if(window_flag==1) Hamming(N,win);
    if(window_flag==2) Blackman_harris(N,win);

    hdn(hd,N,wc);
    hh(win,hd,hhh,N);

    if(itmax<NFFT)
    {
       for(it=0;it<itmax;it++) rick_new[it]=rick[it];
    }

    con(rick_new,NFFT,hhh,N,data_out);

    if(itmax<NFFT)
    {
       for(it=0;it<itmax;it++) rick_filted[it]=data_out[it];
    }

    free(win); free(hd); free(hhh);
    free(rick_fft_real); free(rick_fft_imag);
    free(rick_new); free(data_out);
}


void filter_of_ricker_frequency(
     float fpp, float fs, float *rick,
     int itmax, float *rick_filted, float dt)
{
    int  it;
    int   K,NFFT;
    float df;
    float *rick_fft_real;
    float *rick_fft_imag;
    float *H,*P;

    K=(int)ceil(log(1.0*itmax)/log(2.0));
    NFFT=(int)(pow(2.0,K));

    df=1.0f/(NFFT*dt);

    rick_fft_real=(float*)malloc(sizeof(float)*NFFT);
    rick_fft_imag=(float*)malloc(sizeof(float)*NFFT);
    H=(float*)malloc(sizeof(float)*NFFT);
    P=(float*)malloc(sizeof(float)*NFFT);

    for(it=0;it<NFFT;it++) { rick_fft_real[it]=0.0f; rick_fft_imag[it]=0.0f; }
    for(it=0;it<itmax;it++) rick_fft_real[it]=rick[it];

    fft(rick_fft_real, rick_fft_imag, NFFT, 1);

    fre_filter(H,NFFT,fpp,fs,df);
    fre_filter_P(P,NFFT,fpp,fs,df);

    for(it=0;it<NFFT;it++) H[it]=H[it]*P[it];
    for(it=0;it<NFFT;it++) {
        rick_fft_real[it]=rick_fft_real[it]*H[it];
        rick_fft_imag[it]=rick_fft_imag[it]*H[it];
    }

    fft(rick_fft_real, rick_fft_imag, NFFT, -1);
    for(it=0;it<itmax;it++) rick_filted[it]=rick_fft_real[it];

    free(rick_fft_real); free(rick_fft_imag);
    free(P); free(H);
}


void filter_of_seismogram(
     float fpp, float fs, float **seismogram,
     int itmax, int ntr, float **seismogram_filted, float dt)
{
    int  it,itr;
    int   K,N,NFFT;
    int   window_flag;
    float df,fc,f_total,wp,ws,wc,d_w;
    float *win, *hd, *hhh;
    float *rick_fft_real, *rick_fft_imag;
    float *rick_new, *data_out;

    window_flag=1;
    K=(int)ceil(log(1.0*itmax)/log(2.0));
    NFFT=(int)(pow(2.0,K));

    printf("NFFT=%d\n",NFFT);

    df=1.0f/(NFFT*dt);
    fc=(fpp+fs)/3.0f;
    f_total=(NFFT-1)*df;
    wp=(2*PI*fpp)/f_total;
    ws=(2*PI*fs)/f_total;
    wc=(2*PI*fc)/f_total;
    d_w=ws-wp;
    N=(int)ceil(12.0*PI/d_w)+1;

    win=(float*)malloc(sizeof(float)*N);
    hd =(float*)malloc(sizeof(float)*N);
    hhh=(float*)malloc(sizeof(float)*N);
    rick_fft_real=(float*)malloc(sizeof(float)*NFFT);
    rick_fft_imag=(float*)malloc(sizeof(float)*NFFT);
    rick_new=(float*)malloc(sizeof(float)*NFFT);
    data_out=(float*)malloc(sizeof(float)*NFFT);

    if(window_flag==1) Hamming(N,win);
    if(window_flag==2) Blackman_harris(N,win);

    hdn(hd,N,wc);
    hh(win,hd,hhh,N);

    for(itr=0;itr<ntr;itr++)
    {
        if(itmax<NFFT)
        {
           for(it=0;it<itmax;it++) rick_new[it]=seismogram[it][itr];
        }
        con(rick_new,NFFT,hhh,N,data_out);
        for(it=0;it<itmax;it++) seismogram_filted[it][itr]=data_out[it];
    }

    free(win); free(hd); free(hhh);
    free(rick_fft_real); free(rick_fft_imag);
    free(rick_new); free(data_out);
}


void filter_of_seismogram_frequency(
     float fpp, float fs, float **seismogram,
     int itmax, int ntr, float **seismogram_filted, float dt)
{
    int  it;
    int   K,NFFT;
    float df;
    float *rick_fft_real, *rick_fft_imag;
    float *P,*H;
    int itr;

    K=(int)ceil(log(1.0*itmax)/log(2.0));
    NFFT=(int)(pow(2.0,K));
    df=1.0f/(NFFT*dt);

    rick_fft_real=(float*)malloc(sizeof(float)*NFFT);
    rick_fft_imag=(float*)malloc(sizeof(float)*NFFT);
    H=(float*)malloc(sizeof(float)*NFFT);
    P=(float*)malloc(sizeof(float)*NFFT);

    for(itr=0;itr<ntr;itr++)
    {
        for(it=0;it<NFFT;it++) { rick_fft_real[it]=0.0f; rick_fft_imag[it]=0.0f; }
        for(it=0;it<itmax;it++) rick_fft_real[it]=seismogram[it][itr];

        fft(rick_fft_real, rick_fft_imag, NFFT, 1);

        fre_filter(H,NFFT,fpp,fs,df);
        fre_filter_P(P,NFFT,fpp,fs,df);
        for(it=0;it<NFFT;it++) H[it]=H[it]*P[it];
        for(it=0;it<NFFT;it++) {
            rick_fft_real[it]=rick_fft_real[it]*H[it];
            rick_fft_imag[it]=rick_fft_imag[it]*H[it];
        }
        fft(rick_fft_real, rick_fft_imag, NFFT, -1);
        for(it=0;it<itmax;it++) seismogram_filted[it][itr]=rick_fft_real[it];
    }

    free(rick_fft_real); free(rick_fft_imag);
    free(P); free(H);
}


void Hamming(int N, float *win)
{
    int   NN,i;
    float a1,a2;
    a1=0.54f;
    a2=0.46f;
    NN=N-1;
    for(i=0;i<N;i++)
        win[i]=a1-a2*(float)cos(2.0*PI*i/NN);
}


void Blackman_harris(int N, float *win)
{
    int NN,i;
    float a1,a2,a3,a4;
    a1=0.35875f; a2=0.48829f; a3=0.14128f; a4=0.01168f;
    NN=N-1;
    for(i=0;i<N;i++)
        win[i]=a1-a2*(float)cos(2.0*PI*i/NN)
                  +a3*(float)cos(4.0*PI*i/NN)
                  -a4*(float)cos(6.0*PI*i/NN);
}


void hdn(float *hd, int N, float wc)
{
    int alpha,i;
    float m;
    alpha=(N-1)/2;
    for(i=0;i<N;i++)
    {
        m=(float)(i-alpha+1.0e-10);
        hd[i]=(float)(sin(wc*m)/(PI*m));
    }
}


void hh(float *win, float *hd, float *h, int N)
{
    int i;
    for(i=0;i<N;i++) h[i]=hd[i]*win[i];
}


void con(float *x, int m, float *h, int n, float *out)
{
    float *y;
    int l,n_half;
    int i,k;
    l=m+n-1;
    n_half=n/2;
    y=(float*)malloc(l*sizeof(float));
    for(k=0;k<l;k++)
    {
        y[k]=0.0f;
        for(i=0;i<m;i++)
        {
            if((k-i)>=0&&(k-i)<=(n-1))
            {
                y[k]=y[k]+x[i]*h[k-i];
            }
        }
    }
    for(i=0;i<m;i++) out[i]=y[i+n_half];
    free(y);
}


void fre_filter(float *H, int NFFT, float w1, float w2, float df)
{
    int i;
    float f;
    for(i=0;i<NFFT/2+1;i++)
    {
        f=(float)i*df;
        if(f<=w2&&f>=w1) H[i]=1.0f;
        else              H[i]=0.0f;
    }
    for(i=NFFT/2+1;i<NFFT;i++)
    {
        f=(float)i*df;
        H[i]=H[NFFT+1-i];
    }
}


void fre_filter_P(float *P, int NFFT, float f1, float f2, float df)
{
    float f;
    float delta_f,a,temp1,temp2,temp3;
    int it;
    delta_f=f2-f1;
    a=1.6f;
    for(it=0;it<NFFT;it++)
    {
        f=(float)it*df;
        if(f<=f1) { P[it]=1.0f; }
        if(f>f1&&f<=f2)
        {
            temp1=f-f1;
            temp2=delta_f/2.0f;
            temp3=a*temp1/temp2;
            P[it]=(float)exp(-0.5*temp3*temp3);
        }
        if(f>f2) { P[it]=0.0f; }
    }
}


void fft(float *xreal, float *ximag, int n, int sign)
{
    int i,j,k,m,temp;
    int h,q,p;
    float t;
    float *a,*b;
    float *at,*bt;
    int *r;

    a =(float*)malloc(n*sizeof(float));
    b =(float*)malloc(n*sizeof(float));
    r =(int*)  malloc(n*sizeof(int));
    at=(float*)malloc(n*sizeof(float));
    bt=(float*)malloc(n*sizeof(float));

    m=(int)(log((double)(n-0.5))/log(2.0))+1;
    for(i=0;i<n;i++) { a[i]=xreal[i]; b[i]=ximag[i]; r[i]=i; }

    for(i=0,j=0;i<n-1;i++)
    {
        if(i<j) { temp=r[i]; r[i]=j; r[j]=temp; }
        k=n/2;
        while(k<(j+1)) { j=j-k; k=k/2; }
        j=j+k;
    }

    t=(float)(2*PI/n);
    for(h=m-1;h>=0;h--)
    {
        p=(int)pow(2.0,h);
        q=n/p;
        for(k=0;k<n;k++) { at[k]=a[k]; bt[k]=b[k]; }
        for(k=0;k<n;k++)
        {
            if(k%p==k%(2*p))
            {
                a[k]=at[k]+at[k+p];
                b[k]=bt[k]+bt[k+p];
                a[k+p]=(at[k]-at[k+p])*(float)cos(t*(q/2)*(k%p))
                       -(bt[k]-bt[k+p])*sign*(float)sin(t*(q/2)*(k%p));
                b[k+p]=(bt[k]-bt[k+p])*(float)cos(t*(q/2)*(k%p))
                       +(at[k]-at[k+p])*sign*(float)sin(t*(q/2)*(k%p));
            }
        }
    }

    for(i=0;i<n;i++)
    {
        if(sign==1)  { xreal[r[i]]=a[i]; ximag[r[i]]=b[i]; }
        else if(sign==-1) { xreal[r[i]]=a[i]/(float)n; ximag[r[i]]=b[i]/(float)n; }
    }

    free(a); free(b); free(r); free(at); free(bt);
}


void get_wiener_filter(float *rick_fft_real, float *rick_fft_imag,
                       float *rick_target_fft_real, float *rick_target_fft_imag,
                       float *filter_wiener_fft_real,
                       float *filter_wiener_fft_imag, int NFFT)
{
    float rick_amp;
    int it;
    for(it=0;it<NFFT;it++)
    {
        rick_amp=(float)(pow(rick_fft_real[it],2)+pow(rick_fft_imag[it],2))+EPS;
        filter_wiener_fft_real[it]=(rick_fft_real[it]*rick_target_fft_real[it]+
                                    rick_fft_imag[it]*rick_target_fft_imag[it])/rick_amp;
        filter_wiener_fft_imag[it]=(rick_fft_real[it]*rick_target_fft_imag[it]-
                                    rick_fft_imag[it]*rick_target_fft_real[it])/rick_amp;
    }
}


void filter_of_ricker_wiener(float *rick_fft_real, float *rick_fft_imag,
                             float *filter_wiener_fft_real,
                             float *filter_wiener_fft_imag,
                             int NFFT, float *rick, int itmax)
{
    int it;
    float *rick_filted_fft_real,*rick_filted_fft_imag;

    rick_filted_fft_real=(float*)malloc(sizeof(float)*NFFT);
    rick_filted_fft_imag=(float*)malloc(sizeof(float)*NFFT);

    for(it=0;it<NFFT;it++)
    {
        rick_filted_fft_real[it]=rick_fft_real[it]*filter_wiener_fft_real[it]+
                                 rick_fft_imag[it]*filter_wiener_fft_imag[it];
        rick_filted_fft_imag[it]=rick_fft_real[it]*filter_wiener_fft_imag[it]+
                                 rick_fft_imag[it]*filter_wiener_fft_real[it];
    }

    for(it=0;it<itmax;it++) rick[it]=0.0f;

    fft(rick_filted_fft_real, rick_filted_fft_imag, NFFT, -1);

    for(it=0;it<itmax;it++) rick[it]=rick_filted_fft_real[it];

    free(rick_filted_fft_real);
    free(rick_filted_fft_imag);
}


void filter_of_seismogram_wiener(
     float **seismogram, int itmax, int ntr, float **seismogram_filted,
     float *filter_wiener_fft_real, float *filter_wiener_fft_imag, int NFFT)
{
    int it,itr;
    float *seismogram_fft_real, *seismogram_fft_imag;
    float *seismogram_filted_fft_real, *seismogram_filted_fft_imag;

    seismogram_fft_real=(float*)malloc(sizeof(float)*NFFT);
    seismogram_fft_imag=(float*)malloc(sizeof(float)*NFFT);
    seismogram_filted_fft_real=(float*)malloc(sizeof(float)*NFFT);
    seismogram_filted_fft_imag=(float*)malloc(sizeof(float)*NFFT);

    for(itr=0;itr<ntr;itr++)
    {
        for(it=0;it<NFFT;it++) {
            seismogram_fft_real[it]=0.0f;
            seismogram_fft_imag[it]=0.0f;
        }
        for(it=0;it<itmax;it++) seismogram_fft_real[it]=seismogram[it][itr];

        fft(seismogram_fft_real, seismogram_fft_imag, NFFT, 1);

        for(it=0;it<NFFT;it++)
        {
            seismogram_filted_fft_real[it]=seismogram_fft_real[it]*filter_wiener_fft_real[it]+
                                           seismogram_fft_imag[it]*filter_wiener_fft_imag[it];
            seismogram_filted_fft_imag[it]=seismogram_fft_real[it]*filter_wiener_fft_imag[it]+
                                           seismogram_fft_imag[it]*filter_wiener_fft_real[it];
        }

        fft(seismogram_filted_fft_real, seismogram_filted_fft_imag, NFFT, -1);

        for(it=0;it<itmax;it++)
            seismogram_filted[it][itr]=seismogram_filted_fft_real[it];
    }

    free(seismogram_fft_real); free(seismogram_fft_imag);
    free(seismogram_filted_fft_real); free(seismogram_filted_fft_imag);
}
