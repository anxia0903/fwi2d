#pragma once

void Hamming(int N, float *win);
void Blackman_harris(int N, float *win);
void hdn(float *hd, int N, float wc);
void hh(float *win, float *hd, float *h, int N);
void con(float *x, int m, float *h, int n, float *out);
void filter_of_ricker(float fpp, float fs, float *rick, int itmax,
                      float *rick_filted, float dt);
void filter_of_seismogram(float fpp, float fs, float **seismogram,
                           int itmax, int ntr, float **seismogram_filted, float dt);
void fre_filter(float *H, int NFFT, float w1, float w2, float df);
void fre_filter_P(float *P, int NFFT, float f1, float f2, float df);
void fft(float *xreal, float *ximag, int n, int sign);
void filter_of_ricker_frequency(float fpp, float fs, float *rick,
                                 int itmax, float *rick_filted, float dt);
void filter_of_seismogram_frequency(float fpp, float fs, float **seismogram,
                                     int itmax, int ntr,
                                     float **seismogram_filted, float dt);
void get_wiener_filter(float *rick_fft_real, float *rick_fft_imag,
                       float *rick_target_fft_real, float *rick_target_fft_imag,
                       float *filter_wiener_fft_real, float *filter_wiener_fft_imag,
                       int NFFT);
void filter_of_ricker_wiener(float *rick_fft_real, float *rick_fft_imag,
                              float *filter_wiener_fft_real,
                              float *filter_wiener_fft_imag,
                              int NFFT, float *rick, int itmax);
void filter_of_seismogram_wiener(float **seismogram, int itmax, int ntr,
                                  float **seismogram_filted,
                                  float *filter_wiener_fft_real,
                                  float *filter_wiener_fft_imag, int NFFT);
