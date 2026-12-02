#include "edge_audio.h"
#include <errno.h>
#include <math.h>
#include <string.h>
#include "edge_audio_tables.inc"
#define FFT 2048
#define FRAMES 156
#define MELS 128
typedef struct { float real[FFT], imag[FFT], power[FFT/2+1], mel[MELS]; } audio_work_t;
size_t edge_audio_workspace_size(void) { return sizeof(audio_work_t); }

static void fft(audio_work_t *w)
{
    for (unsigned i=1,j=0; i<FFT; ++i) {
        unsigned bit=FFT>>1;
        for (;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if (i<j) { float t=w->real[i];w->real[i]=w->real[j];w->real[j]=t; }
    }
    memset(w->imag,0,sizeof(w->imag));
    for (unsigned len=2;len<=FFT;len<<=1) {
        unsigned half=len/2,step=FFT/len;
        for (unsigned start=0;start<FFT;start+=len)
            for (unsigned j=0;j<half;++j) {
                unsigned a=start+j,b=a+half,t=j*step;
                float re=w->real[b]*edge_fft_cos[t]+w->imag[b]*edge_fft_sin[t];
                float im=w->imag[b]*edge_fft_cos[t]-w->real[b]*edge_fft_sin[t];
                w->real[b]=w->real[a]-re; w->imag[b]=w->imag[a]-im;
                w->real[a]+=re; w->imag[a]+=im;
            }
    }
}

static void frame(audio_work_t *w, const int16_t *pcm, unsigned f)
{
    for (int j=0;j<FFT;++j) {
        int k=(int)f*512-FFT/2+j;
        float x=0;
        if (k>=0 && k<79380) {
            unsigned p=(unsigned)k*320u,i=p/441u;
            float r=(float)(p%441u)/441.0f;
            unsigned next=i+1<EDGE_PCM_SAMPLES?i+1:i;
            x=((float)pcm[i]*(1-r)+(float)pcm[next]*r)/32768.0f;
        }
        w->real[j]=x*edge_hann[j];
    }
    fft(w);
    for (int j=0;j<=FFT/2;++j)
        w->power[j]=w->real[j]*w->real[j]+w->imag[j]*w->imag[j];
    for (int m=0;m<MELS;++m) {
        float sum=0;
        for (unsigned j=0;j<edge_mel_count[m];++j)
            sum+=w->power[edge_mel_start[m]+j]*edge_mel_weights[edge_mel_offset[m]+j];
        w->mel[m]=10.0f*log10f(fmaxf(sum,1e-10f));
    }
}

static int compute(void *workspace, size_t bytes, const int16_t *pcm,
                       size_t samples, const float mean[10], const float std[10],
                       int8_t quantized[1600], float *raw, float *mel_cache)
{
    if (!workspace || bytes<sizeof(audio_work_t) || !pcm || samples!=EDGE_PCM_SAMPLES ||
        !mean || !std || !quantized) return -EINVAL;
    for (int c=0;c<10;++c)
        if (!isfinite(mean[c]) || !isfinite(std[c]) || std[c]<=0) return -EINVAL;
    audio_work_t *w=workspace;
    float maximum=-INFINITY;
    for (unsigned f=0;f<FRAMES;++f) {
        frame(w,pcm,f);
        if (mel_cache) memcpy(mel_cache+f*MELS,w->mel,sizeof(w->mel));
        for (int m=0;m<MELS;++m) maximum=fmaxf(maximum,w->mel[m]);
    }
    /* Two FFT passes avoid an80KiB mel-spectrogram allocation. */
    for (unsigned f=0;f<FRAMES;++f) {
        if (mel_cache) memcpy(w->mel,mel_cache+f*MELS,sizeof(w->mel));
        else frame(w,pcm,f);
        for (int c=0;c<10;++c) {
            float value=0;
            for (int m=0;m<MELS;++m)
                value+=fmaxf(w->mel[m],maximum-80.0f)*edge_dct[c*MELS+m];
            if (raw) raw[c*FRAMES+f]=value;
            float normalized=(value-mean[c])/(4.0f*std[c]);
            normalized=fmaxf(-1.0f,fminf(1.0f,normalized));
            int q=(int)floorf(normalized*128.0f+.5f);
            quantized[c*160+f]=(int8_t)(q>127?127:(q < -128?-128:q));
        }
    }
    for (int c=0;c<10;++c) memset(quantized+c*160+FRAMES,0,4);
    return 0;
}

int edge_audio_compute(void *workspace, size_t bytes, const int16_t *pcm,
                       size_t samples, const float mean[10], const float std[10],
                       int8_t quantized[1600], float *raw)
{
    return compute(workspace,bytes,pcm,samples,mean,std,quantized,raw,NULL);
}
int edge_audio_compute_cached(void *workspace, size_t bytes, const int16_t *pcm,
                       size_t samples, const float mean[10], const float std[10],
                       int8_t quantized[1600], float *raw, float *mel_cache, size_t elements)
{
    if (!mel_cache || elements<FRAMES*MELS) return -EINVAL;
    return compute(workspace,bytes,pcm,samples,mean,std,quantized,raw,mel_cache);
}
