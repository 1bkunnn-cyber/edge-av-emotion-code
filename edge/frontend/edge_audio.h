#ifndef EDGE_AUDIO_H
#define EDGE_AUDIO_H
#include <stdint.h>
#include <stddef.h>
#define EDGE_PCM_SAMPLES 57600u
#define EDGE_MFCC_ELEMENTS 1600u
size_t edge_audio_workspace_size(void);
/* Exactly 3.6s mono PCM16 at16k. Optional raw is ten rows of156 MFCC floats. */
int edge_audio_compute(void *workspace, size_t bytes, const int16_t *pcm,
                       size_t samples, const float mean[10], const float std[10],
                       int8_t quantized[1600], float *raw);
int edge_audio_compute_cached(void *workspace, size_t bytes, const int16_t *pcm,
                       size_t samples, const float mean[10], const float std[10],
                       int8_t quantized[1600], float *raw, float *mel_cache, size_t elements);
#endif
