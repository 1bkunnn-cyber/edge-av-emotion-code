/* Portable AP inference counterpart of edge.model.CrossAttention. */
#include <math.h>
#include <stddef.h>
#include <string.h>
#include "edge_fusion.h"
#include "edge_weights.h"

static void dense(const float *x, int ni, const float *w, const float *b,
                  int no, float *out)
{
    for (int o = 0; o < no; ++o) {
        float value = b[o];
        for (int i = 0; i < ni; ++i) value += x[i] * w[o * ni + i];
        out[o] = value;
    }
}

static void context(const float *x, int nx, const float *y, int ny,
                    const float *qw, const float *qb,
                    const float *kw, const float *kb,
                    const float *vw, const float *vb, float out[32])
{
    static float keys[10][32], values[10][32], query[32], scores[10];
    for (int j = 0; j < ny; ++j) {
        dense(y + j * 64, 64, kw, kb, 32, keys[j]);
        dense(y + j * 64, 64, vw, vb, 32, values[j]);
    }
    for (int k = 0; k < 32; ++k) out[k] = 0;
    for (int i = 0; i < nx; ++i) {
        dense(x + i * 64, 64, qw, qb, 32, query);
        float maximum = -INFINITY, total = 0;
        for (int j = 0; j < ny; ++j) {
            float s = 0;
            for (int k = 0; k < 32; ++k) s += query[k] * keys[j][k];
            scores[j] = s * 0.1767766952966369f;
            if (scores[j] > maximum) maximum = scores[j];
        }
        for (int j = 0; j < ny; ++j) {
            scores[j] = expf(scores[j] - maximum);
            total += scores[j];
        }
        for (int k = 0; k < 32; ++k)
            for (int j = 0; j < ny; ++j)
                out[k] += (scores[j] / total) * values[j][k] / (float)nx;
    }
}

int edge_fusion(const float *audio, const float *video,
                int audio_valid, int video_valid, float logits[8])
{
    if (!audio || !video || !logits || (audio_valid != 0 && audio_valid != 1) ||
        (video_valid != 0 && video_valid != 1)) return -1;
    if (!audio_valid && !video_valid) return -2;
    static float a[10 * 64], v[3 * 64], x[192], hidden[64];
    memset(x, 0, sizeof(x));
    for (int i = 0; i < 10 * 64; ++i) {
        if (audio_valid && !isfinite(audio[i])) return -3;
        a[i] = audio_valid ? audio[i] + ea_audio_position[i] : 0;
        x[i % 64] += a[i] / 10.0f;
    }
    for (int i = 0; i < 3 * 64; ++i) {
        if (video_valid && !isfinite(video[i])) return -3;
        v[i] = video_valid ? video[i] + ea_video_position[i] : 0;
        x[64 + i % 64] += v[i] / 3.0f;
    }
    if (audio_valid && video_valid) {
        context(a, 10, v, 3, ea_aq_weight, ea_aq_bias, ea_vk_weight,
                ea_vk_bias, ea_vv_weight, ea_vv_bias, x + 128);
        context(v, 3, a, 10, ea_vq_weight, ea_vq_bias, ea_ak_weight,
                ea_ak_bias, ea_av_weight, ea_av_bias, x + 160);
    }
    dense(x, 192, ea_classifier_0_weight, ea_classifier_0_bias, 64, hidden);
    for (int k = 0; k < 64; ++k) if (hidden[k] < 0) hidden[k] = 0;
    dense(hidden, 64, ea_classifier_2_weight, ea_classifier_2_bias, 8, logits);
    for (int k = 0; k < 8; ++k) if (!isfinite(logits[k])) return -3;
    return 0;
}
