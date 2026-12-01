/* Serialized AP inference: v38 attention plus fixed statistics-linear mixture. */
#include <float.h>
#define edge_fusion edge_attention_fusion
#include "edge_attention.c"
#undef edge_fusion
#include "edge_stats_weights.h"

static float sb_features[128], sb_audio_logits[8], sb_video_logits[8];

static int sb_softmax(float values[8])
{
    float maximum = values[0], sum = 0;
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(values[i])) return -3;
        if (values[i] > maximum) maximum = values[i];
    }
    for (int i = 0; i < 8; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    if (!isfinite(sum) || sum <= 0) return -3;
    for (int i = 0; i < 8; ++i) values[i] /= sum;
    return 0;
}

static int sb_classify(const float *tokens, int length, const float *weight,
                       const float *bias, float output[8])
{
    for (int channel = 0; channel < 64; ++channel) {
        float mean = 0, variance = 0;
        for (int t = 0; t < length; ++t) mean += tokens[t * 64 + channel];
        mean /= (float)length;
        for (int t = 0; t < length; ++t) {
            float delta = tokens[t * 64 + channel] - mean;
            variance += delta * delta;
        }
        variance /= (float)length;
        if (!isfinite(mean) || !isfinite(variance)) return -3;
        sb_features[channel] = mean;
        sb_features[channel + 64] = sqrtf(fmaxf(variance, 0.0f));
    }
    dense(sb_features, 128, weight, bias, 8, output);
    return sb_softmax(output);
}

int edge_fusion(const float *audio, const float *video,
                int audio_valid, int video_valid, float logits[8])
{
    int ret = edge_attention_fusion(audio, video, audio_valid, video_valid, logits);
    if (ret || !audio_valid || !video_valid) return ret;
    if (sb_softmax(logits) ||
        sb_classify(audio, 10, sb_audio_weight, sb_audio_bias, sb_audio_logits) ||
        sb_classify(video, 3, sb_video_weight, sb_video_bias, sb_video_logits)) return -3;
    for (int i = 0; i < 8; ++i) {
        float probability = .75f * logits[i] + .125f * (sb_audio_logits[i] + sb_video_logits[i]);
        logits[i] = logf(fmaxf(probability, FLT_MIN));
        if (!isfinite(logits[i])) return -3;
    }
    return 0;
}
