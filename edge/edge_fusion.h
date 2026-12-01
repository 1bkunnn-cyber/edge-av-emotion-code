#ifndef EDGE_FUSION_H
#define EDGE_FUSION_H
/* Inputs: row-major [10][64] audio and chronological [3][64] video tokens.
 * Scores are uncalibrated logits, not clinical confidence.
 * Returns 0, -1 invalid arguments/masks, -2 no modality, -3 nonfinite data.
 * Caller owns synchronization, freshness checks, dequantization and buffers.
 * Calls must be serialized: this implementation uses about 7 KiB static workspace
 * to avoid overflowing the embedded main-thread stack. */
int edge_fusion(const float *audio, const float *video,
                int audio_valid, int video_valid, float logits[8]);
#endif
