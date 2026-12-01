"""Runnable principle-verification suite for the Edge Audio-Visual paper.

Verifies three core numerical claims:
1. Zero-variance statistics pooling gradient fix (`safe_std_with_grad`).
2. Deployed `StatsBlend` probability mixture (0.75 attention + 0.125 audio stats
   + 0.125 video stats) and single-modality / dual-invalid fallback semantics.
3. Exhaustive 65,536-pair INT8 Add equivalence check using the exact archived
   vendor reciprocal scales from `firmware-stage8-20261102/inactive-proof.json`:
   scale_x = scale_o = 128 (2^7), scale_y = 134,217,728 (2^27), step ratio 2^-20,
   maximum local perturbation 128 / 2^20 = 0.0001220703125 output LSB.
"""

from __future__ import annotations

import numpy as np

from models_edge_av import (
    StatsBlendFusionDemo,
    naive_std_with_grad,
    quantize_int8_reciprocal_scale,
    safe_std_with_grad,
)


def verify_zero_variance_grad_fix() -> None:
    print("[1/3] Verifying zero-variance statistics pooling gradient fix...")
    const_tokens = np.ones((2, 3, 64), dtype=np.float64) * 0.25
    _, naive_grad = naive_std_with_grad(const_tokens, axis=1)
    safe_out, safe_grad = safe_std_with_grad(const_tokens, axis=1)

    assert np.isnan(naive_grad).any(), "Expected NaN gradient in naive sqrt(var)"
    assert np.all(safe_out == 0.0), "Expected exact 0.0 std on constant tokens"
    assert np.all(safe_grad == 0.0) and np.isfinite(safe_grad).all(), "Expected finite 0.0 grad"

    rng = np.random.default_rng(42)
    var_tokens = rng.normal(0.0, 1.0, (2, 3, 64))
    naive_pos, naive_pos_grad = naive_std_with_grad(var_tokens, axis=1)
    safe_pos, safe_pos_grad = safe_std_with_grad(var_tokens, axis=1)
    assert np.array_equal(naive_pos, safe_pos), "Positive-variance forward must be bit-exact"
    assert np.allclose(naive_pos_grad, safe_pos_grad, atol=1e-12)
    print("  PASS: Naive sqrt(var) -> NaN; safe_std -> exact 0.0 grad & bit-exact pos var.")


def verify_stats_blend_and_fallback() -> None:
    print("[2/3] Verifying StatsBlend (0.75 / 0.125 / 0.125) & modality fallback...")
    rng = np.random.default_rng(7)
    audio_tok = rng.normal(0, 0.5, (1, 4, 64)).astype(np.float32)
    video_tok = rng.normal(0, 0.5, (1, 3, 64)).astype(np.float32)

    fusion = StatsBlendFusionDemo(dim=64, num_classes=8, seed=7)
    out_both, meta_both = fusion.forward(audio_tok, video_tok, mode="both")
    out_aud, meta_aud = fusion.forward(audio_tok, video_tok, mode="audio_only")
    out_vid, meta_vid = fusion.forward(audio_tok, video_tok, mode="video_only")
    out_none, meta_none = fusion.forward(audio_tok, video_tok, mode="none")

    assert out_both is not None and out_both.shape == (1, 8) and meta_both["status"] == "ok"
    assert np.isclose(np.sum(np.exp(out_both)), 1.0, atol=1e-5), "Blend output must be valid log-prob"
    assert out_aud is not None and not np.allclose(out_both, out_aud)
    assert out_vid is not None and not np.allclose(out_both, out_vid)
    assert out_none is None and meta_none["status"] == "rejected"
    print(f"  PASS: StatsBlend log-prob sum=1.0; single-modality fallback ok; none -> {meta_none['reason']}.")


def verify_archived_int8_add_equivalence() -> None:
    """Exhaustively check all 256 x 256 = 65,536 signed INT8 pairs using archived vendor scales.

    Source archive: firmware-stage8-20261102/inactive-proof.json
    Source ONNX SHA256: ffd0cebf5305c3b4433c6011f2344ab5be9c63202d2b5f2f3d85895009b9e12a
    - Vendor reciprocal scale_x = 128 (2^7) -> dequant step 2^-7
    - Vendor reciprocal scale_y = 134,217,728 (2^27) -> dequant step 2^-27
    - Vendor reciprocal scale_o = 128 (2^7) -> dequant step 2^-7
    - Step ratio = scale_x / scale_y = 128 / 134,217,728 = 2^-20
    - Max perturbation = 128 * 2^-20 = 2^-13 = 0.0001220703125 output LSB < 0.5
    """
    print("[3/3] Running exhaustive 65,536-pair INT8 Add check (archived vendor scales)...")
    vals = np.arange(-128, 128, dtype=np.int32)
    q_x, q_y = np.meshgrid(vals, vals, indexing="ij")

    scale_x = 128.0
    scale_y = 134217728.0
    scale_o = 128.0

    real_sum = (q_x.astype(np.float64) / scale_x) + (q_y.astype(np.float64) / scale_y)
    q_out = np.clip(np.rint(real_sum * scale_o), -128, 127).astype(np.int8)
    q_x_only = q_x.astype(np.int8)

    max_lsb_diff = int(np.max(np.abs(q_out.astype(np.int32) - q_x_only.astype(np.int32))))
    max_local_lsb = 128.0 * (scale_o / scale_y)

    assert q_out.size == 65536
    assert np.isclose(max_local_lsb, 0.0001220703125, atol=1e-15)
    assert max_lsb_diff == 0, f"Expected 0 LSB diff, got {max_lsb_diff}"

    sample = np.array([-0.5, 0.0, 0.25], dtype=np.float32)
    assert np.array_equal(quantize_int8_reciprocal_scale(sample, 128), np.array([-64, 0, 32], dtype=np.int8))

    print(
        f"  PASS: Checked all {q_out.size} INT8 pairs (scale_x=scale_o=128, scale_y=134217728); "
        f"max_local_perturbation={max_local_lsb:.13f} output LSB; max_lsb_diff={max_lsb_diff}."
    )


if __name__ == "__main__":
    verify_zero_variance_grad_fix()
    verify_stats_blend_and_fallback()
    verify_archived_int8_add_equivalence()
    print("ALL PRINCIPLE VERIFICATION CHECKS PASSED.")
