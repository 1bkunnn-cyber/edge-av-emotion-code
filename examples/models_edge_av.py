"""Principle-verification primitives for Edge Audio-Visual Emotion Recognition.

Scope notice:
This standalone NumPy module verifies three algorithmic/numerical components
described in the paper without requiring the vendor GPU/Linger/Zephyr stack:
1. Piecewise zero-variance stabilized standard deviation (`safe_std_with_grad`).
2. The deployed `StatsBlend` probability mixture formula:
       p = 0.75 * p_attention + 0.125 * p_audio_stats + 0.125 * p_video_stats
   when both modalities are valid, reverting to `p_attention` for single-modality
   inputs and rejecting when both modalities are invalid (using random test
   weights for interface verification; full trained weights live in the
   workspace archives listed in README.md).
3. Exact vendor reciprocal power-of-two INT8 quantization helpers.
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def safe_std_with_grad(x: np.ndarray, axis: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute population std and its analytical subgradient wrt `x`.

    Zero-variance slices yield exact 0.0 forward std and 0.0 subgradient, while
    positive-variance slices remain bit-exact to `sqrt(var)`.
    """
    n = x.shape[axis]
    mean = np.mean(x, axis=axis, keepdims=True)
    diff = x - mean
    var = np.mean(diff ** 2, axis=axis, keepdims=True)

    std = np.zeros_like(var)
    pos = var > 0.0
    std[pos] = np.sqrt(var[pos])

    grad = np.zeros_like(x)
    pos_b = np.broadcast_to(pos, x.shape)
    std_b = np.broadcast_to(std, x.shape)
    grad[pos_b] = diff[pos_b] / (n * std_b[pos_b])
    return np.squeeze(std, axis=axis), grad


def naive_std_with_grad(x: np.ndarray, axis: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Unstabilized `sqrt(var(x))` illustrating the zero-variance NaN gradient bug."""
    n = x.shape[axis]
    mean = np.mean(x, axis=axis, keepdims=True)
    diff = x - mean
    var = np.mean(diff ** 2, axis=axis, keepdims=True)
    std = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        grad = diff / (n * std)
    return np.squeeze(std, axis=axis), grad


class StatsBlendFusionDemo:
    """Principle-verification model matching the deployed `StatsBlend` probability rule.

    Matches `improve/stats_blend.py` and `candidate/edge_fusion.c`:
    - Baseline branch: bidirectional cross-attention + temporal mean pooling -> logits.
    - Independent modality heads: training-normalized temporal `[mean, std]` linear heads.
    - Dual-valid (`mode == "both"`):
          p_blend = 0.75 * softmax(z_attn) + 0.125 * softmax(z_aud_stats)
                  + 0.125 * softmax(z_vid_stats)
      returned as log-probabilities `log(clip(p_blend, tiny))`.
    - Single-valid (`audio_only` / `video_only`): returns baseline attention logits.
    - Dual-invalid (`none`): explicit rejection (`None`).
    """

    def __init__(self, dim: int = 64, num_classes: int = 8, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(dim)
        self.dim = dim
        self.num_classes = num_classes
        self.blend = (0.75, 0.125, 0.125)

        # Cross-attention projections + baseline classifier
        self.w_q_a = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_k_v = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_v_v = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_q_v = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_k_a = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_v_a = rng.normal(0, s, (dim, dim)).astype(np.float32)
        self.w_attn_cls = rng.normal(0, s, (2 * dim, num_classes)).astype(np.float32)
        self.b_attn_cls = np.zeros((num_classes,), dtype=np.float32)

        # Independent folded stats linear heads (audio: 2*dim -> C, video: 2*dim -> C)
        self.w_aud_stats = rng.normal(0, s, (2 * dim, num_classes)).astype(np.float32)
        self.b_aud_stats = np.zeros((num_classes,), dtype=np.float32)
        self.w_vid_stats = rng.normal(0, s, (2 * dim, num_classes)).astype(np.float32)
        self.b_vid_stats = np.zeros((num_classes,), dtype=np.float32)

    def _cross_attend(
        self, q_src: np.ndarray, kv_src: np.ndarray, w_q: np.ndarray, w_k: np.ndarray, w_v: np.ndarray
    ) -> np.ndarray:
        q = q_src @ w_q
        k = kv_src @ w_k
        v = kv_src @ w_v
        attn = softmax((q @ np.swapaxes(k, -1, -2)) / np.sqrt(self.dim), axis=-1)
        return q_src + (attn @ v)

    def _stats_features(self, tok: np.ndarray) -> np.ndarray:
        mean = np.mean(tok, axis=1)
        std, _ = safe_std_with_grad(tok, axis=1)
        return np.concatenate([mean, std], axis=-1)

    def forward(
        self, audio_tok: np.ndarray, video_tok: np.ndarray, mode: str = "both"
    ) -> tuple[np.ndarray | None, dict[str, str]]:
        if mode == "none":
            return None, {"status": "rejected", "reason": "both_modalities_invalid"}

        if mode == "both":
            a_ctx = self._cross_attend(audio_tok, video_tok, self.w_q_a, self.w_k_v, self.w_v_v)
            v_ctx = self._cross_attend(video_tok, audio_tok, self.w_q_v, self.w_k_a, self.w_v_a)
            attn_logits = np.concatenate([np.mean(a_ctx, axis=1), np.mean(v_ctx, axis=1)], axis=-1) @ self.w_attn_cls + self.b_attn_cls
            aud_logits = self._stats_features(audio_tok) @ self.w_aud_stats + self.b_aud_stats
            vid_logits = self._stats_features(video_tok) @ self.w_vid_stats + self.b_vid_stats

            w_attn, w_aud, w_vid = self.blend
            prob = w_attn * softmax(attn_logits, axis=-1) + w_aud * softmax(aud_logits, axis=-1) + w_vid * softmax(vid_logits, axis=-1)
            log_prob = np.log(np.maximum(prob, np.finfo(np.float32).tiny))
            return log_prob, {"status": "ok", "mode": "both_stats_blend"}

        if mode == "audio_only":
            a_feat = np.mean(audio_tok, axis=1)
            v_zero = np.zeros_like(a_feat)
            logits = np.concatenate([a_feat, v_zero], axis=-1) @ self.w_attn_cls + self.b_attn_cls
            return logits, {"status": "ok", "mode": "audio_only_baseline"}

        if mode == "video_only":
            v_feat = np.mean(video_tok, axis=1)
            a_zero = np.zeros_like(v_feat)
            logits = np.concatenate([a_zero, v_feat], axis=-1) @ self.w_attn_cls + self.b_attn_cls
            return logits, {"status": "ok", "mode": "video_only_baseline"}

        raise ValueError(f"Unsupported modality mode: {mode}")


def quantize_int8_reciprocal_scale(x: np.ndarray, vendor_scale: int) -> np.ndarray:
    """Symmetric power-of-two INT8 quantization using vendor reciprocal scale S (step = 1/S)."""
    q = np.rint(x * float(vendor_scale))
    return np.clip(q, -128, 127).astype(np.int8)
