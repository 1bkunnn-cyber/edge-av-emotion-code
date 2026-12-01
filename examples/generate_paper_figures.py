"""Generate publication-quality IEEE vector PDF figures from frozen CSVs."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#595959"


def plot_stage7_imbalance() -> None:
    df = pd.read_csv(DATA_DIR / "stage7_method_summary.csv")
    methods = ["joint", "aux", "ogm_ge", "pmr"]
    labels = ["Joint CE", "Aux CE", "OGM-GE", "PMR"]

    def get_vals(backend: str, mode: str, metric: str = "accuracy") -> tuple[list[float], list[float]]:
        means, sds = [], []
        for m in methods:
            row = df[(df["method"] == m) & (df["backend"] == backend) & (df["mode"] == mode) & (df["metric"] == metric)]
            means.append(float(row["mean"].iloc[0]) * 100.0)
            sds.append(float(row["sd"].iloc[0]) * 100.0)
        return means, sds

    fp32_m, fp32_s = get_vals("fp32_best", "both")
    int8_m, int8_s = get_vals("int8_best", "both")
    aud_m, aud_s = get_vals("int8_best", "audio")
    vid_m, vid_s = get_vals("int8_best", "video")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.55), sharey=True)
    x = np.arange(len(methods))
    w = 0.34

    # Panel A: FP32 vs INT8 Fusion
    b1 = ax1.bar(x - w / 2, fp32_m, w, yerr=fp32_s, capsize=2.5, color=C_BLUE, label="FP32 (Best)", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, int8_m, w, yerr=int8_s, capsize=2.5, color=C_ORANGE, label="INT8 C-Sim (Best)", edgecolor="black", linewidth=0.5)
    ax1.axhline(71.97, color=C_TEAL, linestyle="--", linewidth=1.1, label="Deployed Attn+Stats (71.97%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Dev-Set Accuracy (%)")
    ax1.set_title("(a) FP32 vs. INT8 Quantization Drop")
    ax1.set_ylim(0, 98)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.0)

    for bars, sds in [(b1, fp32_s), (b2, int8_s)]:
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    # Panel B: INT8 Modality Breakdown
    b3 = ax2.bar(x - w / 2, aud_m, w, yerr=aud_s, capsize=2.5, color=C_PURPLE, label="INT8 Audio-Only", edgecolor="black", linewidth=0.5)
    b4 = ax2.bar(x + w / 2, vid_m, w, yerr=vid_s, capsize=2.5, color=C_TEAL, label="INT8 Video-Only", edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("(b) INT8 Single-Modality Breakdown")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    for bars, sds in [(b3, aud_s), (b4, vid_s)]:
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_stage7_imbalance.pdf")
    fig.savefig(OUT_DIR / "fig_stage7_imbalance.png", dpi=300)
    plt.close(fig)


def plot_stage8_latency() -> None:
    df = pd.read_csv(DATA_DIR / "stage8_paired_times.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.65, 2.55), gridspec_kw={"width_ratios": [1.85, 1.05]})
    rng = np.random.default_rng(7)

    # Panel (a): 3-Frame Visual CNN (n=6 alternating pairs on 1 clip)
    v_groups = ["inactive_local", "native_rejected"]
    v_titles = ["Pruned Local\n(n=6)", "Native DW\n[Rej.] (n=6)"]
    x1 = np.arange(len(v_groups))
    w = 0.36

    for idx, (g, col_new) in enumerate(zip(v_groups, [C_TEAL, C_ORANGE])):
        sub = df[df["method"] == g]
        om, osd = sub["old_ms"].mean(), sub["old_ms"].std(ddof=1)
        nm, nsd = sub["optimized_ms"].mean(), sub["optimized_ms"].std(ddof=1)
        d = (nm - om) / om * 100.0
        sign = "+" if d > 0 else ""

        ax1.bar(idx - w / 2, om, w, yerr=osd, capsize=2.2, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Baseline (v44)" if idx == 0 else "")
        ax1.bar(idx + w / 2, nm, w, yerr=nsd, capsize=2.2, color=col_new, edgecolor="black", linewidth=0.5, label="v49 / Rej." if idx == 0 else "")
        # Overlay paired sample dots
        jx = rng.uniform(-0.05, 0.05, len(sub))
        ax1.scatter(np.full(len(sub), idx - w / 2) + jx, sub["old_ms"], color="black", s=7, zorder=4, alpha=0.7)
        ax1.scatter(np.full(len(sub), idx + w / 2) + jx, sub["optimized_ms"], color="black", s=7, zorder=4, alpha=0.7)

        ax1.text(idx - w / 2, om + osd + 130, f"{om:.0f}", ha="center", va="bottom", fontsize=6.4)
        ax1.text(idx + w / 2, nm + nsd + 130, f"{nm:.0f}\n({sign}{d:.1f}%)", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(v_titles, fontsize=7.0)
    ax1.set_ylabel("On-Device Latency (ms)")
    ax1.set_title("(a) 3-Frame CNN", fontsize=8.0)
    ax1.set_ylim(0, 8100)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.2)

    # Panel (b): Independent Audio Subgraph (n=10 alternating pairs on 1 clip)
    sub_a = df[df["method"] == "audio_only"]
    om_a, osd_a = sub_a["old_ms"].mean(), sub_a["old_ms"].std(ddof=1)
    nm_a, nsd_a = sub_a["optimized_ms"].mean(), sub_a["optimized_ms"].std(ddof=1)
    d_a = (nm_a - om_a) / om_a * 100.0

    ax2.bar(-w / 2, om_a, w, yerr=osd_a, capsize=2.2, color=C_GRAY, edgecolor="black", linewidth=0.5)
    ax2.bar(w / 2, nm_a, w, yerr=nsd_a, capsize=2.2, color=C_TEAL, edgecolor="black", linewidth=0.5)
    ja = rng.uniform(-0.05, 0.05, len(sub_a))
    ax2.scatter(np.full(len(sub_a), -w / 2) + ja, sub_a["old_ms"], color="black", s=7, zorder=4, alpha=0.7)
    ax2.scatter(np.full(len(sub_a), w / 2) + ja, sub_a["optimized_ms"], color="black", s=7, zorder=4, alpha=0.7)

    ax2.text(-w / 2, om_a + osd_a + 18, f"{om_a:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax2.text(w / 2, sub_a["optimized_ms"].max() + 25, f"{nm_a:.1f}\n({d_a:.1f}%)", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax2.set_xticks([0])
    ax2.set_xticklabels(["Indep. Audio\n(n=10)"], fontsize=7.0)
    ax2.set_title("(b) Audio Subgraph", fontsize=8.0)
    ax2.set_ylim(0, 920)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(pad=0.45)
    fig.savefig(OUT_DIR / "fig_stage8_latency.pdf")
    fig.savefig(OUT_DIR / "fig_stage8_latency.png", dpi=300)
    plt.close(fig)


def plot_stage9_qat() -> None:
    df = pd.read_csv(DATA_DIR / "stage9_per_run.csv")
    sub = df[df["mode"] == "both"]

    methods = ["fp32", "qat"]
    backends = ["fp32_at_selected", "actual_int8_best", "fake_int8_last"]
    b_labels = ["FP32 (Selected)", "Actual INT8 C-Sim (Best)", "Fake-Quant (Last Epoch)"]
    colors = [C_BLUE, C_TEAL, C_ORANGE]

    fig, ax = plt.subplots(figsize=(3.55, 2.35))
    x = np.arange(len(methods))
    w = 0.24

    for idx, (bk, bl, col) in enumerate(zip(backends, b_labels, colors)):
        means, sds = [], []
        for m in methods:
            vals = sub[(sub["method"] == m) & (sub["backend"] == bk)]["accuracy"] * 100.0
            means.append(float(vals.mean()))
            sds.append(float(vals.std(ddof=1)))
        offset = (idx - 1) * w
        bars = ax.bar(x + offset, means, w, yerr=sds, capsize=2.2, color=col, label=bl, edgecolor="black", linewidth=0.5)
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)

    ax.axhline(71.9665, color=C_GRAY, linestyle="--", linewidth=1.0, label="Frozen Baseline (71.97%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["FP32 Fine-Tuning (n=3)", "Fixed-Scale QAT (n=3)"])
    ax.set_ylabel("Dev-Set Fusion Accuracy (%)")
    ax.set_ylim(66, 77.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_stage9_qat.pdf")
    fig.savefig(OUT_DIR / "fig_stage9_qat.png", dpi=300)
    plt.close(fig)


def plot_model_architecture() -> None:
    """Draw a clean vertical bottom-up vector architecture figure modeled after ICPR 2022 Fig. 1."""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(7.15, 4.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Palette matching ICPR 2022 Fig. 1 (soft academic blue, green, warm coral/amber)
    C_CONV = "#D6EAF8"
    EC_CONV = "#5499C7"
    C_EFF = "#EBF5FB"
    EC_EFF = "#2E86C1"
    C_ATTN = "#FADBD8"
    EC_ATTN = "#C0392B"
    C_POOL = "#D5F5E3"
    EC_POOL = "#27AE60"
    C_CLS = "#F8F9F9"
    EC_CLS = "#566573"
    C_PRUNE = "#F2F3F4"
    EC_PRUNE = "#99A3A4"

    def rbox(x: float, y: float, w: float, h: float, text: str, fc: str, ec: str, fs: float = 6.8, bold: bool = False, ls: str = "-") -> None:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.55", facecolor=fc, edgecolor=ec, linewidth=0.75, linestyle=ls)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#1C2833")

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#2C3E50", lw: float = 0.8, ls: str = "-") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=color, lw=lw, linestyle=ls))

    def circ_op(cx: float, cy: float, sym: str = r"$\otimes$") -> None:
        ax.text(cx, cy, sym, ha="center", va="center", fontsize=9.5, color="#2C3E50")

    # Outer dashed panel frames (like ICPR 2022 Fig. 1)
    ax.add_patch(Rectangle((1.0, 1.5), 37.0, 59.0, fill=False, edgecolor="#7F8C8D", linewidth=0.8, linestyle="--"))
    ax.add_patch(Rectangle((40.0, 1.5), 59.0, 59.0, fill=False, edgecolor="#7F8C8D", linewidth=0.8, linestyle="--"))

    ax.text(19.5, 3.3, "(a) Original ICPR 2022 (ia, Server FP32)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#2C3E50")
    ax.text(69.5, 3.3, "(b) Edge-Adapted CSK6 Architecture (VENUS INT8 + AP FP32)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#2C3E50")

    # ================= PANEL (a): Original ICPR 2022 ia =================
    xv1, xa1 = 5.0, 24.0
    bw = 10.5
    # Inputs
    ax.text(xv1 + bw / 2, 6.8, "Video (15f, 224px)", ha="center", va="center", fontsize=6.6)
    ax.text(xa1 + bw / 2, 6.8, "Audio (MFCC)", ha="center", va="center", fontsize=6.6)
    arrow(xv1 + bw / 2, 8.2, xv1 + bw / 2, 10.5)
    arrow(xa1 + bw / 2, 8.2, xa1 + bw / 2, 16.0)

    # EfficientFace + Conv1D
    rbox(xv1, 10.5, bw, 3.6, "EfficientFace", C_EFF, EC_EFF)
    arrow(xv1 + bw / 2, 14.1, xv1 + bw / 2, 16.0)

    rbox(xv1, 16.0, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    rbox(xv1, 20.2, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    arrow(xv1 + bw / 2, 19.2, xv1 + bw / 2, 20.2)

    rbox(xa1, 16.0, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    rbox(xa1, 20.2, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    arrow(xa1 + bw / 2, 19.2, xa1 + bw / 2, 20.2)

    # Attention blocks
    rbox(12.2, 26.8, 6.5, 4.4, "Attention\nV->A", C_ATTN, EC_ATTN, fs=6.4)
    rbox(20.8, 26.8, 6.5, 4.4, "Attention\nA->V", C_ATTN, EC_ATTN, fs=6.4)

    # Cross wires (q, k) - clean dark slate orthogonal routing (no misleading red lines)
    arrow(xv1 + bw / 2, 23.4, xv1 + bw / 2, 34.5)
    arrow(xa1 + bw / 2, 23.4, xa1 + bw / 2, 34.5)
    ax.plot([xv1 + bw / 2, 13.8, 13.8], [24.6, 24.6, 26.8], color="#2C3E50", lw=0.75)
    ax.plot([xa1 + bw / 2, 25.7, 25.7], [24.6, 24.6, 26.8], color="#2C3E50", lw=0.75)
    ax.plot([xv1 + bw / 2, 22.4, 22.4], [25.6, 25.6, 26.8], color="#5D6D7E", lw=0.75, ls="--")
    ax.plot([xa1 + bw / 2, 17.1, 17.1], [25.6, 25.6, 26.8], color="#5D6D7E", lw=0.75, ls="--")
    ax.text(13.1, 25.9, "k", fontsize=5.8, color="#2C3E50")
    ax.text(17.4, 25.9, "q", fontsize=5.8, color="#5D6D7E")
    ax.text(21.7, 25.9, "q", fontsize=5.8, color="#5D6D7E")
    ax.text(26.0, 25.9, "k", fontsize=5.8, color="#2C3E50")

    # Multiply/fuse nodes
    circ_op(xv1 + bw / 2, 35.6)
    circ_op(xa1 + bw / 2, 35.6)
    arrow(15.45, 31.2, xv1 + bw / 2 + 0.4, 34.8)
    arrow(24.05, 31.2, xa1 + bw / 2 - 0.4, 34.8)

    # Upper Conv1D + Pooling + Classification
    arrow(xv1 + bw / 2, 36.6, xv1 + bw / 2, 38.5)
    arrow(xa1 + bw / 2, 36.6, xa1 + bw / 2, 38.5)
    rbox(xv1, 38.5, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    rbox(xv1, 42.7, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    arrow(xv1 + bw / 2, 41.7, xv1 + bw / 2, 42.7)

    rbox(xa1, 38.5, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    rbox(xa1, 42.7, bw, 3.2, "Conv1D block", C_CONV, EC_CONV)
    arrow(xa1 + bw / 2, 41.7, xa1 + bw / 2, 42.7)

    arrow(xv1 + bw / 2, 45.9, xv1 + bw / 2, 48.0)
    arrow(xa1 + bw / 2, 45.9, xa1 + bw / 2, 48.0)
    rbox(xv1, 48.0, bw, 3.2, "Avg Pooling", C_POOL, EC_POOL)
    rbox(xa1, 48.0, bw, 3.2, "Avg Pooling", C_POOL, EC_POOL)

    ax.plot([xv1 + bw / 2, xv1 + bw / 2, 19.5], [51.2, 53.0, 53.0], color="#2C3E50", lw=0.8)
    ax.plot([xa1 + bw / 2, xa1 + bw / 2, 19.5], [51.2, 53.0, 53.0], color="#2C3E50", lw=0.8)
    arrow(19.5, 53.0, 19.5, 54.8)
    rbox(12.0, 54.8, 15.0, 3.6, "Classification (8-cls)", C_CLS, EC_CLS, bold=True)

    # ================= PANEL (b): Our Edge-Adapted CSK6 =================
    # Hardware boundary (NPU below, AP above)
    ax.add_patch(Rectangle((41.2, 5.5), 56.6, 25.0, facecolor="#FEF9E7", edgecolor="#D55E00", linewidth=0.7, linestyle=":"))
    ax.add_patch(Rectangle((41.2, 31.5), 56.6, 27.8, facecolor="#F4FBF8", edgecolor="#009E73", linewidth=0.7, linestyle=":"))
    ax.text(69.5, 29.2, "VENUS NPU (INT8)", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#A04000")
    ax.text(42.2, 57.8, "AP MCU (FP32)", ha="left", va="center", fontsize=6.7, fontweight="bold", color="#006B4E")

    xv2, xa2 = 46.0, 77.5
    bw2 = 13.5

    # Inputs
    ax.text(xv2 + bw2 / 2, 7.2, "Video (3f, 112px)\nPico Face Crop", ha="center", va="center", fontsize=6.4)
    ax.text(xa2 + bw2 / 2, 7.2, "Audio (16kHz, 3s)\nMFCC [1,10,156]", ha="center", va="center", fontsize=6.4)
    arrow(xv2 + bw2 / 2, 9.2, xv2 + bw2 / 2, 11.2)
    arrow(xa2 + bw2 / 2, 9.2, xa2 + bw2 / 2, 13.5)

    # Visual Stage0 + Pruned Local Branch (exact archived vendor scales S_x=128, S_y=2^27)
    rbox(42.5, 11.2, 10.5, 4.4, "Stage0 Main\nS_x = 128 (2^7)", C_EFF, EC_EFF, fs=6.1)
    rbox(54.2, 11.2, 10.8, 4.4, "Local Branch\nS_y=2^27 (Pruned)", C_PRUNE, EC_PRUNE, fs=5.9, ls="--")

    arrow(47.75, 15.6, 51.0, 17.5)
    arrow(59.6, 15.6, 54.5, 17.5, color="#99A3A4", ls=":")
    rbox(46.0, 17.5, bw2, 3.8, "INT8 Add (0 LSB)\n65,536-pair Verified", C_CONV, EC_CONV, fs=6.1)
    arrow(xv2 + bw2 / 2, 21.3, xv2 + bw2 / 2, 23.0)
    rbox(xv2, 23.0, bw2, 4.2, "Visual CNN Stage1-3\n(-15.93% Latency)", C_EFF, EC_EFF, fs=6.2, bold=True)

    # Audio Independent Subgraph
    rbox(xa2, 13.5, bw2, 5.2, "Audio CNN (32/64ch)\nIndep. Subgraph\n(-89.79% Latency)", C_CONV, EC_CONV, fs=6.2, bold=True)
    arrow(xa2 + bw2 / 2, 18.7, xa2 + bw2 / 2, 23.0)
    rbox(xa2, 23.0, bw2, 4.2, "Audio Tokens A\n[Ta x 64] (INT8)", C_CONV, EC_CONV, fs=6.2)

    # Cross NPU->AP boundary to Attention
    arrow(xv2 + bw2 / 2, 27.2, xv2 + bw2 / 2, 42.0)
    arrow(xa2 + bw2 / 2, 27.2, xa2 + bw2 / 2, 42.0)

    rbox(61.5, 34.0, 7.6, 4.8, "Attention\nV->A", C_ATTN, EC_ATTN, fs=6.4)
    rbox(70.5, 34.0, 7.6, 4.8, "Attention\nA->V", C_ATTN, EC_ATTN, fs=6.4)

    # Cross-attention wires (clean dark slate + slate dashed with q/k labels, no red lines)
    ax.plot([xv2 + bw2 / 2, 63.3, 63.3], [32.1, 32.1, 34.0], color="#2C3E50", lw=0.75)
    ax.plot([xa2 + bw2 / 2, 76.3, 76.3], [32.1, 32.1, 34.0], color="#2C3E50", lw=0.75)
    ax.plot([xv2 + bw2 / 2, 72.3, 72.3], [33.0, 33.0, 34.0], color="#5D6D7E", lw=0.75, ls="--")
    ax.plot([xa2 + bw2 / 2, 67.3, 67.3], [33.0, 33.0, 34.0], color="#5D6D7E", lw=0.75, ls="--")
    ax.text(62.5, 33.2, "k", fontsize=5.8, color="#2C3E50")
    ax.text(67.6, 33.2, "q", fontsize=5.8, color="#5D6D7E")
    ax.text(71.5, 33.2, "q", fontsize=5.8, color="#5D6D7E")
    ax.text(76.6, 33.2, "k", fontsize=5.8, color="#2C3E50")

    # Modality Gate box between streams
    rbox(63.0, 40.5, 13.6, 4.2, "Modality Gate\nboth/aud/vid/reject", "#FCF3CF", "#B7950B", fs=6.0)

    circ_op(xv2 + bw2 / 2, 42.8, r"$\oplus$")
    circ_op(xa2 + bw2 / 2, 42.8, r"$\oplus$")
    arrow(65.3, 38.8, xv2 + bw2 / 2 + 0.5, 42.1)
    arrow(74.3, 38.8, xa2 + bw2 / 2 - 0.5, 42.1)

    # Stabilized Stats Heads + StatsBlend Probability Mixture
    arrow(xv2 + bw2 / 2, 43.8, xv2 + bw2 / 2, 46.5)
    arrow(xa2 + bw2 / 2, 43.8, xa2 + bw2 / 2, 46.5)
    rbox(xv2, 46.5, bw2, 4.4, "Video Stats Head\n[mu, sigma] -> p_vid", C_POOL, EC_POOL, fs=6.0, bold=True)
    rbox(xa2, 46.5, bw2, 4.4, "Audio Stats Head\n[mu, sigma] -> p_aud", C_POOL, EC_POOL, fs=6.0, bold=True)

    # StatsBlend Probability Mixture
    ax.plot([xv2 + bw2 / 2, xv2 + bw2 / 2, 69.5], [50.9, 52.8, 52.8], color="#2C3E50", lw=0.8)
    ax.plot([xa2 + bw2 / 2, xa2 + bw2 / 2, 69.5], [50.9, 52.8, 52.8], color="#2C3E50", lw=0.8)
    arrow(69.5, 52.8, 69.5, 54.0)
    rbox(55.5, 54.0, 28.0, 4.4, "StatsBlend: 0.75 p_attn + 0.125 p_aud + 0.125 p_vid\n(Single-Modality -> p_attn Only)", C_CLS, EC_CLS, fs=5.8, bold=True)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig_model_architecture.pdf")
    fig.savefig(OUT_DIR / "fig_model_architecture.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_model_architecture()
    plot_stage7_imbalance()
    plot_stage8_latency()
    plot_stage9_qat()
    print(f"Generated 4 IEEE PDF/PNG figures in {OUT_DIR}")
