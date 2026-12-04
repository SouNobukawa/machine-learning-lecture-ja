"""Generate the figures used in text.tex.

Note: matplotlib mathtext has no \\bm, so figures use \\boldsymbol (same look).

Usage (from class_ML/):
    uv run --with matplotlib --with numpy --with scipy python make_figures.py
Outputs: figures/*.pdf  (vector graphics, included with \includegraphics)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "Hiragino Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
})
NAVY = "#1F3A5F"
RED = "#C0392B"
GRAY = "#7F8C8D"
GREEN = "#1E8449"
BLUE = "#3A8ECE"
INK_T = "#20262E"


def save(fig, name):
    """Save as PDF (for \includegraphics in text.tex) and PNG (for pptx slides)."""
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"  figures/{name}.pdf + .png")


# ---------------------------------------------------------------- chapter 1
def fig_fit():
    """Underfitting / appropriate / overfitting on the same data."""
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 11)
    y_true = np.sin(2 * np.pi * x) * 0.8
    y = y_true + rng.normal(0, 0.18, x.size)
    xs = np.linspace(-0.02, 1.02, 300)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, (M, title) in zip(axes, [(1, "未学習（$M=1$）"), (3, "適切（$M=3$）"), (10, "過学習（$M=10$）")]):
        c = np.polyfit(x, y, M)
        ax.plot(xs, np.sin(2 * np.pi * xs) * 0.8, color=GRAY, ls="--", lw=1.2, label="真の関係")
        ax.plot(xs, np.polyval(c, xs), color=RED, lw=1.8, label="学習した仮説 $h$")
        ax.scatter(x, y, s=22, color=NAVY, zorder=5, label="訓練データ")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("$x$")
        ax.set_ylim(-1.7, 1.7)
    axes[0].set_ylabel("$y$")
    axes[0].legend(loc="upper right", fontsize=7)
    save(fig, "ch1_fit")


def fig_error_curve():
    """Training error decreases, generalization error is U-shaped."""
    M = np.linspace(0.6, 10, 300)
    train = 1.0 / (M ** 1.15) + 0.03
    gen = train + 0.016 * np.abs(M - 1) ** 2.1
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.plot(M, train, color=NAVY, lw=2, label=r"訓練誤差（経験損失 $L_D$）")
    ax.plot(M, gen, color=RED, lw=2, label=r"汎化誤差 $L_{\mathrm{gen}}$")
    m_best = M[np.argmin(gen)]
    ax.axvline(m_best, color=GRAY, ls=":", lw=1.2)
    ax.annotate("最適な複雑さ", xy=(m_best, gen.min()), xytext=(m_best + 0.6, gen.min() + 0.5),
                fontsize=8, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.text(1.35, 0.13, "未学習", fontsize=9, color=GRAY, ha="center")
    ax.text(8.7, 0.13, "過学習", fontsize=9, color=GRAY, ha="center")
    ax.set_xlabel("モデルの複雑さ（仮説空間の大きさ）")
    ax.set_ylabel("誤差")
    ax.set_ylim(0, 1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", fontsize=8)
    save(fig, "ch1_error_curve")


# ---------------------------------------------------------------- chapter 2
def _arrow(ax, tail, head, color, label=None, lw=1.8, ls="-", label_offset=(0.08, 0.08)):
    ax.annotate("", xy=head, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        mx, my = (tail[0] + head[0]) / 2, (tail[1] + head[1]) / 2
        ax.text(mx + label_offset[0], my + label_offset[1], label, color=color, fontsize=10)


def fig_vec_ops():
    """Vector addition (parallelogram) and scalar multiple."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    x, y = np.array([3, 1]), np.array([1, 2.5])
    ax = axes[0]
    _arrow(ax, (0, 0), x, NAVY, r"$\boldsymbol{x}$", label_offset=(0.05, -0.35))
    _arrow(ax, (0, 0), y, GREEN, r"$\boldsymbol{y}$", label_offset=(-0.45, 0.05))
    _arrow(ax, (0, 0), x + y, RED, r"$\boldsymbol{x}+\boldsymbol{y}$", label_offset=(0.05, 0.12))
    _arrow(ax, x, x + y, GREEN, None, lw=1.0, ls=":")
    _arrow(ax, y, x + y, NAVY, None, lw=1.0, ls=":")
    ax.set_title("和：矢印をつなぐ", fontsize=10)
    ax.set_xlim(-0.6, 4.8); ax.set_ylim(-0.8, 4.2)
    ax = axes[1]
    _arrow(ax, (0, 0), x, NAVY, r"$\boldsymbol{x}$", label_offset=(0.05, -0.4))
    _arrow(ax, (0, 0), 1.6 * x, RED, r"$1.6\,\boldsymbol{x}$", label_offset=(0.05, 0.2))
    _arrow(ax, (0, 0), -0.8 * x, GRAY, r"$-0.8\,\boldsymbol{x}$", label_offset=(-0.3, -0.5))
    ax.set_title("スカラー倍：伸縮（負なら反転）", fontsize=10)
    ax.set_xlim(-3.2, 5.6); ax.set_ylim(-1.6, 2.4)
    for ax in axes:
        ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ch2_vec_ops")


def fig_projection():
    """Inner product = projection length x ||y||."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    x = np.array([2.2, 2.6]); y = np.array([4.6, 0.95])
    u = y / np.linalg.norm(y)                 # unit vector along y
    n = np.array([-u[1], u[0]])               # unit normal to y
    p = (x @ u) * u                           # orthogonal projection of x onto y

    _arrow(ax, (0, 0), y, GREEN, None, lw=1.8)
    ax.text(y[0] + 0.12, y[1] - 0.05, r"$\boldsymbol{y}$", color=GREEN, fontsize=11)
    _arrow(ax, (0, 0), x, NAVY, None, lw=1.8)
    ax.text(x[0] - 0.6, x[1] + 0.05, r"$\boldsymbol{x}$", color=NAVY, fontsize=11)
    _arrow(ax, (0, 0), p, RED, None, lw=2.6)  # the projection itself, along y
    ax.plot([x[0], p[0]], [x[1], p[1]], color=GRAY, ls=":", lw=1.3)

    # right-angle marker at the foot of the perpendicular
    m = 0.22
    ax.plot([p[0] - u[0]*m, p[0] - u[0]*m + n[0]*m, p[0] + n[0]*m],
            [p[1] - u[1]*m, p[1] - u[1]*m + n[1]*m, p[1] + n[1]*m], color=GRAY, lw=0.9)

    # angle arc between y and x
    th1 = np.arctan2(y[1], y[0]); th2 = np.arctan2(x[1], x[0])
    arc = np.linspace(th1, th2, 60)
    ax.plot(0.95 * np.cos(arc), 0.95 * np.sin(arc), color="k", lw=0.9)
    ax.text(1.02, 0.42, r"$\theta$", fontsize=12)

    # measurement arrow PARALLEL TO y (offset perpendicular), not along the x-axis
    off = -n * 0.42
    ax.annotate("", xy=p + off, xytext=off,
                arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.1))
    ax.plot([0, off[0]], [0, off[1]], color=RED, lw=0.7, ls=":")
    ax.plot([p[0], p[0] + off[0]], [p[1], p[1] + off[1]], color=RED, lw=0.7, ls=":")
    mid = p / 2 + off - n * 0.30
    ang = np.degrees(np.arctan2(u[1], u[0]))
    ax.text(mid[0], mid[1], r"$\|\boldsymbol{x}\|\cos\theta$", color=RED, fontsize=10,
            ha="center", va="center", rotation=ang, rotation_mode="anchor")

    ax.set_title(r"$\boldsymbol{x}^\top\boldsymbol{y} = \|\boldsymbol{x}\|\,\|\boldsymbol{y}\|\cos\theta$"
                 "\n（赤は $\\boldsymbol{x}$ の $\\boldsymbol{y}$ 方向への正射影）", fontsize=9)
    ax.axhline(0, color="k", lw=0.5, zorder=0); ax.axvline(0, color="k", lw=0.5, zorder=0)
    ax.set_xlim(-0.9, 5.6); ax.set_ylim(-1.5, 3.3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "ch2_projection")


def fig_cossim():
    """Same direction but different length vs different direction."""
    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    a = np.array([3, 4]); b = np.array([6, 8]); c = np.array([4, 3])
    _arrow(ax, (0, 0), b, GRAY, None, lw=2.6)
    ax.text(b[0] - 2.1, b[1] - 0.1, r"$\boldsymbol{b}=2\boldsymbol{a}$", color=GRAY, fontsize=10)
    _arrow(ax, (0, 0), a, NAVY, None, lw=2.0)
    ax.text(a[0] - 1.0, a[1] - 0.15, r"$\boldsymbol{a}$", color=NAVY, fontsize=11)
    _arrow(ax, (0, 0), c, RED, None, lw=2.0)
    ax.text(c[0] + 0.15, c[1] - 0.25, r"$\boldsymbol{c}$", color=RED, fontsize=11)
    arc = np.linspace(np.arctan2(c[1], c[0]), np.arctan2(a[1], a[0]), 60)
    ax.plot(1.7 * np.cos(arc), 1.7 * np.sin(arc), color="k", lw=0.9)
    ax.text(1.55, 1.35, r"$\theta$", fontsize=11)
    ax.set_title("向きが同じなら長さが違っても\nコサイン類似度は $1$", fontsize=9)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlim(-0.7, 7.4); ax.set_ylim(-0.7, 9.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ch2_cossim")


def fig_attention():
    """Softmax weights in the numeric example."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    labels = ["猫\n$\\boldsymbol{k}_1$", "魚\n$\\boldsymbol{k}_2$", "数学\n$\\boldsymbol{k}_3$"]
    score = np.array([2.0, 1.0, 0.0])
    alpha = np.exp(score) / np.exp(score).sum()
    ax = axes[0]
    ax.bar(labels, score, color=NAVY, width=0.55)
    ax.set_title(r"スコア $\boldsymbol{q}^\top\boldsymbol{k}_i$", fontsize=10)
    ax.set_ylim(0, 2.5)
    for i, v in enumerate(score):
        ax.text(i, v + 0.08, f"{v:.0f}", ha="center", fontsize=9)
    ax = axes[1]
    ax.bar(labels, alpha, color=RED, width=0.55)
    ax.set_title(r"ソフトマックス後の重み $\alpha_i$", fontsize=10)
    ax.set_ylim(0, 0.85)
    for i, v in enumerate(alpha):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=9)
    axes[1].axhline(0, color="k", lw=0.6)
    save(fig, "ch2_attention")


def fig_neuron():
    """AND neuron: decision boundary and the weight vector as its normal."""
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    pts = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    out = np.array([0, 0, 0, 1])
    xs = np.linspace(-0.45, 1.75, 10)
    ax.fill_between(xs, 1.5 - xs, 1.9, color=RED, alpha=0.10)
    ax.plot(xs, 1.5 - xs, color=RED, lw=1.8, label=r"決定境界 $x_1+x_2=1.5$")
    for p, o in zip(pts, out):
        ax.scatter(*p, s=95, marker="o" if o else "x",
                   color=NAVY if o else GRAY, zorder=5, linewidths=2)
        dx, dy = (0.08, 0.06) if p[0] < 0.5 else (0.08, -0.16)
        ax.text(p[0] + dx, p[1] + dy, f"$a={o}$", fontsize=9)
    foot = np.array([0.35, 1.15])           # a point on the boundary, away from the data
    _arrow(ax, foot, foot + np.array([1, 1]) * 0.30, GREEN, None, lw=2.0)
    ax.text(foot[0] - 0.38, foot[1] + 0.42, r"$\boldsymbol{w}=(1,1)^\top$", color=GREEN, fontsize=9)
    ax.text(foot[0] - 0.40, foot[1] + 0.26, "（法線ベクトル）", color=GREEN, fontsize=8)
    ax.set_title("ANDを計算するニューロン", fontsize=10)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_xlim(-0.45, 1.75); ax.set_ylim(-0.45, 1.9)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "ch2_neuron")


# ------------------------------------------------- chapter 2: schematic diagrams
def _box(ax, xy, w, h, text, fc="#FFFFFF", ec=NAVY, fs=9, lw=1.2, tc="black"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, zorder=4, color=tc)


def _link(ax, p, q, color=GRAY, lw=1.0, label=None, ls="-", fs=8, shrink=0.16):
    import numpy as _np
    p, q = _np.array(p, float), _np.array(q, float)
    d = q - p
    n = _np.linalg.norm(d)
    if n > 0:
        p2, q2 = p + d / n * shrink, q - d / n * shrink
    else:
        p2, q2 = p, q
    ax.annotate("", xy=q2, xytext=p2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    if label:
        m = (p2 + q2) / 2
        ax.text(m[0], m[1] + 0.10, label, ha="center", fontsize=fs, color=color)


def fig_neuron_diagram():
    """One neuron: inputs -> weighted sum (inner product) -> activation -> output."""
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    xs = [2.6, 1.6, 0.4]
    labels = [r"$x_1$", r"$x_2$", r"$x_d$"]
    wlab = [r"$w_1$", r"$w_2$", r"$w_d$"]
    for y, lab, wl in zip(xs, labels, wlab):
        _box(ax, (0.6, y), 0.7, 0.55, lab, fc="#EEF2F7")
        _link(ax, (0.95, y), (2.62, 1.5), label=wl, fs=9)
    ax.text(0.6, 1.02, r"$\vdots$", ha="center", fontsize=13)
    _box(ax, (3.0, 1.5), 1.35, 0.8, r"$z=\boldsymbol{w}^\top\boldsymbol{x}+b$",
         fc="#FDF3D0", ec=RED, fs=10)
    ax.text(3.0, 0.72, "内積（重み付き和）", ha="center", fontsize=8, color=RED)
    _box(ax, (5.0, 1.5), 1.15, 0.8, r"$a=\sigma(z)$", fc="#E3F0E3", ec=GREEN, fs=10)
    ax.text(5.0, 0.72, "活性化関数（非線形）", ha="center", fontsize=8, color=GREEN)
    _link(ax, (3.7, 1.5), (4.4, 1.5), color="black", lw=1.4)
    _link(ax, (5.6, 1.5), (6.45, 1.5), color="black", lw=1.4)
    ax.text(6.6, 1.5, "出力", va="center", fontsize=9)
    _box(ax, (1.75, 0.05), 0.6, 0.45, r"$b$", fc="#EEF2F7", fs=9)
    _link(ax, (2.05, 0.18), (2.62, 1.10))
    ax.text(0.6, 3.1, "入力", ha="center", fontsize=9)
    ax.set_xlim(-0.1, 7.3); ax.set_ylim(-0.45, 3.4)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch2_neuron_diagram")


def fig_layer_diagram():
    """A layer is m inner products; stacking them gives the matrix W."""
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ys_in = [2.75, 2.0, 1.25, 0.3]
    in_lab = [r"$x_1$", r"$x_2$", r"$x_3$", r"$x_d$"]
    ys_out = [2.75, 1.85, 0.45]
    out_lab = [r"$a_1=\sigma(\boldsymbol{w}_1^\top\boldsymbol{x}+b_1)$",
               r"$a_2=\sigma(\boldsymbol{w}_2^\top\boldsymbol{x}+b_2)$",
               r"$a_m=\sigma(\boldsymbol{w}_m^\top\boldsymbol{x}+b_m)$"]
    for y, lab in zip(ys_in, in_lab):
        _box(ax, (0.55, y), 0.68, 0.5, lab, fc="#EEF2F7")
    ax.text(0.55, 0.80, r"$\vdots$", ha="center", fontsize=13)
    for y, lab in zip(ys_out, out_lab):
        _box(ax, (3.8, y), 2.9, 0.62, lab, fc="#FDF3D0", ec=RED, fs=9)
        for yi in ys_in:
            _link(ax, (0.9, yi), (2.35, y), lw=0.55)
    ax.text(3.8, 1.16, r"$\vdots$", ha="center", fontsize=13)
    ax.text(0.55, 3.30, "入力 $\\boldsymbol{x}\\in\\mathbb{R}^d$", ha="center", fontsize=9)
    ax.text(3.8, 3.30, "$m$ 個のニューロン＝$m$ 本の内積", ha="center", fontsize=9, color=RED)
    ax.annotate("", xy=(6.65, 1.6), xytext=(5.45, 1.6),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6))
    ax.text(6.05, 1.78, "行列で\nまとめる", ha="center", fontsize=8)
    _box(ax, (7.7, 1.6), 1.9, 0.75, r"$\boldsymbol{a}=\sigma(\boldsymbol{W}\boldsymbol{x}+\boldsymbol{b})$",
         fc="#E3F0E3", ec=GREEN, fs=10)
    ax.text(7.7, 0.95, "第3回：行列", ha="center", fontsize=8, color=GREEN)
    ax.set_xlim(-0.1, 8.8); ax.set_ylim(-0.1, 3.6)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch2_layer_diagram")


def fig_attention_flow():
    """Data flow of (single-head) attention: q,k,v -> score -> softmax -> weighted sum."""
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ys = [3.05, 2.15, 1.25]
    words = ["猫", "魚", "数学"]
    score = [2.0, 1.0, 0.0]
    alpha = [0.67, 0.24, 0.09]
    _box(ax, (0.75, 0.3), 1.3, 0.55, r"Query $\boldsymbol{q}$", fc="#FDF3D0", ec=RED, fs=10)
    ax.text(0.75, -0.25, "「食べた」", ha="center", fontsize=8, color=RED)
    for y, w, sc, al in zip(ys, words, score, alpha):
        _box(ax, (0.75, y), 1.5, 0.55, f"Key  $\\boldsymbol{{k}}$（{w}）", fc="#EEF2F7", fs=9)
        _link(ax, (1.55, y), (2.75, y), color=NAVY, lw=1.0)
        _box(ax, (3.3, y), 1.15, 0.55, f"$\\boldsymbol{{q}}^\\top\\boldsymbol{{k}}={sc:.0f}$",
             fc="#FFFFFF", ec=NAVY, fs=9)
        _link(ax, (1.2, 0.55), (2.78, y - 0.22), color=RED, lw=0.8, ls=":")
        _link(ax, (3.9, y), (4.75, y), color=GRAY, lw=1.0)
        _box(ax, (5.35, y), 1.25, 0.55, f"$\\alpha={al:.2f}$", fc="#E3F0E3", ec=GREEN, fs=9)
        _link(ax, (6.0, y), (6.93, 2.35), color=GREEN, lw=1.0)
    ax.text(3.3, 3.72, "スコア（内積）", ha="center", fontsize=9, color=NAVY)
    ax.text(5.35, 3.72, "重み（softmax）", ha="center", fontsize=9, color=GREEN)
    ax.annotate("", xy=(5.35, 0.62), xytext=(5.35, 0.98),
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8, ls=":"))
    ax.text(5.35, 0.42, r"$\sum_i \alpha_i = 1$", ha="center", fontsize=9, color=GREEN)
    _box(ax, (7.6, 2.35), 1.35, 0.8, r"$\sum_i \alpha_i \boldsymbol{v}_i$", fc="#FDF3D0", ec=RED, fs=11)
    ax.text(7.6, 1.60, "Value の重み付き和", ha="center", fontsize=8, color=RED)
    ax.text(7.6, 1.30, "（出力）", ha="center", fontsize=8, color=RED)
    ax.set_xlim(-0.2, 8.6); ax.set_ylim(-0.5, 3.95)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch2_attention_flow")


def fig_embedding():
    """One-hot (orthogonal, meaningless) vs embedding (directions carry meaning)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axes[0]
    words = ["猫", "犬", "数学"]
    for i, w in enumerate(words):
        for j in range(3):
            ax.add_patch(plt.Rectangle((j, -i - 0.4), 0.9, 0.8,
                                       facecolor=NAVY if i == j else "#FFFFFF",
                                       edgecolor=GRAY, lw=0.8))
            ax.text(j + 0.45, -i, "1" if i == j else "0", ha="center", va="center",
                    fontsize=9, color="white" if i == j else GRAY)
        ax.text(-0.35, -i, w, ha="right", va="center", fontsize=10)
    ax.text(1.35, 0.95, "ワンホット（$V$ 次元）", ha="center", fontsize=10)
    ax.text(1.35, -2.95, r"どの2語も直交：$\boldsymbol{o}_i^\top\boldsymbol{o}_j=0$",
            ha="center", fontsize=9, color=RED)
    ax.text(1.35, -3.45, "意味の近さを測れない", ha="center", fontsize=9, color=RED)
    ax.set_xlim(-1.3, 3.2); ax.set_ylim(-3.8, 1.3)
    ax.set_aspect("equal"); ax.axis("off")

    ax = axes[1]
    vecs = {"猫": (2.6, 2.3), "犬": (2.9, 1.9), "数学": (-1.3, 2.6)}
    colors = {"猫": NAVY, "犬": NAVY, "数学": GRAY}
    for w, v in vecs.items():
        _arrow(ax, (0, 0), v, colors[w], None, lw=2.0)
        ax.text(v[0] + (0.12 if v[0] > 0 else -0.55), v[1] + 0.12, w, fontsize=10, color=colors[w])
    arc = np.linspace(np.arctan2(1.9, 2.9), np.arctan2(2.3, 2.6), 40)
    ax.plot(1.5 * np.cos(arc), 1.5 * np.sin(arc), color=RED, lw=1.2)
    ax.text(1.85, 1.35, r"小", fontsize=9, color=RED)
    arc2 = np.linspace(np.arctan2(2.3, 2.6), np.arctan2(2.6, -1.3), 40)
    ax.plot(1.05 * np.cos(arc2), 1.05 * np.sin(arc2), color=GRAY, lw=1.0, ls=":")
    ax.text(0.15, 1.35, r"大", fontsize=9, color=GRAY)
    ax.set_title("埋め込み（$d$ 次元、$d \\ll V$）", fontsize=10)
    ax.text(0.7, -0.75, "向きの違いが意味の違いを表す\n→ コサイン類似度で測れる",
            ha="center", fontsize=9, color=NAVY)
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-2.4, 4.0); ax.set_ylim(-1.5, 3.3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "ch2_embedding")


def fig_span():
    """Schematic: Ax lives on the plane spanned by the columns of A."""
    # screen directions for the two columns (a readable projection, not to scale)
    u = np.array([1.00, 0.16])      # c1
    v = np.array([0.34, 0.92])      # c2

    def P(a, b):
        return a * u + b * v

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    corners = [P(-0.9, -1.3), P(2.9, -1.3), P(2.9, 1.5), P(-0.9, 1.5)]
    ax.add_patch(plt.Polygon(corners, closed=True, facecolor="#DCE6F1",
                             edgecolor=NAVY, lw=1.1, alpha=0.8, zorder=0))

    def arrow(p, color, label, off=(0, 0), lw=2.2, ls="-"):
        ax.annotate("", xy=tuple(p), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0))
        if label:
            ax.text(p[0] + off[0], p[1] + off[1], label, color=color, fontsize=12)

    target = P(2, -1)
    # parallelogram construction: go 2 c1, then -1 c2
    ax.annotate("", xy=tuple(target), xytext=tuple(P(2, 0)),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5, ls="--"))
    ax.text(*(P(2, -0.5) + np.array([0.10, 0.04])), r"$-\boldsymbol{c}_2$",
            color=GREEN, fontsize=11)
    arrow(P(2, 0), GRAY, r"$2\boldsymbol{c}_1$", (0.02, 0.14), lw=1.5, ls="--")
    arrow(u, NAVY, r"$\boldsymbol{c}_1$", (-0.10, 0.16))
    arrow(v, GREEN, r"$\boldsymbol{c}_2$", (-0.34, 0.06))
    arrow(target, RED, None, lw=3.0)
    ax.text(target[0] + 0.10, target[1] - 0.06,
            r"$\boldsymbol{A}\boldsymbol{x} = 2\boldsymbol{c}_1 - \boldsymbol{c}_2$",
            color=RED, fontsize=12)

    ax.scatter(0, 0, s=24, color="k", zorder=6)
    ax.text(-0.16, -0.22, r"$\boldsymbol{0}$", fontsize=11)
    ax.text(0.62, 1.18, r"$\boldsymbol{c}_1,\ \boldsymbol{c}_2$ が張る平面",
            color=NAVY, fontsize=11)
    ax.set_title(r"$\boldsymbol{A}\boldsymbol{x}$ は列ベクトルの張る平面の上にしか現れない",
                 fontsize=11)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlim(-1.3, 3.6); ax.set_ylim(-1.5, 1.9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "ch3_span")


def fig_independence():
    """Linearly independent columns span a plane; dependent ones only a line."""
    u = np.array([1.00, 0.16])
    v = np.array([0.34, 0.92])

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))

    def arrow(ax, p, color, label, off=(0, 0), lw=2.4, ls="-"):
        ax.annotate("", xy=tuple(p), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0))
        if label:
            ax.text(p[0] + off[0], p[1] + off[1], label, color=color, fontsize=12)

    # --- (a) independent: a plane
    ax = axes[0]
    corners = [(-0.9, -1.1), (2.5, -1.1), (2.5, 1.4), (-0.9, 1.4)]
    ax.add_patch(plt.Polygon([a * u + b * v for a, b in corners], closed=True,
                             facecolor="#DCE6F1", edgecolor=NAVY, lw=1.1, alpha=0.8, zorder=0))
    arrow(ax, u, NAVY, r"$\boldsymbol{c}_1$", (-0.06, 0.16))
    arrow(ax, v, GREEN, r"$\boldsymbol{c}_2$", (-0.34, 0.06))
    ax.text(0.30, 1.16, "張られるのは\n平面（2次元）", color=NAVY, fontsize=10)
    ax.set_title("線形独立：どちらも他方のスカラー倍でない", fontsize=10)
    ax.set_xlim(-1.3, 3.2); ax.set_ylim(-1.3, 1.9)

    # --- (b) dependent: only a line
    ax = axes[1]
    d = np.array([1.00, 0.34])
    ax.plot([-1.5 * d[0], 3.1 * d[0]], [-1.5 * d[1], 3.1 * d[1]],
            color=NAVY, lw=8, alpha=0.22, solid_capstyle="round", zorder=0)
    arrow(ax, 2.1 * d, GREEN, r"$\boldsymbol{c}_2 = 2\boldsymbol{c}_1$", (0.08, -0.22), lw=2.4)
    arrow(ax, 1.05 * d, NAVY, r"$\boldsymbol{c}_1$", (-0.10, 0.20))
    ax.text(-1.25, 1.12, "張られるのは\n直線（1次元）", color=NAVY, fontsize=10)
    ax.set_title("線形従属：一方が他方のスカラー倍", fontsize=10)
    ax.set_xlim(-1.7, 3.6); ax.set_ylim(-1.3, 1.9)

    for ax in axes:
        ax.scatter(0, 0, s=22, color="k", zorder=6)
        ax.text(-0.16, -0.26, r"$\boldsymbol{0}$", fontsize=11)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, "ch3_independence")


def fig_linearmap():
    """A linear map sends grids to grids and parallelograms to parallelograms."""
    A = np.array([[1.05, 0.55], [0.30, 0.95]])
    x = np.array([1.5, 0.35])
    y = np.array([0.45, 1.35])

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9))

    def draw(ax, M, title, lab, offs, xlim, ylim):
        # a generous grid of the domain, pushed through M
        g0, g1 = -1.2, 4.0
        for t in np.arange(g0, g1 + 0.01, 0.5):
            for a, b in (((t, g0), (t, g1)), ((g0, t), (g1, t))):
                p0, p1 = M @ np.array(a), M @ np.array(b)
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=GRAY, lw=0.6, alpha=0.5, zorder=0)
        o = np.zeros(2)
        px, py, ps = M @ x, M @ y, M @ (x + y)
        ax.add_patch(plt.Polygon([o, px, ps, py], closed=True,
                                 facecolor="#CFDDEE", edgecolor="none", alpha=0.85, zorder=1))
        for p0, p1 in ((px, ps), (py, ps)):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=GRAY, ls=":", lw=1.1, zorder=2)
        for v, c, t, off in ((px, NAVY, lab[0], offs[0]),
                             (py, GREEN, lab[1], offs[1]),
                             (ps, RED, lab[2], offs[2])):
            ax.annotate("", xy=tuple(v), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, shrinkA=0, shrinkB=0))
            ax.text(v[0] + off[0], v[1] + off[1], t, color=c, fontsize=12, zorder=5)
        ax.scatter(0, 0, s=22, color="k", zorder=6)
        ax.text(-0.20, -0.34, r"$\boldsymbol{0}$", fontsize=11, zorder=6)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)

    draw(axes[0], np.eye(2), r"定義域 $\mathbb{R}^n$",
         [r"$\boldsymbol{x}$", r"$\boldsymbol{y}$", r"$\boldsymbol{x}+\boldsymbol{y}$"],
         [(0.08, -0.26), (-0.34, 0.10), (0.08, 0.10)], (-0.8, 3.2), (-0.8, 2.9))
    draw(axes[1], A, r"値域 $\mathbb{R}^m$（$f_{\boldsymbol{A}}$ による像）",
         [r"$\boldsymbol{A}\boldsymbol{x}$", r"$\boldsymbol{A}\boldsymbol{y}$",
          r"$\boldsymbol{A}(\boldsymbol{x}+\boldsymbol{y})$"],
         [(0.10, -0.28), (-0.52, 0.14), (-1.05, 0.26)], (-0.8, 3.2), (-0.8, 2.9))

    fig.text(0.498, 0.50, r"$f_{\boldsymbol{A}}$", ha="center", fontsize=15, color=INK_T)
    fig.text(0.498, 0.42, r"$\longrightarrow$", ha="center", fontsize=22, color=INK_T)
    save(fig, "ch3_linearmap")


def fig_matmul():
    """(AB)_ij is the inner product of row i of A and column j of B."""
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    cw, ch = 0.5, 0.5          # cell size
    m, n, p = 3, 4, 3          # A is m x n, B is n x p, AB is m x p
    hi_i, hi_j = 1, 2          # the highlighted row / column (0-based)

    def grid(x0, y0, rows, cols, label, shade=None):
        for r in range(rows):
            for c in range(cols):
                fc = "#FFFFFF"
                if shade == "row" and r == hi_i:
                    fc = "#FDF3D0"
                if shade == "col" and c == hi_j:
                    fc = "#E3F0E3"
                if shade == "cell" and r == hi_i and c == hi_j:
                    fc = "#F7D6D2"
                ax.add_patch(plt.Rectangle((x0 + c * cw, y0 - (r + 1) * ch), cw, ch,
                                           facecolor=fc, edgecolor=GRAY, lw=0.8))
        ax.text(x0 + cols * cw / 2, y0 + 0.16, label, ha="center", fontsize=13)
        return x0 + cols * cw

    xa = 0.2
    xa_end = grid(xa, 2.0, m, n, r"$\boldsymbol{A}$  ($m \times n$)", shade="row")
    ax.text(xa_end + 0.18, 2.0 - (m * ch) / 2, r"$\times$", fontsize=16, va="center")
    xb = xa_end + 0.45
    xb_end = grid(xb, 2.0, n, p, r"$\boldsymbol{B}$  ($n \times p$)", shade="col")
    ax.text(xb_end + 0.18, 2.0 - (m * ch) / 2, r"$=$", fontsize=16, va="center")
    xc = xb_end + 0.45
    xc_end = grid(xc, 2.0, m, p, r"$\boldsymbol{A}\boldsymbol{B}$  ($m \times p$)", shade="cell")

    # annotate the highlighted row, column and the resulting entry
    ax.annotate("", xy=(xc + (hi_j + 0.5) * cw, 2.0 - (hi_i + 0.5) * ch),
                xytext=(xa + n * cw * 0.5, 2.0 - (hi_i + 0.5) * ch),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4,
                                connectionstyle="arc3,rad=-0.28"))
    ax.text(xa - 0.06, 2.0 - (hi_i + 0.5) * ch, r"第 $i$ 行", ha="right", va="center",
            fontsize=11, color="#B8860B")
    ax.text(xb + (hi_j + 0.5) * cw, 2.0 - n * ch - 0.30, r"第 $j$ 列", ha="center",
            fontsize=11, color=GREEN)
    ax.text(xc_end + 0.12, 2.0 - (hi_i + 0.5) * ch, r"$(\boldsymbol{A}\boldsymbol{B})_{ij}$",
            va="center", fontsize=12, color=RED)

    ax.text((xa + xc_end) / 2, -0.82,
            r"$(\boldsymbol{A}\boldsymbol{B})_{ij} = \sum_{k=1}^{n} a_{ik} b_{kj}$"
            "　（第 $i$ 行と第 $j$ 列の内積）",
            ha="center", fontsize=12)
    ax.set_xlim(-0.6, xc_end + 1.2); ax.set_ylim(-1.15, 2.5)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch3_matmul")


# ---------------------------------------------------------------- chapter 3
def fig_colspace_sweep():
    """Varying w moves yhat only inside Col(X): a low-dimensional slice of R^N."""
    fig, ax = plt.subplots(figsize=(5.8, 3.9))

    # the ambient space R^N
    ax.add_patch(plt.Rectangle((-3.2, -2.0), 7.4, 4.9, facecolor="#FAFAF6",
                               edgecolor=GRAY, lw=1.0, ls="--", zorder=0))
    ax.text(-3.05, 2.60, r"$\mathbb{R}^{N}$（$N$ 次元、$N \gg d$）", color=GRAY, fontsize=10)

    # the column space, drawn as a plane
    P = np.array([[-2.5, -1.15], [2.6, -1.55], [3.4, 0.75], [-1.7, 1.15]])
    ax.add_patch(plt.Polygon(P, closed=True, facecolor="#DCE6F1", edgecolor=NAVY,
                             lw=1.2, alpha=0.9, zorder=1))
    ax.text(-0.80, -1.24, "列ベクトルが張る空間", color=NAVY, fontsize=11, zorder=5)

    u = np.array([1.08, -0.12])     # screen direction of c_0
    v = np.array([0.42, 0.62])      # screen direction of c_1

    def arrow(p, color, lw=2.2, ls="-"):
        ax.annotate("", xy=tuple(p), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0))

    arrow(u, NAVY); ax.text(u[0] + 0.06, u[1] + 0.10, r"$\boldsymbol{c}_0$", color=NAVY, fontsize=12)
    arrow(v, GREEN); ax.text(v[0] - 0.46, v[1] + 0.04, r"$\boldsymbol{c}_1$", color=GREEN, fontsize=12)

    # a few predictions for different w, all on the plane
    for (a, b), lab, off in (((1.9, -0.8), r"$\boldsymbol{X}\boldsymbol{w}^{(1)}$", (0.12, -0.32)),
                             ((0.7, 1.2), r"$\boldsymbol{X}\boldsymbol{w}^{(2)}$", (-0.20, 0.22)),
                             ((-1.5, 0.5), r"$\boldsymbol{X}\boldsymbol{w}^{(3)}$", (-0.62, 0.24))):
        p = a * u + b * v
        arrow(p, RED, lw=1.6, ls=":")
        ax.scatter(*p, s=48, color=RED, zorder=6)
        ax.text(p[0] + off[0], p[1] + off[1], lab, color=RED, fontsize=10, zorder=6)

    ax.scatter(0, 0, s=24, color="k", zorder=7)
    ax.text(-0.18, -0.34, r"$\boldsymbol{0}$", fontsize=11, zorder=7)
    ax.text(-3.05, -1.80,
            r"$\hat{\boldsymbol{y}} = \boldsymbol{X}\boldsymbol{w} = w_0\boldsymbol{c}_0 + w_1\boldsymbol{c}_1$", fontsize=11)
    ax.set_title(r"$\boldsymbol{w}$ をどう選んでも $\hat{\boldsymbol{y}}$ は列ベクトルが張る空間から出られない",
                 fontsize=11)
    ax.set_xlim(-3.5, 4.6); ax.set_ylim(-2.3, 3.1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "ch3_colspace_sweep")


def fig_colspace():
    """y outside the column space; least squares = orthogonal projection."""
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    # plane drawn as a parallelogram (schematic 3D)
    P = np.array([[-2.1, -0.75], [2.1, -1.35], [3.0, 0.75], [-1.2, 1.35]])
    ax.add_patch(plt.Polygon(P, closed=True, facecolor="#DCE6F1", edgecolor=NAVY, lw=1.2, alpha=0.85))
    ax.text(2.25, -1.15, r"$\mathrm{Col}(\boldsymbol{X})$", color=NAVY, fontsize=11)
    o = np.array([0.0, 0.0])
    yhat = np.array([1.25, 0.12])
    y = yhat + np.array([0.28, 2.05])
    _arrow(ax, o, y, RED, r"$\boldsymbol{y}$", label_offset=(0.1, 0.05))
    _arrow(ax, o, yhat, NAVY, r"$\hat{\boldsymbol{y}}=\boldsymbol{X}\boldsymbol{w}^*$", label_offset=(-0.35, -0.55))
    ax.annotate("", xy=y, xytext=yhat,
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.8))
    ax.text(yhat[0] + 0.2, (y[1] + yhat[1]) / 2, r"$\boldsymbol{y}-\hat{\boldsymbol{y}}$" + "\n（誤差）",
            color=GREEN, fontsize=9)
    # right-angle marker
    d1 = (P[1] - P[0]); d1 = d1 / np.linalg.norm(d1) * 0.26
    d2 = (y - yhat); d2 = d2 / np.linalg.norm(d2) * 0.26
    ax.plot([yhat[0] + d1[0], yhat[0] + d1[0] + d2[0], yhat[0] + d2[0]],
            [yhat[1] + d1[1], yhat[1] + d1[1] + d2[1], yhat[1] + d2[1]], color="k", lw=0.9)
    ax.scatter(*o, s=18, color="k", zorder=6)
    ax.text(-0.3, -0.28, r"$\boldsymbol{0}$", fontsize=9)
    ax.set_title(r"最小二乗法＝$\boldsymbol{y}$ の列空間への正射影", fontsize=10)
    ax.set_xlim(-2.6, 4.0); ax.set_ylim(-1.8, 2.9)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "ch3_colspace")


def fig_flat_valley():
    """L_D has an almost flat valley along v, so noise slides the optimum far."""
    Xs = np.array([[22., 1.], [38., 2.], [61., 3.], [79., 4.]])   # columns c1, c2
    w_true = np.array([0.25, 5.0])
    y = Xs @ w_true
    G = Xs.T @ Xs

    w1 = np.linspace(-0.35, 1.05, 500)
    w2 = np.linspace(-7.0, 17.0, 500)
    W1, W2 = np.meshgrid(w1, w2)
    L = np.zeros_like(W1)
    for k in range(4):
        L += (y[k] - Xs[k, 0] * W1 - Xs[k, 1] * W2) ** 2
    L /= 4.0

    fill = [0.0, 0.2, 1.0, 5.0, 25.0, 120.0, 600.0, L.max()]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))

    def backdrop(ax):
        ax.contourf(W1, W2, L, levels=fill, cmap="Blues", alpha=0.55)
        ax.contour(W1, W2, L, levels=fill[1:-1], colors="white", linewidths=0.7)
        ax.set_xlabel(r"$w_1$（広さの係数）", fontsize=15)
        ax.set_ylabel(r"$w_2$（部屋数の係数）", fontsize=15)
        ax.set_xlim(w1[0], w1[-1]); ax.set_ylim(w2[0], w2[-1])
        ax.grid(False)

    # ---- left: the valley itself
    ax = axes[0]
    backdrop(ax)
    t = np.linspace(-0.9, 0.9, 2)
    ax.plot(w_true[0] + t, w_true[1] - 20 * t, ls="--", color=RED, lw=1.4, zorder=3)
    ax.text(0.60, -3.1, r"谷の底（$\boldsymbol{v}$ の方向）", color=RED, fontsize=14.2)

    ax.scatter(*w_true, marker="*", s=180, color="k", zorder=6)
    ax.text(w_true[0] - 0.19, w_true[1] - 0.3, r"$\boldsymbol{w}^*$", fontsize=16.5, zorder=6)
    for w, lab, off in (((0.5, 0.0), r"$\boldsymbol{w}^{(\mathrm{A})}$", (0.05, 0.6)),
                        ((0.0, 10.0), r"$\boldsymbol{w}^{(\mathrm{B})}$", (0.05, 0.6))):
        ax.scatter(*w, s=60, color=GREEN, zorder=6)
        ax.text(w[0] + off[0], w[1] + off[1], lab, color=GREEN, fontsize=15.8, zorder=6)

    ax.annotate("", xy=(0.66, 11.0), xytext=(0.28, 5.4),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.7))
    ax.text(0.47, 12.2, "この向きには\n急に増える", color="#333333", fontsize=14.2)
    ax.text(0.03, 0.03, "色が濃いほど $L_D$ が大きい", transform=ax.transAxes,
            fontsize=12.8, color="#333333")
    ax.set_title(r"$L_D$ の谷は $\boldsymbol{v}$ の方向に極端に細長い", fontsize=16.5)

    # ---- right: noise slides the optimum along the valley
    ax = axes[1]
    backdrop(ax)
    rng = np.random.default_rng(3)
    found = []
    while len(found) < 2:
        d = rng.normal(0.0, 0.3, 4)
        ws = np.linalg.solve(G, Xs.T @ (y + d))
        if w1[0] + 0.12 < ws[0] < w1[-1] - 0.12 and w2[0] + 1.5 < ws[1] < w2[-1] - 1.5:
            found.append(ws)
    (a, b) = found
    t2 = np.linspace(-0.9, 0.9, 2)
    ax.plot(w_true[0] + t2, w_true[1] - 20 * t2, ls="--", color=RED, lw=1.0,
            alpha=0.45, zorder=2)
    ax.annotate("", xy=tuple(b), xytext=tuple(a),
                arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.6))
    ax.scatter(*a, marker="X", s=100, color=RED, zorder=6)
    ax.text(a[0] - 0.05, a[1] - 1.9, f"データ1：$({a[0]:.2f},\\ {a[1]:.1f})$",
            color=RED, fontsize=13.5, ha="right", zorder=6)
    ax.scatter(*b, marker="X", s=100, color=RED, zorder=6)
    ax.text(b[0] + 0.05, b[1] + 1.1, f"データ2：$({b[0]:.2f},\\ {b[1]:.1f})$",
            color=RED, fontsize=13.5, ha="left", zorder=6)
    ax.set_title("家賃に $0.3$ 万円程度の誤差を加えただけで\n最適解が谷に沿って滑る", fontsize=16.5)

    save(fig, "ch3_flat_valley")


def fig_eigen():
    """Eigenvectors keep their direction; the eigenvalue is the stretch factor."""
    A = np.array([[3.0, 1.0], [1.0, 3.0]])          # eigenvalues 4 and 2
    v1 = np.array([1.0, 1.0]) / np.sqrt(2)          # lambda = 4
    v2 = np.array([1.0, -1.0]) / np.sqrt(2)         # lambda = 2

    # drawn at final print size (text width is about 6.3 in)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3))

    def frame(ax, lim):
        ax.axhline(0, color=GRAY, lw=0.7); ax.axvline(0, color=GRAY, lw=0.7)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
        ax.set_xticks([]); ax.set_yticks([])

    def arrow(ax, p, color, lw=1.8, ls="-"):
        ax.annotate("", xy=tuple(p), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0))

    # ---- left: eigen directions vs a general direction
    ax = axes[0]
    frame(ax, 3.7)
    for v, col in ((v1, RED), (v2, GREEN)):
        ax.plot([-3.5 * v[0], 3.5 * v[0]], [-3.5 * v[1], 3.5 * v[1]],
                ls=":", color=col, lw=0.8, alpha=0.7)
        arrow(ax, A @ v, col, lw=2.0)
        arrow(ax, v, col, lw=1.1)
        ax.scatter(*v, s=12, color=col, zorder=5)
    ax.text(0.92, 0.42, r"$\boldsymbol{v}_1$", color=RED, fontsize=9)
    ax.text(0.95, 2.95, r"$\boldsymbol{A}\boldsymbol{v}_1 = 4\boldsymbol{v}_1$",
            color=RED, fontsize=9)
    ax.text(0.14, -1.05, r"$\boldsymbol{v}_2$", color=GREEN, fontsize=9)
    ax.text(0.55, -2.25, r"$\boldsymbol{A}\boldsymbol{v}_2 = 2\boldsymbol{v}_2$",
            color=GREEN, fontsize=9)

    x = np.array([1.0, 0.0])
    arrow(ax, x, NAVY, lw=1.1)
    arrow(ax, A @ x, NAVY, lw=2.0)
    ax.text(0.70, -0.45, r"$\boldsymbol{x}$", color=NAVY, fontsize=9)
    ax.text(2.45, 1.25, r"$\boldsymbol{A}\boldsymbol{x}$", color=NAVY, fontsize=9)
    ax.text(0.02, 0.03, "固有ベクトル（赤・緑）は向きが変わらない\nそれ以外（紺）は向きも変わる",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.set_title("固有ベクトル＝向きの変わらない方向", fontsize=9)

    # ---- right: unit circle -> ellipse with axes along the eigenvectors
    ax = axes[1]
    frame(ax, 4.7)
    th = np.linspace(0, 2 * np.pi, 400)
    C = np.vstack([np.cos(th), np.sin(th)])
    E = A @ C
    ax.plot(C[0], C[1], color=GRAY, lw=1.0, ls="--")
    ax.plot(E[0], E[1], color=NAVY, lw=1.4)
    arrow(ax, 4 * v1, RED, lw=1.9)
    arrow(ax, 2 * v2, GREEN, lw=1.9)
    ax.text(1.35, 3.25, r"$\lambda_1 = 4$ 倍", color=RED, fontsize=9)
    ax.text(1.55, -2.15, r"$\lambda_2 = 2$ 倍", color=GREEN, fontsize=9)
    ax.text(-1.55, 1.05, "単位円", color=GRAY, fontsize=8)
    ax.text(0.03, 0.92, "像は楕円", transform=ax.transAxes, color=NAVY, fontsize=8.5)
    ax.text(0.02, 0.03, "楕円の軸の向きが固有ベクトル、\n軸の長さの比が固有値の比",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.set_title("固有値＝その方向の拡大率", fontsize=9)

    save(fig, "ch3_eigen")


def fig_eigen_ml():
    """Three places where eigenvalues show up in machine learning."""
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5))

    # ---- 1. PCA: the principal axes are eigenvectors of the covariance
    ax = axes[0]
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (220, 2)) * np.array([1.5, 0.42])
    th = np.deg2rad(32.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    P = base @ R.T
    ax.scatter(P[:, 0], P[:, 1], s=3.5, color=NAVY, alpha=0.40)
    e1 = R @ np.array([1.0, 0.0])
    e2 = R @ np.array([0.0, 1.0])
    for v, L, col in ((e1, 2.7, RED), (e2, 0.95, GREEN)):
        ax.annotate("", xy=tuple(L * v), xytext=tuple(-L * v),
                    arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.6))
    ax.text(-0.10, -2.35, r"第1主成分（$\lambda_{\max}$）", color=RED, fontsize=7)
    ax.text(-3.80, 2.05, r"第2主成分（$\lambda_{\min}$）", color=GREEN, fontsize=7)
    ax.set_xlim(-3.9, 3.9); ax.set_ylim(-2.7, 2.7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(alpha=0.25)
    ax.set_title("主成分分析\n分散最大＝$\\lambda_{\\max}$ の固有ベクトル", fontsize=7.5)

    # ---- 2. gradient descent zigzags when the eigenvalues differ a lot
    ax = axes[1]
    lam = np.array([1.0, 9.0])
    g1, g2 = np.meshgrid(np.linspace(-5.4, 5.4, 300), np.linspace(-2.7, 2.7, 300))
    F = 0.5 * (lam[0] * g1 ** 2 + lam[1] * g2 ** 2)
    ax.contour(g1, g2, F, levels=[0.4, 1.5, 4.0, 8.0, 14.0], colors=NAVY,
               linewidths=0.6, alpha=0.55)
    w = np.array([4.6, 1.7]); path = [w.copy()]
    alpha = 2.0 / (lam[0] + lam[1])
    for _ in range(15):
        w = w - alpha * (lam * w)
        path.append(w.copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "-o", color=RED, lw=1.0, ms=2.2, zorder=4)
    ax.scatter(*path[0], s=22, color=RED, zorder=5)
    ax.text(path[0, 0] - 0.2, path[0, 1] + 0.30, "スタート", color=RED,
            fontsize=7, ha="right")
    ax.scatter(0, 0, marker="*", s=70, color="k", zorder=6)
    ax.text(-0.35, 0.25, "最小点", fontsize=7, ha="right")
    ax.text(0.02, 0.03, r"固有値の比 $\lambda_{\max}/\lambda_{\min}$ が" + "\n大きいほどジグザグして遅い",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.set_xlim(-5.4, 5.4); ax.set_ylim(-2.7, 2.7)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("勾配降下法の収束（第5回）\n曲がり具合＝ヘッセ行列の固有値", fontsize=7.5)

    # ---- 3. the smallest eigenvalue controls how flat the valley is
    ax = axes[2]
    t = np.linspace(0, 2 * np.pi, 400)
    # level set { w : w^T (X^T X) w = const }; semi-axis = 1/sqrt(lambda)
    ax.plot(0.95 * np.cos(t), 0.80 * np.sin(t), color=GREEN, lw=1.4)
    ax.plot(0.30 * np.cos(t), 2.30 * np.sin(t), color=RED, lw=1.4)
    ax.text(-3.30, 1.45, r"$\lambda_{\min}$ が大きい" + "\n（丸い＝安定）",
            color=GREEN, fontsize=7)
    ax.text(0.45, 1.75, r"$\lambda_{\min} \approx 0$" + "\n（細長い＝不安定）",
            color=RED, fontsize=7)
    ax.text(0.02, 0.03, r"細長い向き＝$L_D$ がほとんど" + "\n増えない向き（図18 の平らな谷）",
            transform=ax.transAxes, fontsize=7, color="#333333")
    ax.axhline(0, color=GRAY, lw=0.7); ax.axvline(0, color=GRAY, lw=0.7)
    ax.set_xlim(-3.4, 3.4); ax.set_ylim(-2.7, 2.7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(alpha=0.2)
    ax.set_title("数値的安定性\n" + r"$\boldsymbol{X}^\top\boldsymbol{X}$ の等高線の形", fontsize=7.5)

    save(fig, "ch3_eigen_ml")

# ---------------------------------------------------------------- chapter 4
def fig_param_to_distance():
    """The same choice seen twice: pick a w on the left, land on a point on the right."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0),
                             gridspec_kw={"width_ratios": [1.0, 1.45]})
    cols = [NAVY, GREEN, "#B5651D"]
    labs = [r"$\boldsymbol{w}^{(1)}$", r"$\boldsymbol{w}^{(2)}$", r"$\boldsymbol{w}^{(3)}$"]

    # ---- left: the parameter space, nothing special about any point
    ax = axes[0]
    ax.add_patch(plt.Rectangle((-1.5, -1.3), 3.0, 2.6, facecolor="#FAFAF6",
                               edgecolor=GRAY, lw=1.0, ls="--"))
    ax.text(-1.42, 1.10, r"$\mathbb{R}^{d+1}$（パラメータの空間）", color=GRAY, fontsize=8)
    W = [(-0.75, 0.52), (0.62, 0.70), (0.18, -0.72)]
    for (x, y), c, lab in zip(W, cols, labs):
        ax.scatter(x, y, s=48, color=c, zorder=5)
        ax.text(x + 0.10, y + 0.16, lab, color=c, fontsize=9)
    ax.text(0.0, -1.62, "どの $\\boldsymbol{w}$ を選ぶか", ha="center", fontsize=9, color=INK_T)
    ax.set_xlim(-1.8, 1.8); ax.set_ylim(-2.0, 1.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # ---- right: the output space, where the choice becomes a distance
    ax = axes[1]
    P = np.array([[-2.0, -0.95], [2.0, -1.45], [2.8, 0.45], [-1.2, 0.95]])
    ax.add_patch(plt.Polygon(P, closed=True, facecolor="#DCE6F1", edgecolor=NAVY,
                             lw=1.0, alpha=0.85, zorder=1))
    ax.text(1.42, -1.14, r"$\mathrm{Col}(\boldsymbol{X})$", color=NAVY, fontsize=8.5)
    ax.text(-2.5, 1.95, r"$\mathbb{R}^{N}$（予測の空間）", color=GRAY, fontsize=8)

    y = np.array([0.55, 1.75])
    V = [np.array([-1.05, -0.28]), np.array([1.35, -0.42]), np.array([0.30, -0.02])]
    for v, c in zip(V, cols):
        ax.plot([v[0], y[0]], [v[1], y[1]], color=c, lw=1.1, ls=":", zorder=3)
        ax.scatter(*v, s=48, color=c, zorder=5)
    ax.text(V[0][0] - 0.52, V[0][1] - 0.46, r"$\boldsymbol{X}\boldsymbol{w}^{(1)}$",
            color=cols[0], fontsize=9)
    ax.text(V[1][0] + 0.12, V[1][1] - 0.38, r"$\boldsymbol{X}\boldsymbol{w}^{(2)}$",
            color=cols[1], fontsize=9)
    ax.text(V[2][0] - 0.30, V[2][1] - 0.52, r"$\boldsymbol{X}\boldsymbol{w}^{(3)}$",
            color=cols[2], fontsize=9)
    ax.scatter(*y, s=60, color=RED, zorder=6)
    ax.text(y[0] + 0.16, y[1] - 0.05, r"$\boldsymbol{y}$", color=RED, fontsize=11)
    ax.text(0.5, -1.98, "どれが $\\boldsymbol{y}$ に最も近いか", ha="center", fontsize=9, color=INK_T)
    ax.set_xlim(-2.6, 3.2); ax.set_ylim(-2.35, 2.25)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # the map between the two pictures
    fig.subplots_adjust(wspace=0.08)
    from matplotlib.patches import FancyArrowPatch
    fig.add_artist(FancyArrowPatch((0.368, 0.50), (0.447, 0.50),
                                   transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=18, lw=1.7, color=INK_T))
    fig.text(0.408, 0.565, r"$\boldsymbol{X}\boldsymbol{w}$", fontsize=11,
             ha="center", va="bottom", color=INK_T)
    save(fig, "ch4_rewrite")


def fig_ls_projection():
    """Least squares as a projection, and the Pythagorean reason it is optimal."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0))

    P = np.array([[-2.1, -0.75], [2.1, -1.35], [3.0, 0.75], [-1.2, 1.35]])
    o = np.array([0.0, 0.0])
    yh = np.array([1.25, 0.12])                 # the projection, inside the plane
    y = yh + np.array([0.28, 2.05])             # the target, above the plane
    xw = np.array([-0.55, 0.62])                # another point of the plane

    def panel(ax, title):
        ax.add_patch(plt.Polygon(P, closed=True, facecolor="#DCE6F1",
                                 edgecolor=NAVY, lw=1.0, alpha=0.85, zorder=1))
        ax.text(2.1, -1.18, r"$\mathrm{Col}(\boldsymbol{X})$", color=NAVY, fontsize=8.5)
        ax.scatter(*o, s=14, color="k", zorder=6)
        ax.text(-0.34, -0.30, r"$\boldsymbol{0}$", fontsize=8.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-2.6, 4.0); ax.set_ylim(-2.0, 2.9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)

    def right_angle(ax, corner, p_in_plane, p_up, size=0.26):
        d1 = p_in_plane - corner; d1 = d1 / np.linalg.norm(d1) * size
        d2 = p_up - corner; d2 = d2 / np.linalg.norm(d2) * size
        ax.plot([corner[0] + d1[0], corner[0] + d1[0] + d2[0], corner[0] + d2[0]],
                [corner[1] + d1[1], corner[1] + d1[1] + d2[1], corner[1] + d2[1]],
                color="k", lw=0.9, zorder=7)

    # ---- left: the projection itself
    ax = axes[0]
    panel(ax, "誤差が列空間と直交する点が最良")
    ax.annotate("", xy=tuple(y), xytext=tuple(o),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.9))
    ax.annotate("", xy=tuple(yh), xytext=tuple(o),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.7))
    ax.annotate("", xy=tuple(y), xytext=tuple(yh),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.7))
    right_angle(ax, yh, o, y)
    ax.text(y[0] + 0.12, y[1] - 0.05, r"$\boldsymbol{y}$", color=RED, fontsize=10)
    ax.text(yh[0] - 0.30, yh[1] - 0.62,
            r"$\hat{\boldsymbol{y}} = \boldsymbol{X}\boldsymbol{w}^*$", color=NAVY, fontsize=9)
    ax.text(yh[0] + 0.22, (y[1] + yh[1]) / 2 - 0.1,
            r"$\boldsymbol{y}-\hat{\boldsymbol{y}}$", color=GREEN, fontsize=9)

    # ---- right: any other point of the plane gives a longer error
    ax = axes[1]
    panel(ax, "三平方の定理：他の点では必ず遠くなる")
    ax.plot([yh[0], y[0]], [yh[1], y[1]], color=GREEN, lw=1.7, zorder=4)
    ax.plot([xw[0], yh[0]], [xw[1], yh[1]], color=NAVY, lw=1.7, zorder=4)
    ax.plot([xw[0], y[0]], [xw[1], y[1]], color=RED, lw=1.9, zorder=4)
    right_angle(ax, yh, xw, y)
    for p, c in ((y, RED), (yh, GREEN), (xw, NAVY)):
        ax.scatter(*p, s=24, color=c, zorder=6)
    ax.text(y[0] + 0.12, y[1] - 0.05, r"$\boldsymbol{y}$", color=RED, fontsize=10)
    ax.text(yh[0] + 0.10, yh[1] - 0.48, r"$\hat{\boldsymbol{y}}$", color=GREEN, fontsize=10)
    ax.text(xw[0] - 0.92, xw[1] + 0.12, r"$\boldsymbol{X}\boldsymbol{w}$", color=NAVY, fontsize=10)
    ax.text(-2.5, -1.85,
            r"$\|\boldsymbol{y}-\boldsymbol{X}\boldsymbol{w}\|^2 = "
            r"\|\boldsymbol{y}-\hat{\boldsymbol{y}}\|^2 + "
            r"\|\hat{\boldsymbol{y}}-\boldsymbol{X}\boldsymbol{w}\|^2$", fontsize=8.5)

    save(fig, "ch4_projection")


def _toy():
    """The running example: D = {(1,3), (2,5), (3,6)}."""
    X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = np.array([3.0, 5.0, 6.0])
    return X, y


def fig_ls_gradient():
    """The loss surface of the running example and the point where the gradient is 0."""
    X, y = _toy()
    w0 = np.linspace(-1.0, 4.4, 320)
    w1 = np.linspace(-0.2, 3.2, 320)
    W0, W1 = np.meshgrid(w0, w1)
    L = np.zeros_like(W0)
    for k in range(3):
        L += (y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2
    L /= 3.0

    fig, ax = plt.subplots(figsize=(4.3, 3.2))
    cs = ax.contour(W0, W1, L, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0], colors=NAVY,
                    linewidths=0.8, alpha=0.7)
    ax.clabel(cs, fmt="%g", fontsize=6.5, inline=True)

    opt = np.array([5 / 3, 1.5])
    G = X.T @ X
    for p in (np.array([0.4, 2.6]), np.array([3.4, 0.5]), np.array([0.2, 0.6])):
        g = (2.0 / 3.0) * (G @ p - X.T @ y)
        g = g / np.linalg.norm(g) * 0.75
        ax.annotate("", xy=tuple(p - g), xytext=tuple(p),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
        ax.scatter(*p, s=16, color=RED, zorder=5)
    ax.scatter(*opt, marker="*", s=150, color="k", zorder=6)
    ax.text(opt[0] + 0.18, opt[1] + 0.30,
            r"$\boldsymbol{w}^* = (5/3,\; 3/2)^\top$", fontsize=8.5,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(0.03, 0.03, r"赤矢印：$-\nabla L_D$（最も速く減る向き）",
            transform=ax.transAxes, fontsize=8, color=RED)
    ax.set_xlabel(r"$w_0$", fontsize=9); ax.set_ylabel(r"$w_1$", fontsize=9)
    ax.set_title(r"$L_D$ の等高線と $\nabla L_D = \boldsymbol{0}$ の点", fontsize=9.5)
    ax.set_xlim(-1.0, 4.4); ax.set_ylim(-0.2, 3.2)
    ax.grid(alpha=0.25)
    save(fig, "ch4_gradient")


def fig_pseudoinverse():
    """Rank deficiency: a whole line of solutions, and the shortest one."""
    fig, ax = plt.subplots(figsize=(4.3, 3.3))
    t = np.linspace(-2.0, 2.0, 2)
    wp = np.array([0.6, 1.2])
    v = np.array([-2.0, 1.0]) / np.sqrt(5)          # direction of Xv = 0
    line = np.array([wp + s * v for s in (-3.2, 3.2)])
    ax.plot(line[:, 0], line[:, 1], color=NAVY, lw=1.8, zorder=3)
    ax.text(line[1][0] + 0.12, line[1][1] - 0.25, "解の集合", color=NAVY, fontsize=8.5)

    for r in (0.6, 1.0, 1.3416, 1.9):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=GRAY, lw=0.7,
                                ls=":", alpha=0.8, zorder=1))
    ax.annotate("", xy=tuple(wp), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax.scatter(*wp, s=46, color=RED, zorder=6)
    ax.text(wp[0] + 0.14, wp[1] + 0.06,
            r"$\boldsymbol{w}^+ = (0.6,\; 1.2)^\top$", color=RED, fontsize=8.5)
    for s in (-1.4, 1.4):
        p = wp + s * v
        ax.scatter(*p, s=24, color=NAVY, zorder=5)
        ax.annotate("", xy=tuple(p), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.9, ls=":"))
    n = wp / np.linalg.norm(wp)          # the shortest solution is perpendicular
    sz = 0.22                            # to the direction of the solution line
    c1, c2 = wp - v * sz, wp - n * sz
    ax.plot([c1[0], c1[0] - n[0] * sz, c2[0]], [c1[1], c1[1] - n[1] * sz, c2[1]],
            color="k", lw=0.9, zorder=7)
    ax.scatter(0, 0, s=22, color="k", zorder=6)
    ax.text(-0.33, -0.3, r"$\boldsymbol{0}$", fontsize=9)
    ax.text(0.03, 0.03, "どの点も予測は同じ\n原点に最も近いのが擬似逆行列の解",
            transform=ax.transAxes, fontsize=8, color="#333333")
    ax.set_xlabel(r"$w_1$", fontsize=9); ax.set_ylabel(r"$w_2$", fontsize=9)
    ax.set_title("ランク落ち：解は直線状に無数にある", fontsize=9.5)
    ax.set_xlim(-2.6, 3.4); ax.set_ylim(-1.2, 3.2)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    save(fig, "ch4_pseudoinverse")


def fig_gradient_concept():
    """Partial derivatives as slopes of slices, and the gradient as a vector normal to contours."""
    def f(a, b):
        return a ** 2 + 2 * b ** 2

    p = np.array([1.0, 0.5])                        # the point we look at; grad f = (2, 2)
    fig = plt.figure(figsize=(8.0, 3.6))

    # --- left: the surface, sliced along each axis through p
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    g = np.linspace(-1.6, 1.6, 60)
    A, B = np.meshgrid(g, g)
    ax.plot_surface(A, B, f(A, B), color="#C9D7EA", alpha=0.3, lw=0, antialiased=True)
    ax.plot_wireframe(A, B, f(A, B), rstride=6, cstride=6, color=NAVY, lw=0.25, alpha=0.25)
    # slices through p; lifted slightly so the surface does not hide them
    t = np.linspace(-1.6, 1.6, 80)
    ax.plot(t, np.full_like(t, p[1]), f(t, p[1]) + 0.04, color=NAVY, lw=2.2)     # w2 fixed
    ax.plot(np.full_like(t, p[0]), t, f(p[0], t) + 0.04, color=RED, lw=2.2)      # w1 fixed
    s = np.linspace(-0.8, 0.8, 2)
    z0 = f(*p) + 0.04
    ax.plot(p[0] + s, np.full_like(s, p[1]), z0 + 2 * s, color=NAVY, lw=1.6, ls="--")
    ax.plot(np.full_like(s, p[0]), p[1] + s, z0 + 2 * s, color=RED, lw=1.6, ls="--")
    ax.scatter(*p, z0, s=34, color="k", depthshade=False)
    ax.text2D(0.02, 0.93, r"青：$w_2 = 0.5$ で切った断面，傾き $\partial f/\partial w_1 = 2w_1 = 2$",
              transform=ax.transAxes, color=NAVY, fontsize=7.5)
    ax.text2D(0.02, 0.87, r"赤：$w_1 = 1$ で切った断面，傾き $\partial f/\partial w_2 = 4w_2 = 2$",
              transform=ax.transAxes, color=RED, fontsize=7.5)
    ax.set_xlabel(r"$w_1$", fontsize=8, labelpad=-4)
    ax.set_ylabel(r"$w_2$", fontsize=8, labelpad=-4)
    ax.set_zlabel(r"$f$", fontsize=8, labelpad=-6)
    ax.tick_params(labelsize=6, pad=-2)
    ax.set_zlim(0, 8)
    ax.view_init(elev=24, azim=-48)
    ax.set_title(r"偏微分 ＝ 軸に沿った断面の傾き", fontsize=9.5)

    # --- right: contours and the gradient vectors
    ax = fig.add_subplot(1, 2, 2)
    g = np.linspace(-1.8, 1.8, 300)
    A, B = np.meshgrid(g, g)
    cs = ax.contour(A, B, f(A, B), levels=[0.25, 0.75, 1.5, 2.5, 4.0, 6.0],
                    colors=NAVY, linewidths=0.8, alpha=0.7)
    ax.clabel(cs, fmt="%g", fontsize=6.5, inline=True)
    k = 0.2                                         # display scale of the arrows
    for q in (np.array([-1.2, 0.3]), np.array([0.5, -0.8]), np.array([-0.6, -0.5]),
              np.array([1.3, -0.3]), np.array([0.2, 0.9]), np.array([-0.3, 0.2])):
        grad = np.array([2 * q[0], 4 * q[1]])
        ax.annotate("", xy=tuple(q + k * grad), xytext=tuple(q),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.3))
        ax.scatter(*q, s=12, color=GRAY, zorder=5)
    grad = np.array([2.0, 2.0])
    ax.annotate("", xy=tuple(p + k * grad), xytext=tuple(p),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=2.0), zorder=7)
    ax.annotate("", xy=(p[0] + k * grad[0], p[1]), xytext=tuple(p),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.3, ls="--"), zorder=6)
    ax.annotate("", xy=(p[0] + k * grad[0], p[1] + k * grad[1]),
                xytext=(p[0] + k * grad[0], p[1]),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3, ls="--"), zorder=6)
    ax.scatter(*p, s=30, color="k", zorder=8)
    ax.text(p[0] + 0.05, p[1] - 0.32, r"$\boldsymbol{w} = (1,\; 0.5)^\top$", fontsize=8,
            ha="right", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(p[0] + 0.3, p[1] + 0.55, r"$\nabla f(\boldsymbol{w}) = (2,\; 2)^\top$",
            fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(p[0] + 0.14, p[1] - 0.05, r"$2$", color=NAVY, fontsize=8, va="top")
    ax.text(p[0] + k * grad[0] + 0.05, p[1] + 0.15, r"$2$", color=RED, fontsize=8)
    ax.text(0.03, 0.03, "矢印は等高線に直交し、等高線が密なほど長い",
            transform=ax.transAxes, fontsize=7.5, color="#333333")
    ax.set_xlabel(r"$w_1$", fontsize=9); ax.set_ylabel(r"$w_2$", fontsize=9)
    ax.set_title(r"勾配 $\nabla f$ ＝ 最も急に増える向き", fontsize=9.5)
    ax.set_xlim(-1.8, 2.2); ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    fig.suptitle(r"$f(w_1, w_2) = w_1^2 + 2w_2^2$", fontsize=10, y=1.0)
    save(fig, "ch4_gradient_concept")


def fig_definiteness():
    """Positive definite vs semi-definite: bowl/trough, the angle between v and Av, eigen-directions."""
    mats = [(np.diag([1.0, 2.0]), r"\boldsymbol{A}", "正定値"),
            (np.diag([1.0, 0.0]), r"\boldsymbol{B}", "半正定値")]
    fig = plt.figure(figsize=(9.6, 6.2))
    g = np.linspace(-1.5, 1.5, 70)
    V1, V2 = np.meshgrid(g, g)
    for r, (M, name, kind) in enumerate(mats):
        Q = M[0, 0] * V1 ** 2 + M[1, 1] * V2 ** 2
        form = (r"$v_1^2 + 2v_2^2$" if r == 0 else r"$v_1^2$")

        # --- column 1: the surface of the quadratic form
        ax = fig.add_subplot(2, 3, 3 * r + 1, projection="3d")
        ax.plot_surface(V1, V2, Q, color="#C9D7EA", alpha=0.45, lw=0, antialiased=True)
        ax.plot_wireframe(V1, V2, Q, rstride=7, cstride=7, color=NAVY, lw=0.3, alpha=0.5)
        if r == 1:                                   # the flat direction of the trough
            t = np.linspace(-1.5, 1.5, 2)
            ax.plot(np.zeros(2), t, np.zeros(2) + 0.02, color=RED, lw=2.2)
            ax.text2D(0.02, 0.88, r"赤：$v_2$ 方向に動いても値が変わらない",
                      transform=ax.transAxes, color=RED, fontsize=7.5)
        ax.set_xlabel(r"$v_1$", fontsize=8, labelpad=-5)
        ax.set_ylabel(r"$v_2$", fontsize=8, labelpad=-5)
        ax.tick_params(labelsize=6, pad=-2)
        ax.set_zlim(0, 4.5)
        ax.view_init(elev=24, azim=-55)
        ax.set_title(("お椀：" if r == 0 else "樋：") + r"$\boldsymbol{v}^\top " + name + r"\boldsymbol{v} = $" + form,
                     fontsize=9)

        # --- column 2: v and Mv never make an angle of 90 degrees or more
        ax = fig.add_subplot(2, 3, 3 * r + 2)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRAY, lw=0.8, ls=":"))
        for deg in (20, 55, 90):
            v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            Mv = M @ v
            ax.annotate("", xy=tuple(v), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
            if np.linalg.norm(Mv) > 1e-9:
                ax.annotate("", xy=tuple(Mv), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6, ls="--"))
            else:
                ax.scatter(0, 0, s=60, color=RED, zorder=6)
                ax.text(-2.2, -0.45, r"$\boldsymbol{v} = (0,1)^\top \mapsto " + name + r"\boldsymbol{v} = \boldsymbol{0}$",
                        color=RED, fontsize=8)
        ax.text(0.78, 0.5, r"$\boldsymbol{v}$", color=NAVY, fontsize=9)
        if r == 0:
            ax.text(0.15, 2.05, r"$\boldsymbol{A}\boldsymbol{v}$", color=RED, fontsize=9)
            ax.text(-2.3, -2.1, r"どの $\boldsymbol{v}$ も $\boldsymbol{A}\boldsymbol{v}$ となす角は $90^\circ$ 未満",
                    fontsize=7.5, color="#333333")
        else:
            ax.text(1.0, 0.1, r"$\boldsymbol{B}\boldsymbol{v}$", color=RED, fontsize=9)
            ax.text(-2.3, -2.1, r"$\boldsymbol{v} = (0,1)^\top$ はつぶされて $\boldsymbol{0}$ になる",
                    fontsize=7.5, color="#333333")
        ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
        ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.set_aspect("equal")
        ax.set_xlabel(r"$v_1$", fontsize=8); ax.set_ylabel(r"$v_2$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(r"$\boldsymbol{v}$（青）と $" + name + r"\boldsymbol{v}$（赤）のなす角", fontsize=9)

        # --- column 3: contours of the quadratic form and the eigen-directions
        ax = fig.add_subplot(2, 3, 3 * r + 3)
        cs = ax.contour(V1, V2, Q, levels=[0.25, 0.75, 1.5, 2.5], colors=NAVY,
                        linewidths=0.8, alpha=0.7)
        ax.clabel(cs, fmt="%g", fontsize=6.5, inline=True)
        for lam, e, col, off in ((M[0, 0], np.array([1.0, 0.0]), NAVY, (0.05, -0.3)),
                                 (M[1, 1], np.array([0.0, 1.0]), RED, (0.08, 0.0))):
            ax.annotate("", xy=tuple(e * 1.2), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8))
            ax.text(e[0] * 1.2 + off[0], e[1] * 1.2 + off[1],
                    r"$\lambda = %g$" % lam, color=col, fontsize=8.5)
        if r == 1:
            ax.text(-1.45, -1.35, r"固有値 $0$ の向き（赤）に沿って値が一定",
                    fontsize=7.5, color="#333333")
        else:
            ax.text(-1.45, -1.35, r"固有値がすべて正：等高線は閉じた楕円",
                    fontsize=7.5, color="#333333")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
        ax.set_xlabel(r"$v_1$", fontsize=8); ax.set_ylabel(r"$v_2$", fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.25)
        ax.set_title(r"等高線と固有ベクトル", fontsize=9)

        fig.text(0.005, 0.74 - 0.48 * r,
                 r"$" + name + r" = \mathrm{diag}(1,\, %d)$" % (2 - 2 * r)
                 + "\n" + kind, fontsize=9.5, ha="left", va="center",
                 color=(GREEN if r == 0 else RED), fontweight="bold")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.95, bottom=0.06, wspace=0.3, hspace=0.35)
    fig.savefig(OUT / "ch4_definiteness.pdf", bbox_inches="tight")
    fig.savefig(OUT / "ch4_definiteness.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("  figures/ch4_definiteness.pdf + .png")


# ---------------------------------------------------------------- chapter 5
def _gd(grad, w0, eta, steps):
    """Plain gradient descent; returns the iterates including w0."""
    w = np.array(w0, float); path = [w.copy()]
    for _ in range(steps):
        w = w - eta * grad(w); path.append(w.copy())
    return np.array(path)


def fig_gd_1d():
    """One variable: the learning rate decides between crawling, converging and blowing up."""
    f = lambda w: w ** 2
    g = lambda w: 2 * w
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    x = np.linspace(-2.6, 2.6, 300)
    for ax, eta, steps, title in zip(axes, (0.05, 0.3, 1.1), (12, 6, 4),
                                     (r"小さすぎる（$\eta=0.05$）：少しずつしか進まない",
                                      r"ちょうどよい（$\eta=0.3$）：素直に底へ",
                                      r"大きすぎる（$\eta=1.1$）：行き過ぎて発散")):
        ax.plot(x, f(x), color=NAVY, lw=1.4)
        p = _gd(g, [2.0], eta, steps)[:, 0]
        p = p[np.abs(p) < 2.6]
        ax.plot(p, f(p), "o-", color=RED, ms=4, lw=1.2, zorder=5)
        for k in range(min(3, len(p) - 1)):
            ax.annotate("", xy=(p[k + 1], f(p[k + 1])), xytext=(p[k], f(p[k])),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.0))
        ax.scatter([2.0], [4.0], s=40, color="k", zorder=6)
        ax.text(2.05, 4.4, r"$w^{(0)}$", fontsize=8.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(r"$w$", fontsize=9); ax.set_ylim(-0.4, 7.0); ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"$f(w) = w^2$", fontsize=9)
    save(fig, "ch5_gd_1d")


def fig_gd_path():
    """L_D of the running example: three learning rates, one of them past 2/lambda_max."""
    X, y = _toy(); N = 3
    A = (2.0 / N) * X.T @ X; b = (2.0 / N) * X.T @ y
    grad = lambda w: A @ w - b
    w0 = np.linspace(-1.0, 4.4, 320); w1 = np.linspace(-0.6, 3.6, 320)
    W0, W1 = np.meshgrid(w0, w1)
    L = np.zeros_like(W0)
    for k in range(3):
        L += (y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2
    L /= N
    opt = np.array([5 / 3, 1.5])
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.4))
    for ax, eta, steps, title in zip(axes, (0.05, 0.15, 0.2), (40, 40, 4),
                                     (r"$\eta = 0.05$：谷に沿ってゆっくり",
                                      r"$\eta = 0.15$：ジグザグしながら収束",
                                      r"$\eta = 0.2 > 2/\lambda_{\max}$：発散")):
        cs = ax.contour(W0, W1, L, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0, 15.0],
                        colors=NAVY, linewidths=0.7, alpha=0.6)
        p = _gd(grad, [0.0, 0.0], eta, steps)
        ax.plot(p[:, 0], p[:, 1], "-", color=RED, lw=1.0, alpha=0.8)
        ax.scatter(p[:, 0], p[:, 1], s=9, color=RED, zorder=5)
        ax.scatter(0, 0, s=36, color="k", zorder=6)
        ax.scatter(*opt, marker="*", s=130, color="k", zorder=6)
        ax.text(0.06, -0.38, r"$\boldsymbol{w}^{(0)}$", fontsize=8.5)
        ax.text(opt[0] + 0.15, opt[1] + 0.2, r"$\boldsymbol{w}^*$", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(w0[0], w0[-1]); ax.set_ylim(w1[0], w1[-1])
        ax.set_xlabel(r"$w_0$", fontsize=9); ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"$w_1$", fontsize=9)
    save(fig, "ch5_gd_path")


def fig_gd_ls_update():
    """Left: X^T r is 'one inner product per feature' (row j of X^T = column j of X).
    Right: the running example at w = (4.5, 0.2): residuals r_i = yhat_i - y_i,
    the two inner products, and the direction each w_j moves."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.5),
                                 gridspec_kw=dict(width_ratios=[1.15, 1.0]))
    # ---------------- left: block diagram
    cw, ch = 0.42, 0.42
    N, D = 5, 3                     # N samples, d+1 = 3 features
    hj = 1                          # highlighted feature j (0-based)
    y0 = 2.1

    def grid(x0, rows, cols, hl_row=None, hl_all=False, hl_cell=None):
        for r in range(rows):
            for c in range(cols):
                fc = "#FFFFFF"
                if hl_all:
                    fc = "#FDF3D0"
                if hl_row is not None and r == hl_row:
                    fc = "#E3F0E3"
                if hl_cell is not None and r == hl_cell:
                    fc = "#F7D6D2"
                ax.add_patch(plt.Rectangle((x0 + c * cw, y0 - (r + 1) * ch), cw, ch,
                                           facecolor=fc, edgecolor=GRAY, lw=0.8))
        return x0 + cols * cw

    xa = 0.3
    xa_end = grid(xa, D, N, hl_row=hj)
    ax.text((xa + xa_end) / 2, y0 + 0.12, r"$\boldsymbol{X}^\top$" "\n" r"$(d{+}1) \times N$",
            ha="center", va="bottom", fontsize=9.5, linespacing=1.3)
    ax.text(xa - 0.08, y0 - (hj + 0.5) * ch, r"第 $j$ 行 $= \boldsymbol{c}_j^\top$",
            ha="right", va="center", fontsize=9.5, color=GREEN)
    ax.text((xa + xa_end) / 2, y0 - D * ch - 0.22, r"（$\boldsymbol{X}$ の第 $j$ 列＝特徴 $j$ の値）",
            ha="center", fontsize=8.5, color=GREEN)
    xr = xa_end + 0.55
    ax.text((xa_end + xr) / 2, y0 - D * ch / 2, r"$\times$", ha="center", va="center", fontsize=14)
    xr_end = grid(xr, N, 1, hl_all=True)
    ax.text((xr + xr_end) / 2, y0 + 0.12, r"$\boldsymbol{r}$" "\n" r"$N \times 1$", ha="center", va="bottom",
            fontsize=9.5, linespacing=1.3)
    for i in range(N):
        ax.text(xr + cw / 2, y0 - (i + 0.5) * ch,
                r"$\vdots$" if i == N - 2 else r"$r_{%s}$" % ("N" if i == N - 1 else i + 1),
                ha="center", va="center", fontsize=8, color="#8A6D1A")
    ax.text((xr + xr_end) / 2, y0 - N * ch - 0.22,
            "残差 $\\boldsymbol{X}\\boldsymbol{w}-\\boldsymbol{y}$\n（観測 $i$ ごとに1つ）",
            ha="center", va="top", fontsize=8.5, color="#B8860B")
    xg = xr_end + 1.0
    ax.text((xr_end + xg) / 2, y0 - D * ch / 2, r"$=$", ha="center", va="center", fontsize=14)
    xg_end = grid(xg, D, 1, hl_cell=hj)
    ax.text((xg + xg_end) / 2, y0 + 0.12, r"$\boldsymbol{X}^\top\boldsymbol{r}$" "\n" r"$(d{+}1) \times 1$",
            ha="center", va="bottom", fontsize=9.5, linespacing=1.3)
    ax.text(xg_end + 0.1, y0 - (hj + 0.5) * ch,
            r"$(\boldsymbol{X}^\top\boldsymbol{r})_j = \boldsymbol{c}_j^\top\boldsymbol{r} = \sum_i x_{ij} r_i$",
            va="center", fontsize=9.5, color=RED)
    ax.text(xg_end + 0.1, y0 - (hj + 0.5) * ch - 0.42, "＝ 特徴 $j$ と残差の内積（特徴ごとに1つ）",
            va="center", fontsize=9, color=RED)
    ax.text((xa + xg_end + 1.0) / 2, y0 - N * ch - 1.6,
            r"$w_j \leftarrow w_j - \frac{2\eta}{N}\,(\boldsymbol{X}^\top\boldsymbol{r})_j$"
            "：内積が正なら $w_j$ を減らし、負なら増やす",
            ha="center", fontsize=9.5, color=INK_T)
    ax.set_xlim(-1.3, xg_end + 3.1); ax.set_ylim(y0 - N * ch - 1.9, y0 + 0.75)
    ax.set_aspect("equal"); ax.axis("off")

    # ---------------- right: the running example
    X, y = _toy()
    w = np.array([4.5, 0.2])
    yhat = X @ w
    r = yhat - y                                  # (1.7, -0.1, -0.9)
    g = X.T @ r                                   # (0.7, -1.2)
    eta = 0.15
    w_new = w - (2 * eta / 3) * g
    xs = np.linspace(0.5, 3.5, 2)
    bx.plot(xs, w[0] + w[1] * xs, color=NAVY, lw=1.6, label=r"現在の直線 $\boldsymbol{w}^{(t)} = (4.5,\,0.2)^\top$")
    bx.plot(xs, w_new[0] + w_new[1] * xs, color=NAVY, lw=1.2, ls="--",
            label=r"更新後 $\boldsymbol{w}^{(t+1)} = (%.2f,\,%.2f)^\top$" % tuple(w_new))
    bx.scatter(X[:, 1], y, s=40, color="k", zorder=5, label="データ $(x_i, y_i)$")
    bx.scatter(X[:, 1], yhat, s=22, color=NAVY, zorder=5)
    for i in range(3):
        bx.annotate("", xy=(X[i, 1], yhat[i]), xytext=(X[i, 1], y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4, shrinkA=3, shrinkB=3))
        right = i < 2                       # last label goes on the left of its arrow
        bx.text(X[i, 1] + (0.08 if right else -0.08), (y[i] + yhat[i]) / 2,
                r"$r_%d = %+.1f$" % (i + 1, r[i]), fontsize=8.5, color=RED, va="center",
                ha="left" if right else "right",
                bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))
    bx.text(0.03, 0.97,
            r"$\boldsymbol{c}_0^\top\boldsymbol{r} = 1.7 - 0.1 - 0.9 = +0.7 > 0$" "\n"
            r"　→ $w_0$（切片）を減らす" "\n"
            r"$\boldsymbol{c}_1^\top\boldsymbol{r} = 1\cdot1.7 + 2\cdot(-0.1) + 3\cdot(-0.9) = -1.2 < 0$" "\n"
            r"　→ $w_1$（傾き）を増やす",
            transform=bx.transAxes, fontsize=8.3, va="top",
            bbox=dict(fc="white", ec=GRAY, lw=0.6, pad=3))
    bx.set_xlim(0.5, 3.5); bx.set_ylim(2.3, 8.2)
    bx.set_xlabel(r"$x$（特徴 1）", fontsize=9); bx.set_ylabel(r"$y$", fontsize=9)
    bx.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    bx.set_title(r"数値例：残差 $r_i = \hat{y}_i - y_i$（赤矢印、$\eta = 0.15$）", fontsize=9.5)
    bx.grid(alpha=0.25)
    save(fig, "ch5_gd_ls_update")


def fig_scaling():
    """Standardising x turns the elongated valley into a bowl: one step is enough."""
    X, y = _toy(); N = 3
    z = (X[:, 1] - X[:, 1].mean()) / X[:, 1].std()
    Xs = np.c_[np.ones(3), z]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, M, eta, steps, title, lims in (
            (axes[0], X, 0.15, 30, r"元の $x$（$\kappa \approx 46$）：$\eta = 0.15$ で30回",
             ((-1.0, 4.4), (-0.6, 3.6))),
            (axes[1], Xs, 0.5, 2, r"標準化した $x$（$\kappa = 1$）：$\eta = 0.5$ で1回",
             ((-1.0, 7.6), (-2.4, 4.0)))):
        A = (2.0 / N) * M.T @ M; b = (2.0 / N) * M.T @ y
        opt = np.linalg.solve(A, b)
        g0 = np.linspace(*lims[0], 300); g1 = np.linspace(*lims[1], 300)
        G0, G1 = np.meshgrid(g0, g1)
        L = sum((y[k] - M[k, 0] * G0 - M[k, 1] * G1) ** 2 for k in range(3)) / N
        ax.contour(G0, G1, L, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0, 15.0],
                   colors=NAVY, linewidths=0.7, alpha=0.6)
        p = _gd(lambda w: A @ w - b, [0.0, 0.0], eta, steps)
        ax.plot(p[:, 0], p[:, 1], "-", color=RED, lw=1.0, alpha=0.8)
        ax.scatter(p[:, 0], p[:, 1], s=10, color=RED, zorder=5)
        ax.scatter(0, 0, s=36, color="k", zorder=6)
        ax.text(0.08, -0.45, r"$\boldsymbol{w}^{(0)}$", fontsize=8.5)
        ax.scatter(*opt, marker="*", s=130, color="k", zorder=6)
        ax.text(opt[0] + 0.15, opt[1] + 0.2, r"$\boldsymbol{w}^*$", fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_aspect("equal")
        ax.set_xlabel(r"$w_0$", fontsize=9); ax.set_ylabel(r"$w_1$", fontsize=9); ax.grid(alpha=0.25)
    save(fig, "ch5_scaling")


def _momentum(grad, w0, eta, beta, steps):
    """Heavy-ball momentum: v <- beta v - eta grad, w <- w + v."""
    w = np.array(w0, float); v = np.zeros_like(w); path = [w.copy()]
    for _ in range(steps):
        v = beta * v - eta * grad(w); w = w + v; path.append(w.copy())
    return np.array(path)


def _adam(grad, w0, eta, steps, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with bias correction (Kingma & Ba 2015), default betas."""
    w = np.array(w0, float); m = np.zeros_like(w); v = np.zeros_like(w); path = [w.copy()]
    for t in range(1, steps + 1):
        g = grad(w)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        w = w - eta * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        path.append(w.copy())
    return np.array(path)


def fig_correlation():
    """Two standardized features with correlation r: the Hessian is 2[[1,r],[r,1]],
    whose contours are ellipses tilted along (1,1) with kappa = (1+r)/(1-r).
    Gradient descent with the optimal step eta = 1/(lambda_max+lambda_min) (rate r)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
    e0 = np.array([-1.6, 0.9])
    g = np.linspace(-2.2, 2.2, 300)
    W1, W2 = np.meshgrid(g, g)
    for ax, r in zip(axes, (0.0, 0.8, 0.95)):
        C = np.array([[1.0, r], [r, 1.0]])         # (1/N) Z^T Z
        A = 2 * C                                  # Hessian (2/N) Z^T Z
        F = 0.5 * (A[0, 0] * W1**2 + 2 * A[0, 1] * W1 * W2 + A[1, 1] * W2**2)
        lam_max, lam_min = 2 * (1 + r), 2 * (1 - r)
        kappa = (1 + r) / (1 - r)
        levels = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 3.5, 5.5]) * (1 if r < 0.9 else 0.6)
        ax.contour(W1, W2, F, levels=levels, colors=NAVY, linewidths=0.7, alpha=0.6)
        eta = 2.0 / (lam_max + lam_min)             # optimal constant step (= 1/2 here)
        p = _gd(lambda w: A @ w, e0, eta, 30)
        ax.plot(p[:, 0], p[:, 1], "-", color=RED, lw=0.9, alpha=0.85)
        ax.scatter(p[:, 0], p[:, 1], s=8, color=RED, zorder=5)
        ax.scatter(*e0, s=30, color="k", zorder=6)
        ax.scatter(0, 0, marker="*", s=120, color="k", zorder=6)
        ax.text(e0[0] + 0.1, e0[1] + 0.12, r"$\boldsymbol{w}^{(0)}$", fontsize=8)
        ax.text(0.12, -0.32, r"$\boldsymbol{w}^*$", fontsize=8.5)
        if r > 0:
            for v, lam, col, lab in (((1, 1), lam_max, RED, r"$\boldsymbol{v}_1$"),
                                     ((1, -1), lam_min, GREEN, r"$\boldsymbol{v}_2$")):
                v = np.array(v) / np.sqrt(2) * 1.3
                ax.annotate("", xy=tuple(v), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
                ax.text(v[0] * 1.15, v[1] * 1.15, lab, color=col, fontsize=9,
                        ha="center", va="center")
        err = np.linalg.norm(p[-1])
        ax.set_title(r"$r = %.2f$：$\kappa = %g$、30回後の誤差 %.2g" % (r, round(kappa, 1), err), fontsize=8.8)
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
        ax.set_xlabel(r"$w_1$", fontsize=9); ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"$w_2$", fontsize=9)
    save(fig, "ch5_correlation")


def fig_eigen_recap():
    """Column figure: eigenvectors are the axes of the contour ellipses, and in
    eigen-coordinates each axis of the GD error shrinks independently."""
    X, y = _toy(); N = 3
    A = (2.0 / N) * X.T @ X; b = (2.0 / N) * X.T @ y
    opt = np.linalg.solve(A, b)
    lam, Q = np.linalg.eigh(A)              # ascending: lam[0] small, lam[1] large
    lam = lam[::-1]; Q = Q[:, ::-1]         # v1 = steep, v2 = flat
    for j in range(2):                      # fix signs for a tidy picture
        if Q[0, j] < 0: Q[:, j] *= -1
    path = _gd(lambda w: A @ w - b, [0.0, 0.0], 0.15, 30)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))

    # left: contours in (w0, w1) with the eigenvectors drawn from w*
    ax = axes[0]
    w0 = np.linspace(-1.0, 4.4, 320); w1 = np.linspace(-0.6, 3.6, 320)
    W0, W1 = np.meshgrid(w0, w1)
    L = sum((y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2 for k in range(3)) / N
    ax.contour(W0, W1, L, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0, 15.0],
               colors=NAVY, linewidths=0.7, alpha=0.6)
    for j, (col, lab) in enumerate(((RED, r"$\boldsymbol{v}_1$（$\lambda_1 \approx 11.1$：急）"),
                                    (GREEN, r"$\boldsymbol{v}_2$（$\lambda_2 \approx 0.24$：緩やか）"))):
        k = 0.9 if j == 0 else 1.9
        ax.annotate("", xy=opt + k * Q[:, j], xytext=opt - k * Q[:, j],
                    arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.6, mutation_scale=12))
        ax.plot([], [], color=col, lw=1.6, label=lab)
    ax.scatter(*opt, marker="*", s=130, color="k", zorder=6)
    ax.text(opt[0] + 0.15, opt[1] - 0.45, r"$\boldsymbol{w}^*$", fontsize=9)
    ax.set_xlim(w0[0], w0[-1]); ax.set_ylim(w1[0], w1[-1]); ax.set_aspect("equal")
    ax.set_xlabel(r"$w_0$", fontsize=9); ax.set_ylabel(r"$w_1$", fontsize=9)
    ax.set_title("固有ベクトルは等高線（楕円）の軸", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)

    # right: the same GD path in eigen-coordinates u = Q^T (w - w*)
    ax = axes[1]
    U = (path - opt) @ Q
    u1 = np.linspace(-2.4, 1.8, 320); u2 = np.linspace(-1.5, 0.9, 320)
    U1, U2 = np.meshgrid(u1, u2)
    Lu = (lam[0] * U1 ** 2 + lam[1] * U2 ** 2) / 2 + L.min()
    ax.contour(U1, U2, Lu, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0, 15.0],
               colors=NAVY, linewidths=0.7, alpha=0.6)
    ax.plot(U[:, 0], U[:, 1], "-", color=RED, lw=1.0, alpha=0.8)
    ax.scatter(U[:, 0], U[:, 1], s=9, color=RED, zorder=5)
    ax.scatter(U[0, 0], U[0, 1], s=36, color="k", zorder=6)
    ax.text(U[0, 0] + 0.1, U[0, 1] - 0.3, r"$\boldsymbol{e}^{(0)}$", fontsize=8.5)
    ax.scatter(0, 0, marker="*", s=130, color="k", zorder=6)
    ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlim(u1[0], u1[-1]); ax.set_ylim(u2[0], u2[-1]); ax.set_aspect("equal")
    ax.set_xlabel(r"$u_1$（$\boldsymbol{v}_1$ 方向の誤差）：毎回 $1 - \eta\lambda_1 \approx -0.66$ 倍", fontsize=8.5)
    ax.set_ylabel(r"$u_2$（$\boldsymbol{v}_2$ 方向の誤差）：毎回 $1 - \eta\lambda_2 \approx 0.96$ 倍", fontsize=8.5)
    ax.set_title(r"固有ベクトルの座標で見た勾配降下法（$\eta = 0.15$）", fontsize=9.5)
    ax.grid(alpha=0.25)
    save(fig, "ch5_eigen_recap")


def fig_optimizers():
    """The running example again: plain GD, tuned momentum and Adam, 30 steps each."""
    X, y = _toy(); N = 3
    A = (2.0 / N) * X.T @ X; b = (2.0 / N) * X.T @ y
    grad = lambda w: A @ w - b
    opt = np.linalg.solve(A, b)
    w0 = np.linspace(-1.0, 4.4, 320); w1 = np.linspace(-0.6, 3.6, 320)
    W0, W1 = np.meshgrid(w0, w1)
    L = sum((y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2 for k in range(3)) / N
    steps = 30
    runs = (
        (r"勾配降下法（$\eta = 0.15$）", _gd(grad, [0.0, 0.0], 0.15, steps)),
        (r"モメンタム（$\eta = 0.15,\ \beta = 0.7$）", _momentum(grad, [0.0, 0.0], 0.15, 0.7, steps)),
        (r"Adam（$\eta = 0.3$）", _adam(grad, [0.0, 0.0], 0.3, steps)),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.4))
    for ax, (title, p) in zip(axes, runs):
        ax.contour(W0, W1, L, levels=[0.1, 0.4, 1.0, 2.2, 4.5, 8.0, 15.0],
                   colors=NAVY, linewidths=0.7, alpha=0.6)
        ax.plot(p[:, 0], p[:, 1], "-", color=RED, lw=1.0, alpha=0.8)
        ax.scatter(p[:, 0], p[:, 1], s=9, color=RED, zorder=5)
        ax.scatter(0, 0, s=36, color="k", zorder=6)
        ax.scatter(*opt, marker="*", s=130, color="k", zorder=6)
        ax.text(0.06, -0.38, r"$\boldsymbol{w}^{(0)}$", fontsize=8.5)
        ax.text(opt[0] + 0.15, opt[1] + 0.2, r"$\boldsymbol{w}^*$", fontsize=9)
        d = np.linalg.norm(p[-1] - opt)
        ax.set_title(title + "\n" + rf"30回後の誤差 $\|\boldsymbol{{w}}^{{(30)}} - \boldsymbol{{w}}^*\| = {d:.2f}$", fontsize=8.5)
        ax.set_xlim(w0[0], w0[-1]); ax.set_ylim(w1[0], w1[-1])
        ax.set_xlabel(r"$w_0$", fontsize=9); ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"$w_1$", fontsize=9)
    save(fig, "ch5_optimizers")


def _sgd_data(N=200, seed=3):
    """Synthetic 1-feature regression: y = 1 + 2x + noise, x ~ N(2, 1)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(2.0, 1.0, N)
    y = 1.0 + 2.0 * x + rng.normal(0.0, 1.0, N)
    z = (x - x.mean()) / x.std()                   # standardized feature (kappa ~ 1)
    X = np.column_stack([np.ones(N), z])
    return X, y, rng


def fig_minibatch():
    """Left: mini-batch gradients scatter around the true gradient (unbiased, less noisy
    for larger |B|).  Middle: batch GD vs mini-batch SGD paths with a constant step.
    Right: the same SGD with learning-rate decay settles down."""
    X, y, rng = _sgd_data()
    N = len(y)
    full_grad = lambda w: (2.0 / N) * X.T @ (X @ w - y)
    def mb_grad(w, B):
        idx = rng.choice(N, size=B, replace=False)
        Xb, yb = X[idx], y[idx]
        return (2.0 / B) * Xb.T @ (Xb @ w - yb)
    w_star = np.linalg.lstsq(X, y, rcond=None)[0]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))

    # ---- left: gradient estimates at one point
    ax = axes[0]
    w0 = np.array([2.0, -1.0])
    g = full_grad(w0)
    for B, col, lab in ((1, "#C9CCD1", r"$|B| = 1$"), (8, BLUE, r"$|B| = 8$"), (64, GREEN, r"$|B| = 64$")):
        G = np.array([mb_grad(w0, B) for _ in range(60)])
        ax.scatter(G[:, 0], G[:, 1], s=10, color=col, alpha=0.8, label=lab, zorder=3 if B > 1 else 2)
    ax.annotate("", xy=tuple(g), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.0))
    ax.scatter(*g, s=40, color=RED, zorder=6)
    ax.text(g[0] + 1.2, g[1] + 0.2, r"真の勾配 $\nabla L_D$" "\n（全データの平均）", color=RED, fontsize=8, va="top")
    ax.scatter(0, 0, s=20, color="k", zorder=6)
    ax.set_xlabel(r"$\partial L/\partial w_0$", fontsize=9); ax.set_ylabel(r"$\partial L/\partial w_1$", fontsize=9)
    ax.set_title(r"1点 $\boldsymbol{w}$ でのミニバッチ勾配（60回の試行）", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25)
    ax.set_xlim(-14, 4); ax.set_ylim(-14, 4); ax.set_aspect("equal")

    # ---- contours shared by the right two panels
    a = np.linspace(1.5, 7.5, 200); b = np.linspace(-1.5, 4.0, 200)
    W0, W1 = np.meshgrid(a, b)
    L = ((y[None, None, :] - W0[..., None] - W1[..., None] * X[None, None, :, 1]) ** 2).mean(-1)
    levels = np.array([1.2, 2, 4, 7, 11, 16])
    eta, B, T = 0.3, 8, 100
    start = np.array([2.0, -1.0])

    def run(decay):
        w = start.copy(); path = [w.copy()]
        for t in range(T):
            e = eta * (0.5 ** (t // (N // B))) if decay else eta      # halve every epoch
            w = w - e * mb_grad(w, B); path.append(w.copy())
        return np.array(path)

    rng = np.random.default_rng(7)
    p_batch = _gd(full_grad, start, eta, T)
    p_sgd = run(False)
    rng = np.random.default_rng(7)
    p_dec = run(True)
    for ax, paths, title in ((axes[1], ((p_batch, NAVY, "バッチ（全データ）"), (p_sgd, RED, r"ミニバッチ $|B| = 8$")),
                              r"同じ $\eta = 0.3$ で 100 イテレーション"),
                             (axes[2], ((p_sgd, "#E8B4AE", r"ミニバッチ、$\eta$ 一定"), (p_dec, RED, r"ミニバッチ、$\eta$ を毎エポック半減")),
                              r"学習率の減衰（1エポック $= N/|B| = 25$ 回）")):
        ax.contour(W0, W1, L, levels=levels, colors=GRAY, linewidths=0.6, alpha=0.6)
        for P, col, lab in paths:
            ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=1.0, alpha=0.9, label=lab)
            ax.scatter(P[-1, 0], P[-1, 1], s=22, color=col, zorder=6)
        ax.scatter(*start, s=30, color="k", zorder=6)
        ax.scatter(*w_star, marker="*", s=130, color="k", zorder=7)
        ax.text(start[0] + 0.15, start[1] - 0.1, r"$\boldsymbol{w}^{(0)}$", fontsize=8)
        ax.text(w_star[0] + 0.15, w_star[1] + 0.15, r"$\boldsymbol{w}^*$", fontsize=9)
        ax.set_xlim(a[0], a[-1]); ax.set_ylim(b[0], b[-1])
        ax.set_xlabel(r"$w_0$", fontsize=9); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.25)
    axes[1].set_ylabel(r"$w_1$", fontsize=9)
    # zoom insets would be overkill; report final distances in the console for the caption
    print("   final |w - w*|: batch %.3f, sgd %.3f, sgd+decay %.3f" % tuple(
        np.linalg.norm(P[-1] - w_star) for P in (p_batch, p_sgd, p_dec)))
    save(fig, "ch5_minibatch")


def fig_epoch():
    """Schematic: N = 12 samples, |B| = 4.  Each epoch shuffles the data and cuts it into
    N/|B| = 3 mini-batches, one update per mini-batch."""
    from matplotlib.patches import FancyBboxPatch
    N, B = 12, 4
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    cw, ch = 0.62, 0.52
    palette = plt.cm.tab20(np.linspace(0, 1, N))
    rows = [("エポック 1", rng.permutation(N)), ("エポック 2", rng.permutation(N))]
    for r, (label, order) in enumerate(rows):
        y0 = 2.2 - r * 1.45
        ax.text(-0.2, y0 + ch / 2, label, ha="right", va="center", fontsize=10, fontweight="bold")
        for k, idx in enumerate(order):
            x = k * cw + (k // B) * 0.35
            ax.add_patch(FancyBboxPatch((x, y0), cw * 0.92, ch, boxstyle="round,pad=0.02",
                                        facecolor=palette[idx], edgecolor="white", lw=1))
            ax.text(x + cw * 0.46, y0 + ch / 2, str(idx + 1), ha="center", va="center", fontsize=9)
        for m in range(N // B):
            x0 = m * B * cw + m * 0.35; x1 = x0 + B * cw - cw * 0.08
            ax.plot([x0, x0, x1, x1], [y0 - 0.08, y0 - 0.18, y0 - 0.18, y0 - 0.08], color=INK_T, lw=0.9)
            ax.text((x0 + x1) / 2, y0 - 0.26, r"$B_%d$ → 更新 %d" % (m + 1, r * 3 + m + 1), ha="center", va="top", fontsize=8.5)
        if r == 0:
            ax.annotate("", xy=(N * cw + 0.7 + 0.5, y0 - 1.45 + ch / 2), xytext=(N * cw + 0.7 + 0.5, y0 + ch / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2))
            ax.text(N * cw + 0.7 + 0.62, y0 - 0.45, "シャッフル\nし直す", fontsize=8.5, color=GRAY, va="center")
    ax.text(-0.2, 0.05, r"データ $N = 12$ 件、バッチサイズ $|B| = 4$：1エポック $= N/|B| = 3$ イテレーション（更新）。"
            "バッチ勾配降下法なら1エポック $=$ 1 回の更新。", fontsize=9, ha="left", va="center")
    ax.set_xlim(-1.6, N * cw + 2.6); ax.set_ylim(-0.2, 3.0)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch5_epoch")


def fig_convex_set():
    """Convex sets (disk, half-plane, triangle) vs non-convex sets (crescent, annulus)
    in R^2: the segment between two points of the set stays inside or leaves it."""
    from matplotlib.patches import Circle, Polygon
    from matplotlib.path import Path
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 2.5))
    FILL, EDGE = "#DCE6F2", NAVY

    def segment(ax, a, b, inside):
        """Draw the segment theta*a + (1-theta)*b, red where it leaves the set."""
        a, b = np.array(a), np.array(b)
        th = np.linspace(0, 1, 400)
        pts = th[:, None] * a + (1 - th[:, None]) * b
        ins = inside(pts)
        for k in range(len(th) - 1):
            col = GREEN if ins[k] and ins[k + 1] else RED
            ax.plot(pts[k:k + 2, 0], pts[k:k + 2, 1], color=col, lw=2.2, solid_capstyle="round")
        for q, lab in ((a, r"$\boldsymbol{x}$"), (b, r"$\boldsymbol{y}$")):
            ax.scatter(*q, s=22, color="k", zorder=5)
            ax.text(q[0] + 0.08, q[1] + 0.1, lab, fontsize=9)

    # 1 disk
    ax = axes[0]
    ax.add_patch(Circle((0, 0), 1.0, facecolor=FILL, edgecolor=EDGE, lw=1.2))
    segment(ax, (-0.75, 0.45), (0.8, -0.3), lambda P: (P ** 2).sum(1) <= 1.0)
    ax.set_title("球（円板）：凸", fontsize=9)
    # 2 half-plane
    ax = axes[1]
    ax.add_patch(Polygon([(-1.4, -1.4), (1.4, -1.4), (1.4, 0.2), (-1.4, 1.0)], closed=True,
                         facecolor=FILL, edgecolor=EDGE, lw=1.2))
    segment(ax, (-1.0, 0.3), (0.9, -0.9), lambda P: P[:, 1] <= 1.0 - (P[:, 0] + 1.4) * (0.8 / 2.8))
    ax.set_title("半空間（半平面）：凸", fontsize=9)
    # 3 triangle
    ax = axes[2]
    tri = [(-1.1, -0.9), (1.1, -0.9), (0.2, 1.0)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=FILL, edgecolor=EDGE, lw=1.2))
    path = Path(tri + [tri[0]])
    segment(ax, (-0.6, -0.6), (0.5, 0.4), lambda P: path.contains_points(P))
    ax.set_title("三角形：凸", fontsize=9)
    # 4 crescent
    ax = axes[3]
    big, small = (0, 0, 1.0), (0.45, 0.0, 0.8)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.add_patch(Circle((0, 0), 1.0, facecolor=FILL, edgecolor=EDGE, lw=1.2))
    ax.add_patch(Circle((0.45, 0), 0.8, facecolor="white", edgecolor=EDGE, lw=1.2))
    inside_c = lambda P: ((P ** 2).sum(1) <= 1.0) & (((P - [0.45, 0]) ** 2).sum(1) >= 0.8 ** 2)
    segment(ax, (-0.3, 0.85), (-0.3, -0.85), inside_c)
    ax.set_title("三日月形：凸でない", fontsize=9)
    # 5 annulus
    ax = axes[4]
    ax.add_patch(Circle((0, 0), 1.0, facecolor=FILL, edgecolor=EDGE, lw=1.2))
    ax.add_patch(Circle((0, 0), 0.5, facecolor="white", edgecolor=EDGE, lw=1.2))
    inside_a = lambda P: ((P ** 2).sum(1) <= 1.0) & ((P ** 2).sum(1) >= 0.25)
    segment(ax, (-0.75, 0.2), (0.75, 0.3), inside_a)
    ax.set_title("ドーナツ形：凸でない", fontsize=9)

    for ax in axes:
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.5, 0.02, "2点 $\\boldsymbol{x}, \\boldsymbol{y}$ を結ぶ線分 $\\theta\\boldsymbol{x} + (1-\\theta)\\boldsymbol{y}$"
             "（緑：集合の中、赤：集合の外に出る部分）", ha="center", fontsize=9)
    save(fig, "ch5_convex_set")


def fig_convex():
    """Convex: every chord lies above the graph and every tangent below. Non-convex: neither."""
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.2))
    x = np.linspace(-2.2, 2.2, 400)

    ax = axes[0]
    f = x ** 2
    ax.plot(x, f, color=NAVY, lw=1.5)
    a, b = -1.6, 1.2
    ax.plot([a, b], [a ** 2, b ** 2], color=RED, lw=1.4)
    ax.scatter([a, b], [a ** 2, b ** 2], s=30, color=RED, zorder=5)
    ax.text(-0.35, 2.05, "弦はつねに\nグラフの上", color=RED, fontsize=8.5)
    c = 0.8
    ax.plot(x, c ** 2 + 2 * c * (x - c), color=GREEN, lw=1.2, ls="--")
    ax.text(1.0, -1.1, "接線はつねに\nグラフの下", color=GREEN, fontsize=8.5)
    ax.set_title(r"凸：$f(x) = x^2$", fontsize=9.5)
    ax.set_ylim(-1.6, 4.8)

    ax = axes[1]
    g = 0.25 * x ** 4 - 1.1 * x ** 2 + 0.6 * x + 1.2
    ax.plot(x, g, color=NAVY, lw=1.5)
    a, b = -1.3, 1.3
    ga = 0.25 * a ** 4 - 1.1 * a ** 2 + 0.6 * a + 1.2
    gb = 0.25 * b ** 4 - 1.1 * b ** 2 + 0.6 * b + 1.2
    ax.plot([a, b], [ga, gb], color=RED, lw=1.4)
    ax.scatter([a, b], [ga, gb], s=30, color=RED, zorder=5)
    ax.text(-0.95, 1.9, "弦がグラフの\n下に来る", color=RED, fontsize=8.5)
    xs = x[np.argmin(g[x < 0])]; xl = x[x < 0][np.argmin(g[x < 0])]
    xr = x[x > 0][np.argmin(g[x > 0])]
    gl = 0.25 * xl ** 4 - 1.1 * xl ** 2 + 0.6 * xl + 1.2
    gr = 0.25 * xr ** 4 - 1.1 * xr ** 2 + 0.6 * xr + 1.2
    ax.scatter([xl], [gl], s=50, color="k", zorder=6); ax.text(xl - 1.0, gl - 0.42, "大域的最小", fontsize=8.5)
    ax.scatter([xr], [gr], s=50, color=GRAY, zorder=6); ax.text(xr - 0.3, gr - 0.55, "局所的最小", fontsize=8.5, color=GRAY)
    ax.annotate("", xy=(xr - 0.05, gr + 0.25), xytext=(xr + 0.5, gr + 1.2),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.0))
    ax.text(xr + 0.35, gr + 1.3, "勾配降下法が\nここで止まりうる", fontsize=8, color=GRAY)
    ax.set_title("凸でない：底が2つある", fontsize=9.5)
    ax.set_ylim(-1.6, 4.0)

    ax = axes[2]
    h = np.maximum(np.abs(x) - 1.0, 0.0) ** 2
    ax.plot(x, h, color=NAVY, lw=1.5)
    ax.plot([-1, 1], [0, 0], color=RED, lw=3.0, alpha=0.7)
    ax.text(-0.9, 0.25, "最小点が区間ごと\n（一意でない）", color=RED, fontsize=8.5)
    ax.set_title("凸だが狭義凸でない：平らな底", fontsize=9.5)
    ax.set_ylim(-0.3, 1.8)
    for ax in axes:
        ax.set_xlabel(r"$x$", fontsize=9); ax.grid(alpha=0.25)
    save(fig, "ch5_convex")


# ---------------------------------------------------------------- chapter 6
def _poly_data(seed=3, N=11, noise=0.18):
    """Same data as fig_fit (chapter 1): 0.8 sin(2 pi x) + noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, N)
    y = np.sin(2 * np.pi * x) * 0.8 + rng.normal(0, noise, x.size)
    return x, y


def _poly_features(x, M):
    """Polynomial features x, x^2, ..., x^M, each standardised with the training statistics."""
    return np.stack([x ** k for k in range(1, M + 1)], axis=1)


class _PolyRidge:
    """Ridge regression on standardised polynomial features; the intercept is not penalised."""

    def __init__(self, M, lam):
        self.M, self.lam = M, lam

    def fit(self, x, y):
        F = _poly_features(x, self.M)
        self.mu, self.sd = F.mean(0), F.std(0)
        Z = (F - self.mu) / self.sd
        self.ybar = y.mean()
        G = Z.T @ Z + self.lam * np.eye(self.M)
        self.w = np.linalg.solve(G, Z.T @ (y - self.ybar))
        return self

    def predict(self, x):
        Z = (_poly_features(x, self.M) - self.mu) / self.sd
        return self.ybar + Z @ self.w


def fig_poly_ridge():
    """The chapter-1 overfit (M = 10) tamed by L2 regularisation."""
    x, y = _poly_data()
    xs = np.linspace(-0.02, 1.02, 300)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, lam in zip(axes, [0.0, 1e-2, 10.0]):
        m = _PolyRidge(10, lam).fit(x, y)
        ax.plot(xs, np.sin(2 * np.pi * xs) * 0.8, color=GRAY, ls="--", lw=1.2, label="真の関係")
        ax.plot(xs, m.predict(xs), color=RED, lw=1.8, label=r"リッジ回帰 $h$")
        ax.scatter(x, y, s=22, color=NAVY, zorder=5, label="訓練データ")
        lam_s = {0.0: r"$\lambda = 0$（最小二乗法）", 1e-2: r"$\lambda = 10^{-2}$", 10.0: r"$\lambda = 10$"}[lam]
        nrm = np.linalg.norm(m.w)
        nrm_s = (r"$\|\boldsymbol{w}\| \approx 10^{%d}$" % round(np.log10(nrm))) if nrm > 1e3 else (r"$\|\boldsymbol{w}\| = %.1f$" % nrm)
        ax.set_title(f"{lam_s}\n{nrm_s}", fontsize=9.5)
        ax.set_xlabel("$x$")
        ax.set_ylim(-1.6, 1.6)
    axes[0].set_ylabel("$y$")
    axes[1].legend(loc="upper right", fontsize=7)
    save(fig, "ch6_poly_ridge")


def _toyA():
    X = np.array([[1., 0.], [1., 1.], [1., 2.]])
    y = np.array([1., 2., 2.])
    return X, y


def fig_ridge_path():
    """Example A: contours of the squared error, circles of ||w||^2, and the ridge path."""
    X, y = _toyA()
    G, b = X.T @ X, X.T @ y
    w_star = np.linalg.solve(G, b)
    lams = np.concatenate([[0.0], np.logspace(-1.5, 2.5, 200)])
    path = np.array([np.linalg.solve(G + l * np.eye(2), b) for l in lams])

    w0 = np.linspace(-0.3, 1.7, 400)
    w1 = np.linspace(-0.3, 1.3, 400)
    W0, W1 = np.meshgrid(w0, w1)
    E = np.zeros_like(W0)
    for k in range(3):
        E += (y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axes[0]
    levels = [0.3, 0.6, 1.2, 2.4, 4.0, 6.5, 10.0]
    ax.contour(W0, W1, E, levels=levels, colors=NAVY, linewidths=0.8)
    ax.plot(path[:, 0], path[:, 1], color=RED, lw=2.0, zorder=4)
    marks = {0.0: r"$\lambda=0$", 1.0: r"$\lambda=1$", 10.0: r"$\lambda=10$"}
    for l, lab in marks.items():
        w = np.linalg.solve(G + l * np.eye(2), b)
        ax.scatter(*w, s=45, color=RED, zorder=6, edgecolor="white", linewidths=0.8)
        ax.text(w[0] + 0.05, w[1] + 0.05, lab, fontsize=8, color=RED)
        if l == 1.0:
            r = np.linalg.norm(w)
            th = np.linspace(0, 2 * np.pi, 300)
            ax.plot(r * np.cos(th), r * np.sin(th), color=GREEN, ls="--", lw=1.1)
            ax.text(0.45, -0.95, r"$\|\boldsymbol{w}\| = 1$", color=GREEN, fontsize=8)
    ax.scatter(0, 0, marker="x", s=40, color="k", zorder=6)
    ax.text(0.03, -0.12, r"$\boldsymbol{0}$", fontsize=9)
    ax.text(w_star[0] + 0.05, w_star[1] - 0.12, r"$\boldsymbol{w}^*$", fontsize=9, color=RED)
    ax.set_xlabel("$w_0$"); ax.set_ylabel("$w_1$")
    ax.set_aspect("equal")
    ax.set_title(r"$\|\boldsymbol{y}-\boldsymbol{X}\boldsymbol{w}\|^2$ の等高線とリッジ解の軌跡", fontsize=9.5)
    ax.grid(False)

    ax = axes[1]
    lam_grid = np.logspace(-2, 3, 300)
    P = np.array([np.linalg.solve(G + l * np.eye(2), b) for l in lam_grid])
    err = np.array([np.sum((y - X @ w) ** 2) for w in P])
    nrm = np.sum(P ** 2, axis=1)
    ax.semilogx(lam_grid, err, color=NAVY, lw=1.8, label=r"当てはまり $\|\boldsymbol{y}-\boldsymbol{X}\boldsymbol{w}_\lambda\|^2$")
    ax.semilogx(lam_grid, nrm, color=GREEN, lw=1.8, label=r"大きさ $\|\boldsymbol{w}_\lambda\|^2$")
    ax.axvline(1.0, color=GRAY, ls=":", lw=1)
    ax.set_xlabel(r"$\lambda$（対数目盛）")
    ax.legend(fontsize=7.5, loc="center right")
    ax.set_title(r"$\lambda$ を増やすと当てはまりは悪くなり $\boldsymbol{w}$ は小さくなる", fontsize=9.5)
    save(fig, "ch6_ridge_path")


def fig_rent_ridge():
    """The chapter-3 rent example: ridge stabilises the solution in the flat valley."""
    Xs = np.array([[22., 1.], [38., 2.], [61., 3.], [79., 4.]])
    w_true = np.array([0.25, 5.0])
    y0 = Xs @ w_true
    G = Xs.T @ Xs
    rng = np.random.default_rng(3)
    w1 = np.linspace(-0.35, 1.05, 500); w2 = np.linspace(-7.0, 17.0, 500)
    found = []
    while len(found) < 2:
        d = rng.normal(0.0, 0.3, 4)
        ws = np.linalg.solve(G, Xs.T @ (y0 + d))
        if w1[0] + 0.12 < ws[0] < w1[-1] - 0.12 and w2[0] + 1.5 < ws[1] < w2[-1] - 1.5:
            found.append(d)
    lam_grid = np.logspace(-3, 3, 300)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    ax = axes[0]
    for d, ls, lab in zip(found, ["-", "--"], ["データ1", "データ2"]):
        P = np.array([np.linalg.solve(G + l * np.eye(2), Xs.T @ (y0 + d)) for l in lam_grid])
        ax.semilogx(lam_grid, P[:, 0], color=NAVY, ls=ls, lw=1.6, label=f"{lab}：$w_1$（広さ）")
        ax.semilogx(lam_grid, P[:, 1], color=RED, ls=ls, lw=1.6, label=f"{lab}：$w_2$（部屋数）")
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xlabel(r"$\lambda$（対数目盛）"); ax.set_ylabel(r"リッジ回帰の係数 $w_1, w_2$（万円）")
    ax.set_ylim(-2, 8)
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    ax.set_title(r"$\lambda$ が $1$ 程度で2つのデータの解がそろう", fontsize=9.5)

    ax = axes[1]
    W1, W2 = np.meshgrid(w1, w2)
    L = np.zeros_like(W1)
    for k in range(4):
        L += (y0[k] - Xs[k, 0] * W1 - Xs[k, 1] * W2) ** 2
    L /= 4.0
    fill = [0.0, 0.2, 1.0, 5.0, 25.0, 120.0, 600.0, L.max()]
    ax.contourf(W1, W2, L, levels=fill, cmap="Blues", alpha=0.55)
    ax.contour(W1, W2, L, levels=fill[1:-1], colors="white", linewidths=0.7)
    for d, mk, lab, off in zip(found, ["X", "P"], ["データ1", "データ2"], [(0.05, -1.6), (0.05, 0.9)]):
        pts = np.array([np.linalg.solve(G + l * np.eye(2), Xs.T @ (y0 + d)) for l in [0.0, 0.1, 1.0, 10.0]])
        ax.plot(pts[:, 0], pts[:, 1], color=RED, lw=1.0, alpha=0.7)
        ax.scatter(pts[0, 0], pts[0, 1], marker=mk, s=70, color=RED, zorder=6)
        ax.scatter(pts[-1, 0], pts[-1, 1], marker=mk, s=70, color=GREEN, zorder=6)
        ax.text(pts[0, 0] + off[0], pts[0, 1] + off[1], f"{lab}, $\\lambda=0$", color=RED, fontsize=8)
        last = pts[-1]
    ax.text(last[0] + 0.06, last[1] + 0.6, r"$\lambda=10$（両データ）", color=GREEN, fontsize=8)
    ax.scatter(*w_true, marker="*", s=140, color="k", zorder=6)
    ax.text(w_true[0] + 0.05, w_true[1] - 1.4, r"$\boldsymbol{w}^*$（真のパラメータ）", fontsize=8)
    ax.set_xlabel(r"$w_1$（広さの係数）"); ax.set_ylabel(r"$w_2$（部屋数の係数）")
    ax.set_xlim(w1[0], w1[-1]); ax.set_ylim(w2[0], w2[-1])
    ax.grid(False)
    ax.set_title(r"谷に沿って離れていた2つの解が $\lambda$ とともに寄る", fontsize=9.5)
    save(fig, "ch6_rent_ridge")


def _soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def fig_shrink():
    """Left: ridge shrinks each eigen-direction by d/(d+lambda).  Right: ridge vs lasso in 1-D."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ax = axes[0]
    d = np.logspace(-2, 2, 300)
    for lam, c in zip([0.1, 1.0, 10.0], [GREEN, NAVY, RED]):
        ax.semilogx(d, d / (d + lam), color=c, lw=1.8, label=rf"$\lambda = {lam:g}$")
    ax.set_xlabel(r"$\boldsymbol{X}^\top\boldsymbol{X}$ の固有値 $d_i$（対数目盛）")
    ax.set_ylabel(r"縮小率 $d_i/(d_i+\lambda)$")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(r"固有値が小さい（平らな谷の）向きほど強く縮む", fontsize=9.5)

    ax = axes[1]
    z = np.linspace(-3, 3, 400)
    ax.plot(z, z, color=GRAY, ls="--", lw=1.0, label=r"最小二乗法 $w = \hat{w}$")
    ax.plot(z, z / (1 + 1.0), color=NAVY, lw=1.8, label=r"リッジ $w = \hat{w}/(1+\lambda)$")
    ax.plot(z, _soft(z, 0.5), color=RED, lw=1.8, label=r"ラッソ（軟しきい値）")
    ax.set_xlabel(r"最小二乗解 $\hat{w}$"); ax.set_ylabel(r"正則化した解 $w$")
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(r"直交する特徴のとき（$\lambda = 1$）", fontsize=9.5)
    save(fig, "ch6_shrink")


def fig_validation():
    """Training and validation error as a function of lambda (polynomial, M = 10)."""
    x, y = _poly_data()
    rng = np.random.default_rng(11)
    xv = rng.uniform(0, 1, 40)
    yv = np.sin(2 * np.pi * xv) * 0.8 + rng.normal(0, 0.18, xv.size)
    lams = np.logspace(-5, 2, 120)
    tr, va = [], []
    for l in lams:
        m = _PolyRidge(10, l).fit(x, y)
        tr.append(np.mean((y - m.predict(x)) ** 2))
        va.append(np.mean((yv - m.predict(xv)) ** 2))
    tr, va = np.array(tr), np.array(va)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.semilogx(lams, tr, color=NAVY, lw=2, label="訓練誤差")
    ax.semilogx(lams, va, color=RED, lw=2, label="検証誤差")
    lb = lams[np.argmin(va)]
    ax.axvline(lb, color=GRAY, ls=":", lw=1.2)
    ax.annotate(r"検証誤差が最小の $\lambda$", xy=(lb, va.min()), xytext=(lb * 0.02, va.min() + 0.17),
                fontsize=8, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.9))
    ax.text(3e-5, 0.22, "過学習\n（小さすぎる $\\lambda$）", fontsize=8, color=GRAY, ha="center")
    ax.text(20, 0.40, "未学習\n（大きすぎる $\\lambda$）", fontsize=8, color=GRAY, ha="center")
    ax.set_xlabel(r"$\lambda$（対数目盛）"); ax.set_ylabel("平均二乗誤差")
    ax.set_ylim(0, 0.5)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "ch6_validation")


def fig_kfold():
    """k-fold cross-validation layout (k = 5)."""
    k = 5
    fig, ax = plt.subplots(figsize=(5.6, 2.3))
    for r in range(k):
        for c in range(k):
            val = (c == r)
            ax.add_patch(plt.Rectangle((c, k - 1 - r), 1, 1, facecolor=(RED if val else "#DCE6F0"),
                                       edgecolor="white", lw=1.5))
            ax.text(c + 0.5, k - 1 - r + 0.5, "検証" if val else "訓練", ha="center", va="center",
                    fontsize=8, color=("white" if val else INK_T))
        ax.text(-0.15, k - 1 - r + 0.5, f"第{r+1}回", ha="right", va="center", fontsize=8)
    for c in range(k):
        ax.text(c + 0.5, k + 0.15, f"ブロック{c+1}", ha="center", va="bottom", fontsize=8)
    ax.text(k + 0.2, k / 2, "各回の検証誤差を\n平均して $\\lambda$ を選ぶ", va="center", fontsize=8)
    ax.set_xlim(-1.2, k + 2.6); ax.set_ylim(-0.1, k + 0.6)
    ax.axis("off")
    save(fig, "ch6_kfold")


def fig_bias_variance():
    """Left/middle: 30 fits on 30 resampled data sets.  Right: the scalar bias-variance trade-off."""
    xs = np.linspace(-0.02, 1.02, 200)
    truth = np.sin(2 * np.pi * xs) * 0.8
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for ax, lam, title in zip(axes[:2], [1e-4, 3.0],
                              [r"小さい $\lambda = 10^{-4}$：ばらつき大", r"大きい $\lambda = 3$：偏り大"]):
        preds = []
        for seed in range(30):
            x, y = _poly_data(seed=100 + seed)
            m = _PolyRidge(10, lam).fit(x, y)
            p = m.predict(xs)
            preds.append(p)
            ax.plot(xs, p, color=NAVY, lw=0.6, alpha=0.35)
        ax.plot(xs, np.mean(preds, axis=0), color=RED, lw=2.0, label="予測の平均")
        ax.plot(xs, truth, color="k", ls="--", lw=1.2, label="真の関係")
        ax.set_ylim(-1.7, 1.7)
        ax.set_xlabel("$x$")
        ax.set_title(title, fontsize=9.5)
    axes[0].legend(fontsize=7, loc="upper right")
    ax = axes[2]
    d, sig, wt = 10.0, 1.0, 1.0
    lam = np.linspace(0, 6, 300)
    bias2 = (lam / (d + lam) * wt) ** 2
    var = sig ** 2 * d / (d + lam) ** 2
    ax.plot(lam, bias2, color=GREEN, lw=1.8, label=r"バイアス$^2$")
    ax.plot(lam, var, color=NAVY, lw=1.8, label="バリアンス")
    ax.plot(lam, bias2 + var, color=RED, lw=2.2, label="合計")
    lo = sig ** 2 / wt ** 2
    ax.axvline(lo, color=GRAY, ls=":", lw=1.2)
    ax.text(lo + 0.15, 0.125, r"$\lambda^* = \sigma^2/w^2$", fontsize=8, color=GRAY)
    ax.set_xlabel(r"$\lambda$"); ax.set_ylim(0, 0.14)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(r"1変数モデルの分解（$d=10,\ \sigma=1,\ w=1$）", fontsize=9.5)
    save(fig, "ch6_bias_variance")


def fig_constraint():
    """Constrained view: the L2 disc touches an ellipse on a smooth point, the L1 diamond on a corner."""
    A = np.array([[1.0, 0.4], [0.4, 1.6]])
    w_star = np.array([0.5, 1.6])
    W1, W2 = np.meshgrid(np.linspace(-1.1, 1.6, 400), np.linspace(-1.1, 2.3, 400))
    D1, D2 = W1 - w_star[0], W2 - w_star[1]
    F = A[0, 0] * D1 ** 2 + 2 * A[0, 1] * D1 * D2 + A[1, 1] * D2 ** 2

    def f(w):
        dd = w - w_star
        return dd @ A @ dd

    r = 0.8
    th = np.linspace(0, 2 * np.pi, 2000)
    circ = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    t = np.linspace(0, 1, 500)
    diamond = np.concatenate([np.stack([r * t, r * (1 - t)], 1), np.stack([-r * t, r * (1 - t)], 1),
                              np.stack([-r * t, -r * (1 - t)], 1), np.stack([r * t, -r * (1 - t)], 1)])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5))
    for ax, B, name, lab in zip(axes, [circ, diamond],
                                [r"$L^2$ 制約 $\|\boldsymbol{w}\|_2 \leq r$", r"$L^1$ 制約 $\|\boldsymbol{w}\|_1 \leq r$"],
                                ["円と接する：どちらの成分も 0 にならない", "角で接する：$w_1 = 0$（疎な解）"]):
        best = B[np.argmin([f(w) for w in B])]
        levels = sorted(set([0.08, 0.25, 0.6, 1.2, 2.2, 3.6, 5.5] + [f(best)]))
        ax.contour(W1, W2, F, levels=levels, colors=NAVY, linewidths=0.7)
        ax.contour(W1, W2, F, levels=[f(best)], colors=RED, linewidths=1.4)
        ax.fill(B[:, 0], B[:, 1], color=GREEN, alpha=0.18)
        ax.plot(B[:, 0], B[:, 1], color=GREEN, lw=1.5)
        ax.scatter(*w_star, marker="*", s=130, color="k", zorder=6)
        ax.text(w_star[0] + 0.08, w_star[1] + 0.06, r"$\boldsymbol{w}^*$（制約なし）", fontsize=8)
        ax.scatter(*best, s=60, color=RED, zorder=7, edgecolor="white")
        ax.text(best[0] + 0.07, best[1] + 0.08, r"$\boldsymbol{w}_r$", fontsize=9, color=RED)
        ax.axhline(0, color=GRAY, lw=0.5); ax.axvline(0, color=GRAY, lw=0.5)
        ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
        ax.set_title(f"{name}\n{lab}", fontsize=9.5)
    save(fig, "ch6_constraint")


# ---------------------------------------------------------------- chapter 7
def fig_events():
    """Die sample space Omega = {1..6}: events A (even), B (>= 4) and set operations.

    The outcomes are laid out in one row as 1 3 2 4 6 5 so that A = {2,4,6} and
    B = {4,5,6} are both contiguous and overlap exactly in {4,6}."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    A, B, C = {2, 4, 6}, {4, 5, 6}, {1, 3}
    panels = [
        ("標本空間と事象", None, "$A$：偶数　$B$：4以上"),
        ("積事象 $A \\cap B$", A & B, "$\\{4, 6\\}$：両方起こる"),
        ("和事象 $A \\cup B$", A | B, "$\\{2, 4, 5, 6\\}$：少なくとも一方"),
        ("余事象 $A^c$", set(range(1, 7)) - A, "$\\{1, 3, 5\\}$：$A$ が起こらない"),
        ("排反な事象", None, "$A \\cap C = \\emptyset$：同時に起こらない"),
    ]
    order = [1, 3, 2, 4, 6, 5]
    step, x0, y = 0.53, 0.29, 1.0
    pos = {v: (x0 + i * step, y) for i, v in enumerate(order)}
    W, H, half = 3.2, 2.0, 0.21
    HL = "#F6C8C0"

    def enclose(ax, members, padx, pady, color, ls="-", fill="none", lw=1.6):
        """Box around a contiguous run of cells; padx stays below half the cell gap."""
        xs = [pos[v][0] for v in members]
        ax.add_patch(FancyBboxPatch((min(xs) - half - padx, y - half - pady),
                                    max(xs) - min(xs) + 2 * (half + padx), 2 * (half + pady),
                                    boxstyle="round,pad=0.0,rounding_size=0.12",
                                    facecolor=fill, edgecolor=color, lw=lw, ls=ls, zorder=2))

    fig, axes = plt.subplots(1, 5, figsize=(10.4, 2.3))
    for k, (ax, (title, hl, cap)) in enumerate(zip(axes, panels)):
        ax.add_patch(Rectangle((0, 0), W, H, facecolor="#F7F8FA", edgecolor=GRAY, lw=1.0))
        ax.text(0.06, H + 0.08, r"$\Omega$", fontsize=10, color=GRAY)
        if k == 0:
            enclose(ax, A, 0.045, 0.07, NAVY)
            enclose(ax, B, 0.03, 0.2, RED, ls="--")
            ax.text(pos[2][0] - 0.05, y - 0.62, "$A$", fontsize=10, color=NAVY)
            ax.text(pos[5][0] - 0.05, y + 0.45, "$B$", fontsize=10, color=RED)
        if k == 4:
            enclose(ax, A, 0.045, 0.07, NAVY, fill="#D6E4F0", lw=1.4)
            enclose(ax, C, 0.045, 0.07, GREEN, fill="#E3F0E3", lw=1.4)
            ax.text(pos[2][0] + 0.2, y - 0.62, "$A$", fontsize=10, color=NAVY)
            ax.text(pos[1][0] + 0.2, y - 0.62, "$C$", fontsize=10, color=GREEN)
        for v, (x, yy) in pos.items():
            fc = HL if (hl is not None and v in hl) else "white"
            ax.add_patch(FancyBboxPatch((x - half, yy - half), 2 * half, 2 * half,
                                        boxstyle="round,pad=0.0,rounding_size=0.06",
                                        facecolor=fc, edgecolor=INK_T, lw=0.9, zorder=3))
            ax.text(x, yy, str(v), ha="center", va="center", fontsize=10.5, zorder=4)
        ax.set_title(title, fontsize=9.5)
        ax.text(W / 2, -0.15, cap, ha="center", va="top", fontsize=8.2)
        ax.set_xlim(-0.1, W + 0.1); ax.set_ylim(-0.6, H + 0.35); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch7_events")


def fig_addition():
    """Addition theorem on the die: A = {2,4,6}, B = {4,5,6}.  P(A)+P(B) counts {4,6} twice."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    A, B = {2, 4, 6}, {4, 5, 6}
    order = [1, 3, 2, 4, 6, 5]
    step, x0, y, half = 0.53, 0.29, 1.0, 0.21
    pos = {v: (x0 + i * step, y) for i, v in enumerate(order)}
    W, H = 3.2, 2.0
    panels = [("$P(A) = 3/6$", A, NAVY, "#D6E4F0"),
              ("$P(B) = 3/6$", B, RED, "#F6C8C0"),
              ("$P(A \\cup B) = 4/6$", A | B, "#6A3D8F", "#E3D5EE")]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.35))
    for k, (ax, (title, hl, ec, fc)) in enumerate(zip(axes, panels)):
        ax.add_patch(Rectangle((0, 0), W, H, facecolor="#F7F8FA", edgecolor=GRAY, lw=1.0))
        ax.text(0.06, H + 0.08, r"$\Omega$", fontsize=10, color=GRAY)
        for v, (x, yy) in pos.items():
            inside = v in hl
            both = k == 2 and v in (A & B)
            face = ("#C9A6D9" if both else fc) if inside else "white"
            ax.add_patch(FancyBboxPatch((x - half, yy - half), 2 * half, 2 * half,
                                        boxstyle="round,pad=0.0,rounding_size=0.06",
                                        facecolor=face, edgecolor=INK_T, lw=0.9, zorder=3))
            ax.text(x, yy, str(v), ha="center", va="center", fontsize=10.5, zorder=4)
        if k == 2:
            ax.text(pos[4][0] + step / 2, y - 0.5, r"$A \cap B$ は $P(A) + P(B)$ で" "\n" r"2回数えられている", ha="center",
                    va="top", fontsize=7.8, color="#6A3D8F")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.1, W + 0.1); ax.set_ylim(-0.75, H + 0.35); ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.5, 0.02, r"$P(A \cup B) = P(A) + P(B) - P(A \cap B) = 3/6 + 3/6 - 2/6 = 4/6$", ha="center", fontsize=10)
    save(fig, "ch7_addition")


def _mosaic(ax, cols, rows, counts, col_colors, hl_col=None, hl_cell=None, dim_others=False, fs=8.5):
    """Mosaic plot: column widths proportional to column totals, cell heights to
    conditional proportions within the column.  counts[r][c]."""
    from matplotlib.patches import Rectangle
    tot = sum(sum(r) for r in counts)
    x = 0.0
    for c, cname in enumerate(cols):
        ctot = sum(counts[r][c] for r in range(len(rows)))
        w = ctot / tot
        y = 0.0
        for r, rname in enumerate(rows):
            h = counts[r][c] / ctot
            on = (hl_cell == (r, c))
            dim = dim_others and hl_col is not None and c != hl_col
            fc = col_colors[r] if not dim else "#EBEDEF"
            alpha = 1.0 if (on or not dim_others) else (0.35 if not dim else 1.0)
            ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor="white", lw=1.5, alpha=alpha))
            if not dim:
                ax.text(x + w / 2, y + h / 2, f"{counts[r][c]}", ha="center", va="center", fontsize=fs,
                        color=INK_T, fontweight="bold" if on else "normal")
            y += h
        ax.text(x + w / 2, 1.03, cname, ha="center", va="bottom", fontsize=fs)
        ax.text(x + w / 2, -0.04, f"{ctot}", ha="center", va="top", fontsize=fs - 0.5, color=GRAY)
        x += w
    for r, rname in enumerate(rows):
        pass
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.16, 1.14); ax.axis("off")


def fig_cond_prob():
    """P(A|B): abstract Venn (left) and the e-mail table as a mosaic (right)."""
    from matplotlib.patches import Rectangle, Ellipse
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    # ---- left: Venn, "shrink Omega to B"
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 10, 6, facecolor="#FFFFFF", edgecolor=GRAY, lw=1.0, ls="--"))
    b = Ellipse((6.3, 3.0), 5.4, 4.2, facecolor="#FBE3DF", edgecolor=RED, lw=1.6, alpha=0.9)
    a = Ellipse((3.9, 3.0), 5.2, 3.8, facecolor="#E8EEF4", edgecolor="#9FB4C8", lw=1.0, alpha=0.5)
    ax.add_patch(b); ax.add_patch(a)
    inter = Ellipse((3.9, 3.0), 5.2, 3.8, facecolor="#8FB3D3", edgecolor=NAVY, lw=1.3)
    inter.set_clip_path(b); ax.add_patch(inter)
    ax.text(0.3, 5.45, r"$\Omega$", fontsize=12, color=GRAY)
    ax.text(1.5, 4.6, r"$A$", fontsize=12, color="#9FB4C8")
    ax.text(8.4, 4.8, r"$B$", fontsize=12, color=RED)
    ax.text(5.05, 2.9, r"$A \cap B$", ha="center", fontsize=10, color="white", fontweight="bold")
    ax.text(5.0, -0.55, r"$P(A \mid B) = \dfrac{P(A \cap B)}{P(B)}$" "\n" r"$B$ を新しい全体とみて、その中の $A$ の割合",
            ha="center", va="top", fontsize=9, color=RED)
    ax.set_xlim(-0.2, 10.2); ax.set_ylim(-2.3, 6.3); ax.set_aspect("equal"); ax.axis("off")
    # ---- middle: whole table as a mosaic
    cols = ["「無料」あり", "「無料」なし"]; rows = ["迷惑", "通常"]
    counts = [[120, 80], [40, 760]]
    colors = ["#F6C8C0", "#D6E4F0"]
    ax = axes[1]
    _mosaic(ax, cols, rows, counts, colors)
    ax.text(0.5, -0.13, r"1000通全体：$P($迷惑$) = 200/1000 = 0.20$", ha="center", va="top", fontsize=8.5)
    ax.set_title("面積 ＝ 同時確率", fontsize=9.5)
    # ---- right: zoom into the "free" column
    ax = axes[2]
    _mosaic(ax, cols, rows, counts, colors, hl_col=0, hl_cell=(0, 0), dim_others=True)
    ax.add_patch(Rectangle((0, 0), 0.16, 1.0, facecolor="none", edgecolor=RED, lw=2.0))
    ax.annotate("", xy=(0.17, 0.5), xytext=(0.42, 0.5), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4))
    ax.text(0.44, 0.5, "「無料」ありの 160 通だけを\n新しい全体として見る", va="center", fontsize=8.5, color=RED)
    ax.text(0.5, -0.13, r"$P($迷惑 $\mid$ 無料あり$) = 120/160 = 0.75$", ha="center", va="top", fontsize=8.5, color=RED)
    ax.set_title("条件 ＝ 1列に絞って割合を見る", fontsize=9.5)
    save(fig, "ch7_cond_prob")


def fig_total_prob():
    """Total probability and Bayes on the e-mail mosaic: P(迷惑) is the red area summed over columns."""
    from matplotlib.patches import Rectangle
    cols = ["「無料」あり", "「無料」なし"]; rows = ["迷惑", "通常"]
    counts = [[120, 80], [40, 760]]
    colors = ["#F6C8C0", "#D6E4F0"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    ax = axes[0]
    _mosaic(ax, cols, rows, counts, colors)
    # column widths and red heights
    ax.annotate("", xy=(0.0, 1.10), xytext=(0.16, 1.10), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
    ax.text(0.08, 1.115, r"$P(B_1) = 0.16$", ha="center", va="bottom", fontsize=7.5, color=GRAY)
    ax.annotate("", xy=(0.16, 1.10), xytext=(1.0, 1.10), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
    ax.text(0.58, 1.115, r"$P(B_2) = 0.84$", ha="center", va="bottom", fontsize=7.5, color=GRAY)
    ax.text(-0.03, 0.375, r"$P(A \mid B_1)$" "\n" r"$= 0.75$", ha="right", va="center", fontsize=7.5, color=RED)
    ax.text(1.03, 0.048, r"$P(A \mid B_2)$" "\n" r"$\approx 0.095$", ha="left", va="center", fontsize=7.5, color=RED)
    ax.set_xlim(-0.3, 1.3)
    ax.set_title(r"全確率：赤の面積を列ごとに足す", fontsize=9.5)
    ax.text(0.5, -0.13, r"$P(A) = 0.75 \times 0.16 + 0.095 \times 0.84 = 0.12 + 0.08 = 0.20$",
            ha="center", va="top", fontsize=8.2)
    ax = axes[1]
    _mosaic(ax, cols, rows, counts, colors)
    ax.add_patch(Rectangle((0, 0), 0.16, 0.75, facecolor="none", edgecolor=RED, lw=2.2))
    ax.add_patch(Rectangle((0.16, 0), 0.84, 80 / 840, facecolor="none", edgecolor=RED, lw=2.2, ls="--"))
    ax.text(0.58, 0.80, "赤の面積全体（迷惑 200 通）のうち\n実線の枠（「無料」あり 120 通）の割合", ha="center",
            va="center", fontsize=8.2, color=RED,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.set_title(r"ベイズ：$P(B_1 \mid A)$ は赤の中での $B_1$ の割合", fontsize=9.5)
    ax.text(0.5, -0.13, r"$P(B_1 \mid A) = \dfrac{0.12}{0.12 + 0.08} = \dfrac{120}{200} = 0.60$",
            ha="center", va="top", fontsize=8.2)
    save(fig, "ch7_total_prob")


def fig_expectation():
    """Expectation as the balance point of the pmf; variance as spread."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    ax = axes[0]
    xs = np.arange(1, 7)
    ax.bar(xs, [1 / 6] * 6, width=0.6, color="#8FB3D3", edgecolor=NAVY)
    ax.plot([3.5], [-0.012], marker="^", color=RED, ms=11, clip_on=False)
    ax.text(3.5, -0.03, r"$\mathbb{E}[X] = 3.5$（重心）", ha="center", va="top", fontsize=9, color=RED)
    ax.plot([0.6, 6.4], [0, 0], color=INK_T, lw=1.2)
    for x in xs:
        ax.text(x, 1 / 6 + 0.008, r"$\frac{1}{6}$", ha="center", fontsize=8)
    ax.set_xlim(0.4, 6.6); ax.set_ylim(-0.085, 0.24); ax.set_xticks(xs); ax.set_yticks([])
    ax.set_title(r"サイコロ：$p(x) = 1/6$ を重さとみた重心が期待値", fontsize=9.5)
    ax.spines[["left", "top", "right", "bottom"]].set_visible(False); ax.grid(False)
    ax.tick_params(axis="x", length=0, pad=8)
    ax = axes[1]
    xs = np.arange(1, 7)
    p1 = np.array([1, 1, 1, 1, 1, 1]) / 6
    p2 = np.array([0.5, 0, 0, 0, 0, 0.5])
    p3 = np.array([0, 0.1, 0.4, 0.4, 0.1, 0])
    for off, p, c, lab in ((-0.25, p2, RED, r"端に集中：Var $= 6.25$"), (0, p1, "#8FB3D3", r"一様：Var $\approx 2.92$"),
                           (0.25, p3, GREEN, r"中央に集中：Var $= 0.65$")):
        ax.bar(xs + off, p, width=0.24, color=c, label=lab, edgecolor="none")
    ax.axvline(3.5, color=INK_T, lw=1, ls="--")
    ax.text(3.42, 0.53, r"期待値はどれも $3.5$", fontsize=8.5, ha="right")
    ax.set_xlim(0.4, 6.6); ax.set_ylim(0, 0.56); ax.set_xticks(xs)
    ax.set_title(r"同じ期待値でもばらつきが違う：分散", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.92)); ax.grid(alpha=0.25)
    save(fig, "ch7_expectation")


def fig_test_tree():
    """The screening test as natural frequencies (10000 people)."""
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    def box(x, y, text, fc="#FFFFFF", ec=GRAY, color=INK_T, fs=9.5, bold=False):
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal",
                bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec=ec, lw=1.1))
    def edge(p, q, label, color=GRAY):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2,
                                                        shrinkA=30, shrinkB=34))
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.13, label, ha="center", fontsize=8.5, color=color)
    box(0.0, 0.0, "10000 人", bold=True)
    box(2.3, 1.1, "病気あり\n100 人", ec=RED)
    box(2.3, -1.1, "病気なし\n9900 人", ec=NAVY)
    edge((0.0, 0.0), (2.3, 1.1), "有病率 1%", RED)
    edge((0.0, 0.0), (2.3, -1.1), "99%", NAVY)
    box(4.9, 1.6, "陽性 99 人", fc="#F9DDD8", ec=RED, bold=True)
    box(4.9, 0.6, "陰性 1 人", ec=RED)
    box(4.9, -0.6, "陽性 495 人", fc="#F9DDD8", ec=NAVY, bold=True)
    box(4.9, -1.6, "陰性 9405 人", ec=NAVY)
    edge((2.3, 1.1), (4.9, 1.6), "感度 99%", RED)
    edge((2.3, 1.1), (4.9, 0.6), "1%", RED)
    edge((2.3, -1.1), (4.9, -0.6), "偽陽性率 5%", NAVY)
    edge((2.3, -1.1), (4.9, -1.6), "95%", NAVY)
    ax.text(7.9, 0.15, "陽性 594 人のうち\n病気ありは 99 人", ha="center", va="center", fontsize=10)
    ax.text(7.9, -0.75, r"$P($病気$\,\mid\,$陽性$) = 99/594 \approx 16.7\%$",
            ha="center", va="center", fontsize=11, color=RED)
    ax.annotate("", xy=(6.75, 0.2), xytext=(5.95, 1.45), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, ls=":"))
    ax.annotate("", xy=(6.75, -0.1), xytext=(6.0, -0.5), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, ls=":"))
    ax.set_xlim(-0.9, 9.6); ax.set_ylim(-2.1, 2.1); ax.axis("off")
    save(fig, "ch7_test_tree")


def fig_gaussian():
    """Density vs probability (uniform), normal densities, and the 68-95 rule."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9))
    x = np.linspace(-5, 5, 600)
    pdf = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)
    # ---- density is not probability
    ax = axes[0]
    ax.plot([-0.3, 0, 0, 0.5, 0.5, 0.8], [0, 0, 2, 2, 0, 0], color=NAVY, lw=1.8)
    xx = np.linspace(0.1, 0.3, 50)
    ax.fill_between(xx, 2, color="#8FB3D3")
    ax.text(0.2, 1.0, r"面積 $= 2 \times 0.2$" "\n" r"$= 0.4$", ha="center", va="center", fontsize=8.5)
    ax.text(0.52, 2.0, r"密度 $p(x) = 2$" "\n" r"（$1$ を超える）", va="center", fontsize=8.5, color=NAVY)
    ax.set_xlim(-0.3, 1.0); ax.set_ylim(0, 2.6); ax.set_xlabel(r"$x$"); ax.set_xticks([0, 0.1, 0.3, 0.5])
    ax.set_title(r"確率 $P(0.1 \leq X \leq 0.3)$ ＝ 密度の下の面積", fontsize=9.3); ax.grid(alpha=0.25)
    # ---- normal densities
    ax = axes[1]
    for (m, s_, c) in ((0, 1, NAVY), (0, 0.5, RED), (2, 1.5, GREEN)):
        ax.plot(x, pdf(x, m, s_), color=c, lw=1.8, label=r"$\mu = %g,\ \sigma = %g$" % (m, s_))
    ax.set_title(r"正規分布 $\mathcal{N}(\mu, \sigma^2)$ の密度", fontsize=9.5)
    ax.legend(fontsize=8); ax.set_xlabel(r"$x$"); ax.set_ylim(0, 0.85); ax.grid(alpha=0.25)
    # ---- 68-95
    ax = axes[2]
    ax.plot(x, pdf(x, 0, 1), color=NAVY, lw=1.8)
    for k, c in ((2, "#C9D9EA"), (1, "#8FB3D3")):
        xx = x[(x >= -k) & (x <= k)]
        ax.fill_between(xx, pdf(xx, 0, 1), color=c)
    ax.annotate("", xy=(-1, 0.06), xytext=(1, 0.06), arrowprops=dict(arrowstyle="<->", color=INK_T, lw=1))
    ax.text(0, 0.085, r"$\mu \pm \sigma$：約 68%", ha="center", fontsize=8.5)
    ax.annotate("", xy=(-2, 0.015), xytext=(2, 0.015), arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
    ax.text(2.15, 0.09, r"$\mu \pm 2\sigma$" "\n約 95%", fontsize=8.5, color=GRAY)
    ax.set_title(r"$\mathcal{N}(0, 1)$：面積が確率", fontsize=9.5)
    ax.set_xlabel(r"$x$"); ax.set_xlim(-4, 4); ax.set_ylim(0, 0.45); ax.grid(alpha=0.25)
    save(fig, "ch7_gaussian")


def fig_lln():
    """Running mean of die rolls (law of large numbers) and the 1/sqrt(n) spread."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))
    n = 1000
    ax = axes[0]
    for k in range(5):
        r = rng.integers(1, 7, n)
        ax.plot(np.arange(1, n + 1), np.cumsum(r) / np.arange(1, n + 1), lw=1.0, alpha=0.85)
    ax.axhline(3.5, color=INK_T, lw=1.0, ls="--")
    ax.text(n * 0.98, 1.25, r"破線：$\mathbb{E}[X] = 3.5$", ha="right", fontsize=9)
    ax.set_xscale("log"); ax.set_ylim(1, 6); ax.set_xlabel("サイコロを振った回数 $n$")
    ax.set_ylabel(r"標本平均 $\bar{X}_n$"); ax.set_title("標本平均は期待値に近づく（5系列）", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ns = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
    sd = [np.std(rng.integers(1, 7, (4000, k)).mean(axis=1)) for k in ns]
    ax.plot(ns, sd, "o", color=RED, label="シミュレーション（4000 回）")
    nn = np.logspace(0, np.log10(256), 100)
    ax.plot(nn, np.sqrt(35 / 12) / np.sqrt(nn), color=NAVY, lw=1.4, label=r"$\sigma/\sqrt{n}$（$\sigma^2 = 35/12$）")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("平均をとる回数 $n$")
    ax.set_ylabel(r"$\bar{X}_n$ の標準偏差"); ax.set_title(r"ばらつきは $1/\sqrt{n}$ で縮む", fontsize=9.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, which="both")
    save(fig, "ch7_lln")


def fig_coin_posterior():
    """Posterior of a coin's bias theta after n tosses (true theta = 0.7), two priors."""
    rng = np.random.default_rng(3)
    tosses = (rng.random(100) < 0.7).astype(int)
    th = np.linspace(0, 1, 501)
    priors = (("一様な事前分布", np.ones_like(th)),
              (r"「ほぼ公平」と信じる事前分布 $p(\theta) \propto \theta^{20}(1-\theta)^{20}$", th ** 20 * (1 - th) ** 20))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), sharey=False)
    cols = ("#B0B7BF", "#7F9CB8", "#4F7FA8", "#1F3A5F", RED)
    for ax, (name, prior) in zip(axes, priors):
        for c, n in zip(cols, (0, 3, 10, 30, 100)):
            k = tosses[:n].sum()
            post = prior * th ** k * (1 - th) ** (n - k)
            post /= np.trapezoid(post, th) if hasattr(np, "trapezoid") else np.trapz(post, th)
            ax.plot(th, post, color=c, lw=1.6, label=f"$n = {n}$（表 {k} 回）")
        if ax is axes[1]:                      # the Beta(21, 21) prior is almost N(0.5, 0.076^2)
            sd = np.sqrt(21 * 21 / (42 ** 2 * 43))
            ax.plot(th, np.exp(-(th - 0.5) ** 2 / (2 * sd ** 2)) / np.sqrt(2 * np.pi * sd ** 2),
                    color=GRAY, lw=1.0, ls=":", label=r"参考：$\mathcal{N}(0.5,\ 0.076^2)$")
        ax.axvline(0.7, color=INK_T, lw=0.9, ls="--")
        ax.text(0.71, ax.get_ylim()[1] * 0.92, r"真の $\theta = 0.7$", fontsize=8)
        ax.set_title(name, fontsize=9.5); ax.set_xlabel(r"表の出る確率 $\theta$")
        ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"事後分布 $p(\theta \mid D)$")
    save(fig, "ch7_coin_posterior")


def fig_coin_likelihood():
    """Why theta^k (1-theta)^(n-k) is the likelihood: (left) the probability of one
    sequence is a product along a tree path; (middle) theta fixed -> a distribution
    over the 8 sequences (sums to 1); (right) data fixed -> a function of theta (the
    likelihood function; it does not integrate to 1)."""
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3), gridspec_kw=dict(width_ratios=[1.0, 1.1, 1]))
    # ---- left: tree for three tosses, path 表,表,裏 highlighted
    ax = axes[0]
    def node(x, y, text, hl=False, fs=8.5):
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=RED if hl else INK_T,
                fontweight="bold" if hl else "normal",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F9DDD8" if hl else "#FFFFFF",
                          ec=RED if hl else GRAY, lw=1.1 if hl else 0.8))
    def edge(p, q, label, hl=False, above=True, dx=0.0):
        c = RED if hl else GRAY
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-", color=c, lw=1.6 if hl else 0.8,
                                                        shrinkA=12, shrinkB=12))
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + (0.18 if above else -0.32), label,
                ha="center", fontsize=8.5, color=c)
    node(0, 0, "開始")
    node(1.6, 1.0, "表", hl=True); node(1.6, -1.0, "裏")
    edge((0, 0), (1.6, 1.0), r"$\theta$", hl=True)
    edge((0, 0), (1.6, -1.0), r"$1-\theta$", above=False, dx=-0.15)
    node(3.2, 1.6, "表", hl=True); node(3.2, 0.4, "裏")
    edge((1.6, 1.0), (3.2, 1.6), r"$\theta$", hl=True)
    edge((1.6, 1.0), (3.2, 0.4), r"$1-\theta$", above=False, dx=-0.1)
    node(3.2, -0.4, "表", fs=8); node(3.2, -1.6, "裏", fs=8)
    edge((1.6, -1.0), (3.2, -0.4), ""); edge((1.6, -1.0), (3.2, -1.6), "")
    node(4.8, 1.9, "表"); node(4.8, 1.2, "裏", hl=True)
    edge((3.2, 1.6), (4.8, 1.9), r"$\theta$", dx=-0.3); edge((3.2, 1.6), (4.8, 1.2), r"$1-\theta$", hl=True, above=False, dx=-0.35)
    for y0, ys in ((0.4, (0.6, -0.1)), (-0.4, (-0.7, -1.3)), (-1.6, (-1.9, -2.5))):
        for y in ys:
            edge((3.2, y0), (4.8, y), "")
            ax.plot(4.8, y, marker="o", ms=3, color=GRAY)
    ax.text(5.5, 1.55, r"$\theta \times \theta \times (1-\theta)$" "\n" r"$= \theta^2(1-\theta)$",
            ha="left", va="center", fontsize=10, color=RED)
    ax.text(3.3, 2.55, r"「表, 表, 裏」の確率は枝の確率の積" "\n" r"（$\theta$ を条件とした独立性）",
            ha="center", fontsize=9)
    ax.set_xlim(-0.5, 7.6); ax.set_ylim(-2.8, 3.1); ax.axis("off")
    # ---- middle: theta = 0.7 fixed, distribution over the 8 sequences
    ax = axes[1]
    seqs = [("表表表", 3), ("表表裏", 2), ("表裏表", 2), ("裏表表", 2), ("表裏裏", 1), ("裏表裏", 1), ("裏裏表", 1), ("裏裏裏", 0)]
    t = 0.7
    probs = [t ** k * (1 - t) ** (3 - k) for _, k in seqs]
    cols = [RED if nm == "表表裏" else "#8FB3D3" for nm, _ in seqs]
    ax.bar(range(8), probs, color=cols, edgecolor=NAVY, lw=0.6, width=0.7)
    for i, pr in enumerate(probs):
        ax.text(i, pr + 0.008, f"{pr:.3f}", ha="center", fontsize=6.0, color=RED if i == 1 else INK_T)
    ax.set_xticks(range(8)); ax.set_xticklabels([nm for nm, _ in seqs], fontsize=7.5, rotation=45)
    ax.set_ylim(0, 0.44); ax.set_ylabel(r"$p(D \mid \theta = 0.7)$")
    ax.set_title(r"$\theta = 0.7$ を固定：結果 $D$ の確率分布（合計 $1$）", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    # ---- right: data fixed, likelihood as a function of theta
    ax = axes[2]
    th = np.linspace(0, 1, 401)
    L = th ** 2 * (1 - th)
    ax.plot(th, L, color=NAVY, lw=1.8, label=r"$L(\theta) = \theta^2(1-\theta)$")
    ax.fill_between(th, L, color="#8FB3D3", alpha=0.35)
    for tt, lab, dy in ((0.2, "0.032", 0.012), (0.5, "0.125", 0.012), (0.7, "0.147", 0.012)):
        v = tt ** 2 * (1 - tt)
        ax.plot(tt, v, "o", color=RED, ms=5)
        ax.text(tt, v + dy, lab, ha="center", fontsize=8, color=RED)
    ax.axvline(2 / 3, color=GRAY, lw=0.9, ls="--")
    ax.text(0.655, 0.006, r"最大：$\theta = 2/3$", fontsize=8, color=INK_T, ha="right")
    ax.text(0.02, 0.118, r"面積 $\int_0^1 L\,d\theta = 1/12$" "\n" r"（$\theta$ の確率分布ではない）", fontsize=7.5, va="top")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.2); ax.set_xlabel(r"表の出る確率 $\theta$")
    ax.set_ylabel(r"$p(D \mid \theta)$"); ax.set_title(r"データ「表, 表, 裏」を固定：$\theta$ の関数（尤度関数）", fontsize=9)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)
    save(fig, "ch7_coin_likelihood")


def fig_coin_update():
    """Toss-by-toss Bayesian update of the coin's bias: for each of the first six
    tosses (same random sequence as fig_coin_posterior), the prior for that step
    (= previous posterior), the likelihood factor theta or 1-theta, and the new
    normalised posterior."""
    rng = np.random.default_rng(3)
    tosses = (rng.random(100) < 0.7).astype(int)[:6]
    th = np.linspace(0, 1, 501)
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.0), sharex=True, sharey=True)
    prior = np.ones_like(th)
    k = 0
    for i, (ax, x) in enumerate(zip(axes.ravel(), tosses), start=1):
        lik = th if x == 1 else 1 - th
        post = prior * lik
        post = post / integ(post, th)
        k += x
        ax.plot(th, prior, color=GRAY, lw=1.4, ls="--", label="この回の事前分布（前回の事後分布）")
        ax.plot(th, lik, color=RED, lw=1.2, ls=":", label=r"尤度 $p(x_i \mid \theta)$（$\theta$ または $1-\theta$）")
        ax.plot(th, post, color=NAVY, lw=2.0, label="事後分布（積を正規化）")
        ax.fill_between(th, post, color="#8FB3D3", alpha=0.3)
        ax.axvline(0.7, color=INK_T, lw=0.8, ls="-.", alpha=0.6)
        face = "表" if x == 1 else "裏"
        factor = r"\theta" if x == 1 else r"(1-\theta)"
        prev = r"p(\theta)" if i == 1 else r"p(\theta \mid x_{1:%d})" % (i - 1)
        ax.set_title(f"{i}回目：{face}　" + r"$p(\theta \mid x_{1:%d}) \propto %s \times %s$" % (i, factor, prev),
                     fontsize=8.5)
        ax.text(0.03, 2.95, r"累積：表 %d 回 / %d 回　$\propto \theta^{%d}(1-\theta)^{%d}$" % (k, i, k, i - k),
                fontsize=8, va="top")
        ax.grid(alpha=0.25)
        prior = post
    for ax in axes[1]:
        ax.set_xlabel(r"表の出る確率 $\theta$")
    for ax in axes[:, 0]:
        ax.set_ylabel("密度")
    axes[0, 0].set_xlim(0, 1); axes[0, 0].set_ylim(0, 3.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "ch7_coin_update.pdf", bbox_inches="tight")
    fig.savefig(OUT / "ch7_coin_update.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("  figures/ch7_coin_update.pdf + .png")


# ---------------------------------------------------------------- chapter 8
def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def _diag_gauss_logpdf(X, mu, var):
    """Log density of a diagonal-covariance Gaussian, summed over dimensions."""
    return np.sum(-0.5 * (X - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var), axis=-1)


def fig_gen_disc():
    """Generative (class-conditional densities) vs discriminative (boundary only) view of the same data."""
    rng = np.random.default_rng(8)
    n = 60
    mu0, var0 = np.array([-1.0, -0.6]), np.array([1.0, 0.5])
    mu1, var1 = np.array([1.3, 0.9]), np.array([0.5, 1.0])
    X0 = mu0 + rng.normal(size=(n, 2)) * np.sqrt(var0)
    X1 = mu1 + rng.normal(size=(n, 2)) * np.sqrt(var1)
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(n), np.ones(n)]
    gx, gy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-3.5, 3.5, 200))
    G = np.stack([gx, gy], axis=-1)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    # left: generative, fitted class-conditional Gaussians (naive Bayes: diagonal covariance)
    ax = axes[0]
    for Xc, c, name in ((X0, BLUE, "$y = 0$"), (X1, RED, "$y = 1$")):
        m, v = Xc.mean(0), Xc.var(0)
        dens = np.exp(_diag_gauss_logpdf(G, m, v))
        ax.contour(gx, gy, dens, levels=5, colors=c, linewidths=0.9, alpha=0.8)
        ax.scatter(Xc[:, 0], Xc[:, 1], s=12, color=c, label=f"{name} のデータ", zorder=4)
    lp = _diag_gauss_logpdf(G, X1.mean(0), X1.var(0)) - _diag_gauss_logpdf(G, X0.mean(0), X0.var(0))
    ax.contour(gx, gy, lp, levels=[0.0], colors=INK_T, linewidths=1.6, linestyles="--")
    ax.set_title("生成モデル：各クラスの分布 $p(\\boldsymbol{x} \\mid y)$ と $P(y)$ を学ぶ", fontsize=9.5)
    ax.text(-3.8, 3.0, "等高線：学習した $p(\\boldsymbol{x} \\mid y)$\n破線：ベイズの定理で得た境界", fontsize=8, va="top")
    # right: discriminative, logistic regression fitted by gradient descent
    Xt = np.c_[np.ones(2 * n), X]
    w = np.zeros(3)
    for _ in range(3000):
        w -= 0.05 * Xt.T @ (_sigmoid(Xt @ w) - y) / (2 * n)
    P = _sigmoid(w[0] + w[1] * gx + w[2] * gy)
    ax = axes[1]
    ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
    ax.contour(gx, gy, P, levels=[0.5], colors=INK_T, linewidths=1.6)
    ax.scatter(X0[:, 0], X0[:, 1], s=12, color=BLUE, zorder=4)
    ax.scatter(X1[:, 0], X1[:, 1], s=12, color=RED, zorder=4)
    ax.set_title("判別モデル：$P(y \\mid \\boldsymbol{x})$（境界）を直接学ぶ", fontsize=9.5)
    ax.text(-3.8, 3.0, "濃淡：学習した $P(y = 1 \\mid \\boldsymbol{x})$\n実線：$P(y = 1 \\mid \\boldsymbol{x}) = 0.5$", fontsize=8, va="top")
    for ax in axes:
        ax.set_xlim(-4, 4); ax.set_ylim(-3.5, 3.5); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")
    save(fig, "ch8_gen_disc")


def fig_likelihood():
    """What p(x | y) means: fix the class, look at how often x appears; read it as a function of y at the observed x."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    # (a) discrete: inside each class, the share of mails containing the word
    ax = axes[0]; ax.set_axis_off(); ax.set_xlim(-0.4, 10.4); ax.set_ylim(-2.6, 10.6)
    for x0, name, n, k, c in ((0.6, "迷惑メール", 200, 120, RED), (5.4, "通常メール", 800, 40, BLUE)):
        wdt = 3.8; frac = k / n
        ax.add_patch(plt.Rectangle((x0, 0), wdt, 8, fc="white", ec=c, lw=1.6))
        ax.add_patch(plt.Rectangle((x0, 8 * (1 - frac)), wdt, 8 * frac, fc=c, alpha=0.45, ec="none"))
        ax.text(x0 + wdt / 2, 8.6, f"{name}\n（{n}通）", ha="center", va="bottom", fontsize=8.5, color=c)
        if frac > 0.15:
            ax.text(x0 + wdt / 2, 8 * (1 - frac) + 8 * frac / 2, f"「無料」あり\n{k}通", ha="center", va="center", fontsize=8)
        else:
            ax.text(x0 + wdt / 2, 8 * (1 - frac) - 0.3, f"「無料」あり\n{k}通", ha="center", va="top", fontsize=8)
        ax.text(x0 + wdt / 2, -0.5, f"$p($無料あり$\\mid$ {name[:2]}$)$\n$= {k}/{n} = {frac:.2f}$", ha="center", va="top", fontsize=8.5, color=c)
    ax.set_title("(a) クラスを固定し、その中で $x$ の割合を見る", fontsize=9.5)
    # (b) continuous: heights of the two class densities at the observed x
    ax = axes[1]
    x = np.linspace(0, 10, 400); xo = 6.0
    pdf = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)
    h1 = np.exp(-(xo - 7) ** 2 / (2 * 1.2 ** 2)) / np.sqrt(2 * np.pi * 1.2 ** 2)
    h0 = np.exp(-(xo - 3) ** 2 / (2 * 1.5 ** 2)) / np.sqrt(2 * np.pi * 1.5 ** 2)
    ax.plot(x, pdf(7, 1.2), color=RED, lw=1.8, label="$p(x \\mid y=$迷惑$)$")
    ax.plot(x, pdf(3, 1.5), color=BLUE, lw=1.8, label="$p(x \\mid y=$通常$)$")
    ax.axvline(xo, color=INK_T, lw=1.0, ls="--")
    ax.plot([xo, xo], [0, h1], color=RED, lw=3, alpha=0.6); ax.plot([xo, xo], [0, h0], color=BLUE, lw=3, alpha=0.6)
    ax.plot(xo, h1, "o", color=RED, ms=5); ax.plot(xo, h0, "o", color=BLUE, ms=5)
    ax.annotate(f"尤度 {h1:.2f}", xy=(xo, h1), xytext=(xo + 0.5, h1 + 0.04), fontsize=8.5, color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.6))
    ax.annotate(f"尤度 {h0:.2f}", xy=(xo, h0), xytext=(xo + 0.5, h0 + 0.06), fontsize=8.5, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.text(xo, -0.045, "観測した $x$", ha="center", fontsize=8.5)
    ax.set_ylim(-0.06, 0.42); ax.set_xlabel("連続な特徴 $x$（例：本文中の「!」の個数）"); ax.set_ylabel("密度")
    ax.set_title("(b) 観測した $x$ での各クラスの密度の高さ", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25)
    # (c) likelihood x prior -> posterior for the discrete example
    ax = axes[2]
    cats = ["尤度\n$p(x \\mid y)$", "× 事前\n$P(y)$", "= 積\n$p(x \\mid y)P(y)$", "÷ 0.16 = 事後\n$P(y \\mid x)$"]
    spam = [0.60, 0.20, 0.12, 0.75]; ham = [0.05, 0.80, 0.04, 0.25]
    xs = np.arange(4); wdt = 0.36
    ax.bar(xs - wdt / 2, spam, wdt, color=RED, alpha=0.75, label="迷惑")
    ax.bar(xs + wdt / 2, ham, wdt, color=BLUE, alpha=0.75, label="通常")
    for i, (a, b) in enumerate(zip(spam, ham)):
        ax.text(i - wdt / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8); ax.text(i + wdt / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(cats, fontsize=8); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25, axis="y")
    ax.set_title("(c) 「無料」ありのメール：尤度 × 事前 → 事後", fontsize=9.5); ax.legend(fontsize=8, loc="upper right")
    save(fig, "ch8_likelihood")


def fig_naive_graph():
    """Dependency graph of naive Bayes and the number of parameters per class with/without the assumption."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]; ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
    ax.add_patch(plt.Circle((5, 4.2), 0.55, fc="#FBE3E0", ec=RED, lw=1.4))
    ax.text(5, 4.2, "$y$", ha="center", va="center", fontsize=12)
    ax.text(6.0, 4.55, "クラス（迷惑／通常）", fontsize=8.5, va="center")
    xs = [1.2, 3.1, 5.0, 6.9, 8.8]
    labels = ["$x_1$", "$x_2$", "$x_3$", "$\\cdots$", "$x_d$"]
    for xc, lb in zip(xs, labels):
        if lb == "$\\cdots$":
            ax.text(xc, 1.3, lb, ha="center", va="center", fontsize=12); continue
        ax.add_patch(plt.Circle((xc, 1.3), 0.5, fc="#E3ECF5", ec=NAVY, lw=1.4))
        ax.text(xc, 1.3, lb, ha="center", va="center", fontsize=11)
        ax.annotate("", xy=(xc, 1.85), xytext=(5, 3.65), arrowprops=dict(arrowstyle="->", color=INK_T, lw=1.1))
    ax.text(5, 0.35, "各単語の有無。$y$ が決まれば互いに独立（矢印は $y$ からだけ）", ha="center", fontsize=8.5)
    ax.set_title("条件付き独立の仮定（$p(\\boldsymbol{x} \\mid y) = \\prod_j p(x_j \\mid y)$）", fontsize=9.5)
    ax = axes[1]
    d = np.arange(1, 21)
    ax.semilogy(d, 2.0 ** d - 1, color=RED, lw=1.8, marker="o", ms=3, label="仮定なし：$2^d - 1$ 個")
    ax.semilogy(d, d, color=NAVY, lw=1.8, marker="s", ms=3, label="ナイーブベイズ：$d$ 個")
    ax.axhline(1000, color=GRAY, ls=":", lw=1.0); ax.text(1.2, 1300, "訓練データ 1000 通", fontsize=8, color=GRAY)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("単語の数 $d$"); ax.set_ylabel("1クラスあたりのパラメータ数")
    ax.set_title("パラメータ数の比較", fontsize=9.5); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25, which="both")
    save(fig, "ch8_naive_graph")


# word table shared by the text (Table 8.1) and the figure
_WORDS = ["無料", "当選", "会議", "資料", "本日"]
_TH_SPAM = np.array([0.60, 0.40, 0.05, 0.10, 0.30])
_TH_HAM = np.array([0.05, 0.02, 0.50, 0.40, 0.30])
_PRIOR_SPAM = 0.20


def fig_spam_weights():
    """Waterfall chart: log-odds of 'spam' accumulated word by word for two example mails.

    Each band is one term of a(x) = log P(1)/P(0) + sum_j log p(x_j|1)/p(x_j|0): it starts at the
    running total so far and its height is that term; red = positive (spam-ward), blue = negative."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    mails = (("メールA：無料・当選・本日 を含む", np.array([1, 1, 0, 0, 1])),
             ("メールB：無料・会議・資料 を含む", np.array([1, 0, 1, 1, 0])))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for k, (ax, (title, x)) in enumerate(zip(axes, mails)):
        contrib = np.where(x == 1, np.log(_TH_SPAM / _TH_HAM), np.log((1 - _TH_SPAM) / (1 - _TH_HAM)))
        prior = np.log(_PRIOR_SPAM / (1 - _PRIOR_SPAM))
        steps = np.r_[prior, contrib]
        names = ["事前\n$\\log\\frac{0.2}{0.8}$"] + [f"{w}\n{'あり' if xi else 'なし'}" for w, xi in zip(_WORDS, x)]
        cum = np.cumsum(steps)
        base = np.r_[0, cum[:-1]]
        cols = [RED if s > 0 else BLUE for s in steps]
        ax.bar(range(len(steps)), steps, bottom=base, color=cols, alpha=0.8, width=0.55, edgecolor=INK_T, lw=0.5)
        for i in range(len(steps) - 1):                     # the end of one band is the start of the next
            ax.plot([i + 0.275, i + 1 - 0.275], [cum[i], cum[i]], color=INK_T, ls=":", lw=0.9)
        ax.axhline(0, color=INK_T, lw=0.9)
        for i, (s, c, b) in enumerate(zip(steps, cum, base)):
            if abs(s) < 1e-9:                             # weight 0: no band, just a mark
                ax.text(i, c + 0.15, "0", ha="center", va="bottom", fontsize=7.5, color=GRAY, fontweight="bold")
                continue
            ax.text(i + 0.36, (b + c) / 2, f"{s:+.2f}", ha="left", va="center", fontsize=7.5,
                    color=RED if s > 0 else BLUE, fontweight="bold")
        pr = _sigmoid(cum[-1])
        ax.annotate(f"合計 $a = {cum[-1]:+.2f}$\n$P($迷惑$ \\mid \\boldsymbol{{x}}) = \\frac{{1}}{{1+e^{{-a}}}} = {pr:.3f}$",
                    xy=(len(steps) - 1 + 0.275, cum[-1]), xytext=(len(steps) - 0.55, cum[-1] + (1.4 if cum[-1] > 0 else -1.4)),
                    fontsize=8, ha="right", va="bottom" if cum[-1] > 0 else "top",
                    arrowprops=dict(arrowstyle="-", color=INK_T, lw=0.7),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, lw=0.6))
        ax.set_xticks(range(len(steps))); ax.set_xticklabels(names, fontsize=7.5)
        ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.25, axis="y"); ax.set_ylim(-7.4, 8.4); ax.set_xlim(-0.6, len(steps) - 0.2)
        ax.text(0.02, 0.97, "正なら迷惑メール寄り", transform=ax.transAxes, fontsize=8, va="top", color=RED)
        ax.text(0.02, 0.03, "負なら通常メール寄り", transform=ax.transAxes, fontsize=8, va="bottom", color=BLUE)
        if k == 0:
            ax.annotate("帯の高さ = その単語の証拠の重さ\n「無料あり」$= \\log\\frac{0.60}{0.05} = +2.48$（表8.1）",
                        xy=(1.275, (base[1] + cum[1]) / 2), xytext=(1.9, -3.6), fontsize=7.5, ha="left", va="top",
                        arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, lw=0.6))
            ax.annotate("出発点：\n事前の対数オッズ", xy=(0, cum[0]), xytext=(0, -3.4), fontsize=7.5, ha="center", va="top",
                        arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8))
    axes[0].set_ylabel("迷惑メールの対数オッズ $a(\\boldsymbol{x})$\n（左から順に足した途中の値）")
    handles = [Patch(fc=RED, alpha=0.8, ec=INK_T, lw=0.5, label="迷惑寄りの証拠（上へ積む）"),
               Patch(fc=BLUE, alpha=0.8, ec=INK_T, lw=0.5, label="通常寄りの証拠（下へ積む）"),
               Line2D([], [], color=INK_T, ls=":", lw=0.9, label="前の帯の終わり ＝ 次の帯の始まり")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.27)
    save(fig, "ch8_spam_weights")


def fig_loglik():
    """Bernoulli likelihood and log-likelihood for n = 10, k = 7: same maximiser, log is concave."""
    th = np.linspace(0.001, 0.999, 500); n, k = 10, 7
    lik = th ** k * (1 - th) ** (n - k); ll = k * np.log(th) + (n - k) * np.log(1 - th)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    axes[0].plot(th, lik, color=NAVY, lw=1.8); axes[0].set_title("尤度 $p(D \\mid \\theta) = \\theta^{7}(1-\\theta)^{3}$", fontsize=9.5)
    axes[0].set_ylabel("尤度"); axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1].plot(th, ll, color=RED, lw=1.8); axes[1].set_title("対数尤度 $\\ell(\\theta) = 7\\log\\theta + 3\\log(1-\\theta)$", fontsize=9.5)
    axes[1].set_ylabel("対数尤度"); axes[1].set_ylim(-25, 0)
    for ax in axes:
        ax.axvline(0.7, color=INK_T, ls="--", lw=0.9); ax.set_xlabel("$\\theta$"); ax.grid(alpha=0.25)
        ax.text(0.71, ax.get_ylim()[0] + 0.08 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "$\\hat{\\theta} = k/n = 0.7$", fontsize=8.5)
    axes[1].text(0.05, -3, "上に凸（凹関数）：\n極大点は一つ", fontsize=8.5, va="top")
    save(fig, "ch8_loglik")


def fig_smoothing():
    """Zero-frequency problem (k = 0) and how a Beta(2, 2) prior / Laplace smoothing fixes it."""
    th = np.linspace(0.001, 0.999, 500)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax = axes[0]; n, k = 3, 0
    ll = k * np.log(th) + (n - k) * np.log(1 - th)
    lpost = ll + np.log(th) + np.log(1 - th)          # + log Beta(2,2) prior (up to const)
    ax.plot(th, ll, color=RED, lw=1.8, label="対数尤度 $3\\log(1-\\theta)$（最大は $\\theta = 0$）")
    ax.plot(th, lpost, color=NAVY, lw=1.8, label="対数事後 ＝ 対数尤度 ＋ $\\log\\theta + \\log(1-\\theta)$")
    ax.axvline(0.2, color=NAVY, ls="--", lw=0.9)
    ax.annotate("最大点 $\\hat{\\theta}_{\\mathrm{MAP}} = \\frac{0+1}{3+2} = 0.2$\n（内側に移った）", xy=(0.2, -2.5), xytext=(0.33, -4.6),
                fontsize=8.5, color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("最尤推定の最大点は端 $\\theta = 0$", xy=(0.0, 0.0), xytext=(0.12, 0.0), fontsize=8.5, color=RED, va="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_ylim(-10, 1.0); ax.set_xlabel("$\\theta$"); ax.set_ylabel("対数尤度 / 対数事後確率（定数を除く）")
    ax.set_title("3通とも単語なし（$n = 3$、$k = 0$）", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left"); ax.grid(alpha=0.25)
    ax = axes[1]
    rng = np.random.default_rng(5); theta_true = 0.1
    xs = (rng.random(300) < theta_true).astype(int)
    nn = np.arange(1, 301); kk = np.cumsum(xs)
    ax.plot(nn, kk / nn, color=RED, lw=1.4, label="最尤推定 $k/n$")
    ax.plot(nn, (kk + 1) / (nn + 2), color=NAVY, lw=1.4, label="ラプラス平滑化 $(k+1)/(n+2)$")
    ax.axhline(theta_true, color=INK_T, ls="--", lw=0.9); ax.text(1.15, theta_true + 0.015, "真の値 $\\theta = 0.1$", fontsize=8.5)
    first = int(np.argmax(xs)) + 1
    ax.annotate(f"最初の {first - 1} 通は 0 回 → 最尤推定は 0", xy=(first - 1, 0), xytext=(4.5, 0.52), fontsize=8,
                arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.9))
    ax.annotate("跳ね上がり＝単語を含む\nメールが来た（$k$ が 1 増える）\nその後は $n$ が増えるぶん下がる", xy=(first, kk[first - 1] / first),
                xytext=(1.05, 0.84), fontsize=8, va="top", arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8))
    ax.annotate("$n = 1$ でも $(0+1)/(1+2) = 0.33$", xy=(1, 1 / 3), xytext=(1.5, 0.42), fontsize=8, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.set_xscale("log"); ax.set_xlabel("観測したメールの数 $n$（対数目盛）"); ax.set_ylabel("$\\theta$ の推定値")
    ax.set_ylim(-0.02, 0.86); ax.set_title("データが増えると両者は一致する", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper right", handlelength=1.2); ax.grid(alpha=0.25, which="both")
    save(fig, "ch8_smoothing")


def fig_mle_map_bayes():
    """Three stances on a parameter: MLE (no distribution), MAP (distribution, then mode), Bayes (keep distribution)."""
    from scipy.stats import beta as beta_dist
    n, k, a, b = 10, 2, 2, 2
    th = np.linspace(0.001, 0.999, 600)
    lik = th ** k * (1 - th) ** (n - k); lik = lik / lik.max()
    prior = beta_dist(a, b).pdf(th)
    post = beta_dist(k + a, n - k + b)
    mle = k / n; mapv = (k + a - 1) / (n + a + b - 2); mean = (k + a) / (n + a + b)
    lo, hi = post.ppf(0.025), post.ppf(0.975)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharex=True)
    # (a) MLE: likelihood is a function of theta, not a distribution over theta
    ax = axes[0]
    ax.plot(th, lik, color=RED, lw=1.8, label="尤度 $L(\\theta)$（最大値で割った）")
    ax.axvline(mle, color=RED, ls="--", lw=1.0)
    ax.plot(mle, 1.0, "o", color=RED, ms=6)
    ax.text(mle + 0.03, 0.97, f"$\\hat{{\\theta}}_{{\\mathrm{{MLE}}}} = k/n = {mle:.2f}$", fontsize=8.5, color=RED, va="top")
    ax.text(0.98, 0.55, "$\\theta$ は定数\n分布を置かない\n尤度の最大点を選ぶ", fontsize=8.5, ha="right", va="center", color=INK_T)
    ax.set_title("(a) 最尤推定", fontsize=10); ax.set_ylabel("尤度（相対値）")
    ax.set_ylim(0, 1.15); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)
    # (b) MAP: put a prior on theta, take the mode of the posterior
    ax = axes[1]
    ax.plot(th, prior, color=GRAY, lw=1.4, ls="--", label="事前分布 $\\mathrm{Beta}(2, 2)$")
    ax.plot(th, post.pdf(th), color=NAVY, lw=1.8, label="事後分布 $\\mathrm{Beta}(2{+}2,\\, 8{+}2) = \\mathrm{Beta}(4, 10)$")
    ax.axvline(mapv, color=NAVY, ls="--", lw=1.0)
    ax.plot(mapv, post.pdf(mapv), "o", color=NAVY, ms=6)
    ax.text(mapv + 0.03, post.pdf(mapv) + 0.15, f"$\\hat{{\\theta}}_{{\\mathrm{{MAP}}}} = \\frac{{4-1}}{{4+10-2}} = {mapv:.2f}$", fontsize=8.5, color=NAVY, va="bottom")
    ax.axvline(mle, color=RED, ls=":", lw=0.9); ax.text(mle - 0.02, 4.0, "最尤", fontsize=7.5, color=RED, ha="right")
    ax.text(0.98, 1.9, "$\\theta$ は確率変数\n分布を置くが\n最頻値1点に潰す", fontsize=8.5, ha="right", va="center", color=INK_T)
    ax.set_title("(b) MAP推定", fontsize=10); ax.set_ylabel("密度")
    ax.set_ylim(0, 5.3); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)
    # (c) Bayes: keep the whole posterior (mean, spread, predictive)
    ax = axes[2]
    mask = (th >= lo) & (th <= hi)
    ax.fill_between(th[mask], 0, post.pdf(th[mask]), color=NAVY, alpha=0.18, label=f"95%区間 [{lo:.2f}, {hi:.2f}]")
    ax.plot(th, post.pdf(th), color=NAVY, lw=1.8, label="事後分布 $\\mathrm{Beta}(4, 10)$")
    ax.axvline(mean, color=GREEN, ls="--", lw=1.2)
    ax.text(mean + 0.03, 3.95, f"事後平均 $= \\frac{{4}}{{4+10}} = {mean:.2f}$\n（事後予測確率）", fontsize=8.5, color=GREEN, va="top")
    ax.axvline(mle, color=RED, ls=":", lw=0.9); ax.text(mle - 0.02, 4.0, "最尤", fontsize=7.5, color=RED, ha="right")
    ax.text(0.98, 1.9, "$\\theta$ は確率変数\n分布のまま使う\n（平均・幅・予測）", fontsize=8.5, ha="right", va="center", color=INK_T)
    ax.set_title("(c) ベイズ推定", fontsize=10); ax.set_ylabel("密度")
    ax.set_ylim(0, 5.3); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)
    for ax in axes:
        ax.set_xlabel("$\\theta$"); ax.set_xlim(0, 1)
    fig.suptitle(f"単語を {n} 通中 {k} 通で観測（$n = {n}$、$k = {k}$、尤度 $\\theta^{{{k}}}(1-\\theta)^{{{n-k}}}$）：パラメータ $\\theta$ をどう扱うか", fontsize=10, y=1.02)
    save(fig, "ch8_mle_map_bayes")

def fig_gauss_nb():
    """Gaussian naive Bayes: shared variance gives a linear boundary, class-specific variance a quadratic one."""
    rng = np.random.default_rng(11); n = 70
    gx, gy = np.meshgrid(np.linspace(-3.5, 6, 220), np.linspace(-3.5, 5.5, 220)); G = np.stack([gx, gy], axis=-1)
    cases = (("分散がクラス間で共通：境界は直線", np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([2.8, 1.8]), np.array([1.0, 1.0])),
             ("分散がクラスで異なる：境界は2次曲線", np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([2.8, 1.8]), np.array([0.25, 2.5])))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, (title, m0, v0, m1, v1) in zip(axes, cases):
        X0 = m0 + rng.normal(size=(n, 2)) * np.sqrt(v0); X1 = m1 + rng.normal(size=(n, 2)) * np.sqrt(v1)
        for Xc, c in ((X0, BLUE), (X1, RED)):
            m, v = Xc.mean(0), Xc.var(0)
            ax.contour(gx, gy, np.exp(_diag_gauss_logpdf(G, m, v)), levels=4, colors=c, linewidths=0.9, alpha=0.8)
            ax.scatter(Xc[:, 0], Xc[:, 1], s=11, color=c, zorder=4)
            ax.plot(m[0], m[1], marker="x", color=c, ms=9, mew=2, zorder=5)
        lp = _diag_gauss_logpdf(G, X1.mean(0), X1.var(0)) - _diag_gauss_logpdf(G, X0.mean(0), X0.var(0))
        ax.contour(gx, gy, lp, levels=[0.0], colors=INK_T, linewidths=1.8)
        ax.set_title(title, fontsize=9.5); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.grid(alpha=0.25)
        ax.set_xlim(-3.5, 6); ax.set_ylim(-3.5, 5.5)
    axes[0].text(5.8, -3.3, "点：訓練データ（青 $y=0$、赤 $y=1$）、×：各クラスの平均（最尤推定）\n細線：学習した $p(\\boldsymbol{x} \\mid y)$ の等高線（軸に沿った楕円＝条件付き独立）\n太線：決定境界 $P(y=1 \\mid \\boldsymbol{x}) = 0.5$（左右どちらも同じ約束）",
                 fontsize=7.5, va="bottom", ha="right", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, lw=0.6))
    axes[1].annotate("赤は $x_1$ 方向の分散が小さい。赤の平均から\n離れると裾の広い青の密度が再び上回り、\n右にも境界が現れる（赤の領域は2本の間）", xy=(4.65, 2.6), xytext=(-3.3, 5.3),
                     fontsize=7, va="top", ha="left", arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8),
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, lw=0.6))
    save(fig, "ch8_gauss_nb")


def fig_sigmoid():
    """From two 1-D Gaussians (shared variance) to a linear log-odds and a sigmoid posterior."""
    x = np.linspace(-4, 6, 500); m0, m1, s2 = 0.0, 2.0, 1.0; pi1 = 0.5
    g = lambda m: np.exp(-(x - m) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    a = (m1 - m0) / s2 * x + (m0 ** 2 - m1 ** 2) / (2 * s2) + np.log(pi1 / (1 - pi1))
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.7))
    ax = axes[0]
    ax.plot(x, (1 - pi1) * g(m0), color=BLUE, lw=1.8, label="$p(x \\mid y=0)P(y=0)$"); ax.plot(x, pi1 * g(m1), color=RED, lw=1.8, label="$p(x \\mid y=1)P(y=1)$")
    ax.set_title("各クラスの密度 × 事前確率", fontsize=9.5); ax.legend(fontsize=7, loc="center left"); ax.set_ylabel("密度")
    ax.text(0.98, 0.36, "$\\mu_0 = 0$、$\\mu_1 = 2$\n$\\sigma^2 = 1$、$\\pi = 0.5$", transform=ax.transAxes, fontsize=7.5, ha="right", va="top")
    ax.annotate("交点 $x = 1$\n（破線＝決定境界）", xy=(1.0, 0.123), xytext=(2.7, 0.17), fontsize=7.5, va="center",
                arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8))
    ax = axes[1]
    ax.plot(x, a, color=NAVY, lw=1.8); ax.axhline(0, color=INK_T, lw=0.9)
    ax.set_title("対数オッズ $a(x) = \\log\\frac{P(y=1 \\mid x)}{P(y=0 \\mid x)}$", fontsize=9.5); ax.set_ylabel("$a(x)$")
    ax.text(-3.8, 4.5, "分散が共通なら\n$x$ の1次式 $wx + b$", fontsize=8.5, va="top")
    ax.text(1.15, -4.0, "$a = 0$ ⇔ 2クラスの\n事後確率が等しい", fontsize=7.5, va="top")
    ax = axes[2]
    ax.plot(x, _sigmoid(a), color=RED, lw=1.8); ax.axhline(0.5, color=INK_T, lw=0.9, ls=":")
    ax.set_title("事後確率 $P(y=1 \\mid x) = \\sigma(a(x))$", fontsize=9.5); ax.set_ylabel("$P(y=1 \\mid x)$"); ax.set_ylim(-0.03, 1.03)
    ax.text(-3.8, 0.9, "シグモイド関数", fontsize=8.5, va="top")
    ax.text(-3.8, 0.53, "点線：$P = 0.5$", fontsize=7.5, va="bottom")
    ax.text(1.15, 0.05, "破線：$x = 1$ で\n$\\sigma(0) = 0.5$", fontsize=7.5, va="bottom")
    for ax in axes:
        ax.axvline((m0 + m1) / 2, color=GRAY, ls="--", lw=0.9); ax.set_xlabel("$x$"); ax.grid(alpha=0.25)
    save(fig, "ch8_sigmoid")


# ---------------------------------------------------------------- chapter 9
def _npdf(x, m, v):
    return np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)


def fig_noise_model():
    """Linear regression as a probabilistic model; the noise distribution decides the loss."""
    rng = np.random.default_rng(5)
    w0, w1, s = 0.6, 0.7, 0.45
    x = rng.uniform(0.2, 4.8, 22); y = w0 + w1 * x + rng.normal(0, s, x.size)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    xs = np.linspace(0, 5.6, 100)
    ax.plot(xs, w0 + w1 * xs, color=NAVY, lw=1.8, label=r"平均 $\boldsymbol{w}^\top\tilde{\boldsymbol{x}}$（直線）")
    ax.scatter(x, y, s=16, color=INK_T, zorder=5, label="観測データ $(x_i, y_i)$")
    for k, xc in enumerate([1.0, 2.6, 4.2]):
        yy = np.linspace(-3 * s, 3 * s, 200); mu = w0 + w1 * xc
        dens = _npdf(yy, 0, s ** 2) * 0.85
        ax.fill_betweenx(mu + yy, xc, xc + dens, color=RED, alpha=0.25, lw=0)
        ax.plot(xc + dens, mu + yy, color=RED, lw=1.2, label=r"$y$ の密度 $\mathcal{N}(y \mid \boldsymbol{w}^\top\tilde{\boldsymbol{x}}, \sigma^2)$" if k == 0 else None)
        ax.plot([xc, xc], [mu - 3 * s, mu + 3 * s], color=RED, lw=0.6)
    xc, mu = 4.2, w0 + w1 * 4.2
    ax.annotate("", xy=(xc - 0.12, mu + s), xytext=(xc - 0.12, mu), arrowprops=dict(arrowstyle="<->", color=INK_T, lw=0.8))
    ax.text(xc - 0.2, mu + s / 2, r"$\sigma$", fontsize=9, ha="right", va="center")
    ax.text(0.15, 4.9, "同じ $x$ でも $y$ は毎回ばらつく。\nばらつき方（山の幅 $\\sigma$）は\nどの $x$ でも同じと仮定する", fontsize=7.5, va="top")
    ax.set_xlim(0, 5.6); ax.set_ylim(-0.6, 5.0); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title("線形回帰の確率モデル $y = \\boldsymbol{w}^\\top\\tilde{\\boldsymbol{x}} + \\varepsilon$", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower right")
    r = np.linspace(-3.2, 3.2, 600); bb = 1 / np.sqrt(2)
    ax = axes[1]
    ax.plot(r, _npdf(r, 0, 1), color=NAVY, lw=1.8, label=r"正規分布 $\mathcal{N}(0, 1)$")
    ax.plot(r, np.exp(-np.abs(r) / bb) / (2 * bb), color=RED, lw=1.8, ls="--", label=r"ラプラス分布（分散 $1$）")
    ax.annotate("裾が重い：\n大きな外れも\n起こりうる", xy=(2.6, 0.02), xytext=(1.25, 0.33), fontsize=7.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_title("ノイズ $\\varepsilon$ の分布の仮定", fontsize=9.5); ax.set_xlabel("ノイズ $\\varepsilon$（＝残差 $y - \\boldsymbol{w}^\\top\\tilde{\\boldsymbol{x}}$）"); ax.set_ylabel("密度")
    ax.set_ylim(0, 0.95); ax.legend(fontsize=7, loc="upper left")
    ax = axes[2]
    ax.plot(r, r ** 2 / 2, color=NAVY, lw=1.8, label=r"正規分布 → 二乗誤差 $\varepsilon^2/(2\sigma^2)$")
    ax.plot(r, np.abs(r) / bb, color=RED, lw=1.8, ls="--", label=r"ラプラス分布 → 絶対誤差 $|\varepsilon|/b$")
    ax.set_title("負の対数密度（定数を除く）＝損失", fontsize=9.5); ax.set_xlabel("残差 $\\varepsilon$"); ax.set_ylabel("1件あたりの損失")
    ax.set_ylim(0, 6.2); ax.legend(fontsize=7, loc="upper center")
    save(fig, "ch9_noise_model")


def fig_prior_post_1d():
    """One-parameter model y = w x + noise: prior x likelihood = posterior, for three settings."""
    x = np.array([1.0, 2.0]); y = np.array([1.0, 3.0]); s2 = 1.0
    w = np.linspace(-1.2, 2.8, 800)
    cases = [("(a) $\\tau^2 = 1$（$\\lambda = 1$）、データ2件", 1.0, 1),
             ("(b) 強い事前分布 $\\tau^2 = 0.1$（$\\lambda = 10$）", 0.1, 1),
             ("(c) $\\tau^2 = 1$ のままデータ8件", 1.0, 4)]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), sharex=True, sharey=True)
    for ax, (title, tau2, rep) in zip(axes, cases):
        d = rep * (x @ x); b = rep * (x @ y); ols = b / d; lam = s2 / tau2
        mp = b / (d + lam); pv = s2 / (d + lam)
        ax.plot(w, _npdf(w, 0, tau2), color=GRAY, lw=1.4, ls="--", label=r"事前分布 $\mathcal{N}(0, \tau^2)$")
        ax.plot(w, _npdf(w, ols, s2 / d), color=RED, lw=1.4, ls=":", label="尤度（面積 1 に正規化して表示）")
        ax.plot(w, _npdf(w, mp, pv), color=NAVY, lw=1.9, label="事後分布")
        ax.axvline(ols, color=RED, lw=0.8, ls=":"); ax.axvline(mp, color=NAVY, lw=0.9, ls="--"); ax.axvline(0, color=GRAY, lw=0.6)
        top = 1.95
        ax.text(ols + 0.04, top, f"最尤 {ols:.2f}", color=RED, fontsize=7.5, va="top", ha="left")
        ax.text(mp - 0.04, top, f"MAP {mp:.2f}", color=NAVY, fontsize=7.5, va="top", ha="right")
        ax.text(2.75, 1.72, f"精度：事前 {1 / tau2:g}\n　　　データ {d / s2:g}\n　　　事後 {1 / tau2 + d / s2:g}\n縮小率 {d / (d + lam):.2f}", fontsize=7.5, va="top", ha="right")
        ax.set_title(title, fontsize=9.5); ax.set_xlabel("$w$"); ax.set_ylim(0, 2.0); ax.set_xlim(-1.2, 2.8)
    axes[0].set_ylabel("密度")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.07), frameon=False)
    save(fig, "ch9_prior_post_1d")


def fig_map_contour():
    """Toy example A in the parameter plane: likelihood ellipses, prior circles, MAP point, posterior."""
    X, y = _toyA(); G, b = X.T @ X, X.T @ y
    w_star = np.linalg.solve(G, b); lam = 1.0
    S = np.linalg.inv(G + lam * np.eye(2)); w_map = S @ b
    g0 = np.linspace(-1.3, 2.3, 400); g1 = np.linspace(-1.3, 2.0, 400); W0, W1 = np.meshgrid(g0, g1)
    E = sum((y[k] - X[k, 0] * W0 - X[k, 1] * W1) ** 2 for k in range(3))
    R = W0 ** 2 + W1 ** 2
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    ax = axes[0]
    ax.contour(W0, W1, E, levels=[0.4, 1.0, 2.2, 4.0, 6.5, 10], colors=RED, linewidths=0.8)
    ax.scatter(*w_star, s=40, color=RED, zorder=6); ax.text(w_star[0] + 0.08, w_star[1] - 0.2, "最尤推定 $\\boldsymbol{w}^*$\n（尤度の頂上）", fontsize=7.5, color=RED, va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_title("尤度 $p(D \\mid \\boldsymbol{w})$ の等高線\n$-\\log$ は $\\|\\boldsymbol{y} - \\boldsymbol{X}\\boldsymbol{w}\\|^2 / (2\\sigma^2)$", fontsize=9)
    ax = axes[1]
    ax.contour(W0, W1, R, levels=[0.25, 1.0, 2.25, 4.0], colors=GREEN, linewidths=0.9, linestyles="--")
    ax.scatter(0, 0, s=40, color=GREEN, zorder=6); ax.text(0.08, -0.1, "事前分布の頂上 $\\boldsymbol{0}$", fontsize=7.5, color=GREEN, va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_title("事前分布 $p(\\boldsymbol{w}) = \\mathcal{N}(\\boldsymbol{0}, \\tau^2\\boldsymbol{I})$ の等高線\n$-\\log$ は $\\|\\boldsymbol{w}\\|^2 / (2\\tau^2)$", fontsize=9)
    ax = axes[2]
    D0, D1 = W0 - w_map[0], W1 - w_map[1]; P = np.linalg.inv(S)
    Q = P[0, 0] * D0 ** 2 + 2 * P[0, 1] * D0 * D1 + P[1, 1] * D1 ** 2
    ax.contourf(W0, W1, Q, levels=[0, 1, 4, 9], colors=[NAVY], alpha=0.0)
    for lev, al in [(9, 0.10), (4, 0.18), (1, 0.30)]:
        ax.contourf(W0, W1, Q, levels=[0, lev], colors=[NAVY], alpha=al)
    ax.contour(W0, W1, Q, levels=[1, 4, 9], colors=NAVY, linewidths=0.9)
    lams = np.concatenate([[0.0], np.logspace(-2, 3, 200)])
    path = np.array([np.linalg.solve(G + l * np.eye(2), b) for l in lams])
    ax.plot(path[:, 0], path[:, 1], color=GRAY, lw=1.0, ls="-.")
    ax.scatter(*w_star, s=30, color=RED, zorder=6); ax.text(w_star[0] + 0.08, w_star[1] - 0.05, "$\\boldsymbol{w}^*$", fontsize=8.5, color=RED, va="top")
    ax.scatter(0, 0, s=30, color=GREEN, zorder=6); ax.text(-0.1, -0.1, "$\\boldsymbol{0}$", fontsize=8.5, color=GREEN, va="top", ha="right")
    ax.scatter(*w_map, s=46, color=NAVY, zorder=7, edgecolor="white"); ax.annotate("MAP推定 $(0.8, 0.6)$\n＝ $\\lambda = 1$ のリッジ解", xy=w_map, xytext=(-1.22, 1.9), fontsize=7.5, color=NAVY, va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                                                                                  arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.text(2.25, -1.25, "一点鎖線：$\\tau$ を変えたときの\nMAP推定の軌跡（リッジ解の軌跡）", fontsize=7, ha="right", va="bottom", color=INK_T, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_title("事後分布 $\\propto$ 尤度 $\\times$ 事前分布（$\\sigma^2 = \\tau^2 = 1$）\n濃い順に 1, 2, 3 標準偏差の楕円", fontsize=9)
    for ax in axes:
        ax.set_aspect("equal"); ax.grid(False); ax.set_xlabel("$w_0$"); ax.set_ylabel("$w_1$")
        ax.axhline(0, color=GRAY, lw=0.4); ax.axvline(0, color=GRAY, lw=0.4)
        ax.set_xlim(-1.3, 2.3); ax.set_ylim(-1.3, 2.0)
    save(fig, "ch9_map_contour")


def fig_priors():
    """Gaussian prior <-> L2 penalty, Laplace prior <-> L1 penalty."""
    w = np.linspace(-3.2, 3.2, 800); bb = 1 / np.sqrt(2)
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1, 1]})
    ax = axes[0]
    ax.plot(w, _npdf(w, 0, 1), color=NAVY, lw=1.8, label=r"正規分布 $\propto e^{-w^2/(2\tau^2)}$")
    ax.plot(w, np.exp(-np.abs(w) / bb) / (2 * bb), color=RED, lw=1.8, ls="--", label=r"ラプラス分布 $\propto e^{-|w|/b}$")
    ax.annotate("$0$ で尖る", xy=(0, 0.707), xytext=(0.9, 0.72), fontsize=7.5, color=RED, va="center", arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_title("事前分布 $p(w)$（どちらも分散 $1$）", fontsize=9.5); ax.set_xlabel("$w$"); ax.set_ylabel("密度"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6.8, loc="upper left")
    ax = axes[1]
    ax.plot(w, w ** 2 / 2, color=NAVY, lw=1.8, label=r"$w^2/(2\tau^2)$：L2 罰則")
    ax.plot(w, np.abs(w) / bb, color=RED, lw=1.8, ls="--", label=r"$|w|/b$：L1 罰則")
    ax.annotate("$0$ の近くでも傾きが\n一定（$0$ へ押し続ける）", xy=(0.7, 1.0), xytext=(0.3, 3.45), fontsize=6.5, color=RED, ha="center", arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.annotate("$0$ 付近は平ら\n（力が弱まる）", xy=(-0.4, 0.08), xytext=(-0.3, 1.6), fontsize=6.3, color=NAVY, ha="center", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.set_title("罰則 $-\\log p(w)$（定数を除く）", fontsize=9.5); ax.set_xlabel("$w$"); ax.set_ylabel("罰則"); ax.set_ylim(0, 5.6); ax.legend(fontsize=6.8, loc="upper center")
    g = np.linspace(-2.4, 2.4, 300); W1, W2 = np.meshgrid(g, g)
    for ax, Z, c, title in ((axes[2], W1 ** 2 + W2 ** 2, NAVY, "正規分布の事前分布\n等高線は円（$\\|\\boldsymbol{w}\\|_2 = $ 一定）"),
                            (axes[3], (np.abs(W1) + np.abs(W2)) ** 2, RED, "ラプラス分布の事前分布\n等高線はひし形（$\\|\\boldsymbol{w}\\|_1 = $ 一定）")):
        ax.contour(W1, W2, Z, levels=[0.25, 1.0, 2.25, 4.0], colors=c, linewidths=1.0)
        ax.scatter(0, 0, s=18, color=c); ax.set_aspect("equal"); ax.grid(False)
        ax.axhline(0, color=GRAY, lw=0.4); ax.axvline(0, color=GRAY, lw=0.4)
        ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$"); ax.set_title(title, fontsize=8.5)
    save(fig, "ch9_priors")


def fig_logistic_map():
    """Linearly separable data: the ML weight of logistic regression diverges; a Gaussian prior stops it."""
    xs = np.array([-2.0, -1.0, 1.0, 2.0]); ys = np.array([0.0, 0.0, 1.0, 1.0]); tau2 = 4.0
    nll = lambda w: -np.sum(ys * np.log(_sigmoid(w * xs)) + (1 - ys) * np.log(1 - _sigmoid(w * xs)))
    grad = lambda w: np.sum((_sigmoid(w * xs) - ys) * xs)
    wg = np.linspace(0, 8, 400); L = np.array([nll(v) for v in wg]); Pn = wg ** 2 / (2 * tau2)
    w_map = wg[np.argmin(L + Pn)]
    lo, hi = 0.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if grad(mid) + mid / tau2 < 0 else (lo, mid)
    w_map = (lo + hi) / 2
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0))
    ax = axes[0]; xx = np.linspace(-3, 3, 400)
    for wv, al in [(1, 0.35), (3, 0.6), (10, 1.0)]:
        ax.plot(xx, _sigmoid(wv * xx), color=RED, lw=1.3, alpha=al, label=f"尤度を上げる途中 $w = {wv}$")
    ax.plot(xx, _sigmoid(w_map * xx), color=NAVY, lw=2.0, ls="--", label=f"MAP推定 $w = {w_map:.2f}$")
    ax.scatter(xs[ys == 0], ys[ys == 0], s=40, color=BLUE, zorder=6, label="$y = 0$ のデータ")
    ax.scatter(xs[ys == 1], ys[ys == 1], s=40, color=RED, zorder=6, marker="s", label="$y = 1$ のデータ")
    ax.set_title("完全に分離できるデータ", fontsize=9.5); ax.set_xlabel("$x$"); ax.set_ylabel("$P(y = 1 \\mid x) = \\sigma(wx)$"); ax.set_ylim(-0.06, 1.06); ax.set_xlim(-3.1, 6.6)
    ax.legend(fontsize=6.3, loc="lower right")
    ax = axes[1]
    ax.plot(wg, L, color=RED, lw=1.6, label="損失：負の対数尤度（交差エントロピー）")
    ax.plot(wg, Pn, color=GREEN, lw=1.4, ls="--", label="罰則：$w^2 / (2\\tau^2)$（$\\tau^2 = 4$）")
    ax.plot(wg, L + Pn, color=NAVY, lw=1.9, label="損失＋罰則（負の対数事後確率）")
    ax.scatter([w_map], [nll(w_map) + w_map ** 2 / (2 * tau2)], s=40, color=NAVY, zorder=6)
    ax.annotate(f"最小点 $w = {w_map:.2f}$", xy=(w_map, nll(w_map) + w_map ** 2 / (2 * tau2)), xytext=(4.5, 1.05), fontsize=7.5, color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("損失は $w \\to \\infty$ で $0$ に近づき続け、\n最小点がない", xy=(7.3, 0.02), xytext=(4.0, 0.42), fontsize=7, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_title("目的関数を $w$ の関数として見る", fontsize=9.5); ax.set_xlabel("$w$"); ax.set_ylabel("値"); ax.set_ylim(0, 4.2); ax.set_xlim(0, 8)
    ax.legend(fontsize=6.6, loc="upper center")
    ax = axes[2]
    T = 20000; eta = 0.1; tr_ml = np.zeros(T + 1); tr_map = np.zeros(T + 1)
    for t in range(T):
        tr_ml[t + 1] = tr_ml[t] - eta * grad(tr_ml[t])
        tr_map[t + 1] = tr_map[t] - eta * (grad(tr_map[t]) + tr_map[t] / tau2)
    tt = np.arange(1, T + 1)
    ax.semilogx(tt, tr_ml[1:], color=RED, lw=1.6, label="最尤推定（罰則なし）：増え続ける")
    ax.semilogx(tt, tr_map[1:], color=NAVY, lw=1.9, ls="--", label=f"MAP推定：${w_map:.2f}$ に収束")
    ax.set_title("勾配降下法での $w$ の推移（$\\eta = 0.1$）", fontsize=9.5); ax.set_xlabel("反復回数 $t$（対数目盛）"); ax.set_ylabel("$w$")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "ch9_logistic_map")


def fig_bayes_linreg():
    """Bayesian linear regression: the posterior over (w0, w1) shrinks and the predictive band narrows as data arrive."""
    rng = np.random.default_rng(12)
    w_true = np.array([-0.3, 0.5]); s2 = 0.2 ** 2; tau2 = 0.5
    xall = rng.uniform(-1, 1, 20); yall = w_true[0] + w_true[1] * xall + rng.normal(0, np.sqrt(s2), xall.size)
    g = np.linspace(-1.0, 1.0, 240); W0, W1 = np.meshgrid(g, g)
    xs = np.linspace(-1.6, 1.6, 200); Phi = np.stack([np.ones_like(xs), xs], 1)
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 5.5))
    for col, n in enumerate([0, 1, 4, 20]):
        X = np.stack([np.ones(n), xall[:n]], 1); y = yall[:n]
        P = X.T @ X / s2 + np.eye(2) / tau2; S = np.linalg.inv(P); m = S @ X.T @ y / s2
        D0, D1 = W0 - m[0], W1 - m[1]
        Q = P[0, 0] * D0 ** 2 + 2 * P[0, 1] * D0 * D1 + P[1, 1] * D1 ** 2
        ax = axes[0, col]
        for lev, al in [(9, 0.10), (4, 0.18), (1, 0.32)]:
            ax.contourf(W0, W1, Q, levels=[0, lev], colors=[NAVY], alpha=al)
        ax.contour(W0, W1, Q, levels=[1, 4, 9], colors=NAVY, linewidths=0.7)
        ax.scatter(*w_true, marker="+", s=90, color=RED, zorder=6, linewidths=1.6, label="真の値" if col == 0 else None)
        ax.scatter(*m, s=22, color=NAVY, zorder=7, edgecolor="white", label="平均（MAP推定）" if col == 0 else None)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.set_xlabel("$w_0$"); ax.set_ylabel("$w_1$")
        ax.set_title(("事前分布（データなし）" if n == 0 else f"データ {n} 件を見たあとの事後分布"), fontsize=9)
        ax = axes[1, col]
        mean = Phi @ m; sd = np.sqrt(s2 + np.einsum("ij,jk,ik->i", Phi, S, Phi))
        ax.fill_between(xs, mean - 2 * sd, mean + 2 * sd, color=NAVY, alpha=0.13, lw=0, label="予測分布の $\\pm 2$ 標準偏差" if col == 0 else None)
        for k, ws in enumerate(rng.multivariate_normal(m, S, 8)):
            ax.plot(xs, Phi @ ws, color=BLUE, lw=0.7, alpha=0.7, label="事後分布から引いた $\\boldsymbol{w}$ の直線" if (col == 0 and k == 0) else None)
        ax.plot(xs, mean, color=NAVY, lw=1.8, label="予測の平均（MAP推定の直線）" if col == 0 else None)
        ax.plot(xs, Phi @ w_true, color=RED, lw=1.0, ls="--", label="真の直線" if col == 0 else None)
        if n:
            ax.scatter(xall[:n], y, s=16, color=INK_T, zorder=6, label="データ" if col == 1 else None)
        ax.axvspan(-1.6, -1, color=GRAY, alpha=0.08, lw=0); ax.axvspan(1, 1.6, color=GRAY, alpha=0.08, lw=0)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.3, 2.3); ax.grid(alpha=0.25); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        ax.set_title("予測" if n == 0 else f"予測（$N = {n}$）", fontsize=9)
    axes[0, 0].legend(fontsize=6.8, loc="lower left")
    axes[1, 0].legend(fontsize=6.2, loc="upper center")
    axes[1, 1].legend(fontsize=6.8, loc="upper left")
    axes[1, 3].text(1.55, -2.2, "灰色の帯：データのない範囲\n（外へ行くほど帯が広がる）", fontsize=6.8, ha="right", va="bottom")
    save(fig, "ch9_bayes_linreg")


def fig_freq_bayes():
    """What is random? Frequentist: the estimate over repeated data sets. Bayesian: the parameter given one data set."""
    rng = np.random.default_rng(2)
    x = np.array([1.0, 2.0]); d = x @ x; s2 = 1.0; lam = 1.0; w_true = 1.0
    eps = rng.normal(0, 1, (20000, 2)); Y = w_true * x + eps
    ols = Y @ x / d; ridge = Y @ x / (d + lam)
    w = np.linspace(-1.0, 3.0, 600)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    ax = axes[0]
    ax.hist(ols, bins=60, range=(-1, 3), density=True, color=RED, alpha=0.22)
    ax.hist(ridge, bins=60, range=(-1, 3), density=True, color=NAVY, alpha=0.25)
    ax.plot(w, _npdf(w, w_true, s2 / d), color=RED, lw=1.5, label="最小二乗法 $\\hat{w}$：平均 $1$、分散 $\\sigma^2/d = 0.20$")
    ax.plot(w, _npdf(w, d / (d + lam) * w_true, s2 * d / (d + lam) ** 2), color=NAVY, lw=1.7, label="リッジ $\\hat{w}_\\lambda$：平均 $0.83$、分散 $0.14$")
    ax.axvline(w_true, color=INK_T, lw=1.1); ax.annotate("真の値 $w = 1$\n（固定された定数）", xy=(w_true, 1.08), xytext=(1.75, 1.08), fontsize=7.5, va="center", arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8))
    ax.set_title("頻度論：データを取り直すと推定値がどう散らばるか\n（2万通りのデータセットでの推定値の分布）", fontsize=9)
    ax.set_xlabel("推定値"); ax.set_ylabel("密度"); ax.set_xlim(-1, 3); ax.set_ylim(0, 1.4); ax.legend(fontsize=6.8, loc="upper left")
    ax = axes[1]
    mp, pv = 7 / 6, 1 / 6; lo, hi = mp - 1.96 * np.sqrt(pv), mp + 1.96 * np.sqrt(pv)
    mask = (w >= lo) & (w <= hi)
    ax.fill_between(w[mask], 0, _npdf(w[mask], mp, pv), color=NAVY, alpha=0.18, label=f"95%信用区間 [{lo:.2f}, {hi:.2f}]")
    ax.plot(w, _npdf(w, 0, 1), color=GRAY, lw=1.3, ls="--", label="事前分布 $\\mathcal{N}(0, 1)$")
    ax.plot(w, _npdf(w, mp, pv), color=NAVY, lw=1.8, label="事後分布：平均 $1.17$、分散 $\\sigma^2/(d + \\lambda) = 0.17$")
    ax.axvline(mp, color=NAVY, lw=0.9, ls="--")
    ax.text(-0.95, 0.62, "観測した1組のデータ\n$\\boldsymbol{x} = (1, 2)$、$\\boldsymbol{y} = (1, 3)$\nは固定", fontsize=7.5, va="top")
    ax.set_title("ベイズ：手元の1組のデータのもとで\nパラメータ $w$ がどこにありそうか", fontsize=9)
    ax.set_xlabel("パラメータ $w$"); ax.set_ylabel("密度"); ax.set_xlim(-1, 3); ax.set_ylim(0, 1.4); ax.legend(fontsize=6.8, loc="upper left")
    save(fig, "ch9_freq_bayes")


# ---------------------------------------------------------------- chapter 10
def _svm_dual(X, y, C=None):
    """Solve the SVM dual with SLSQP (small N only). C=None gives the hard margin. Returns w, b, alpha."""
    from scipy.optimize import minimize
    N = len(y); K = (X @ X.T) * np.outer(y, y)
    res = minimize(lambda a: 0.5 * a @ K @ a - a.sum(), np.full(N, 0.01), jac=lambda a: K @ a - 1,
                   bounds=[(0, C)] * N, constraints=[{"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y}],
                   method="SLSQP", options={"ftol": 1e-13, "maxiter": 5000})
    a = np.clip(res.x, 0, None); a[a < 1e-6 * max(a.max(), 1e-12)] = 0
    w = (a * y) @ X
    free = (a > 0) if C is None else (a > 0) & (a < C * (1 - 1e-4))
    if free.any():
        b = float(np.mean(y[free] - X[free] @ w))
    else:  # no point strictly on the margin: minimise the hinge sum over b
        cand = y - X @ w
        b = float(min(cand, key=lambda t: np.maximum(0, 1 - y * (X @ w + t)).sum()))
    return w, b, a


def _line(ax, w, b, c=0.0, xlim=(-10, 10), **kw):
    """Draw the line w^T x + b = c."""
    xs = np.array(xlim, float)
    if abs(w[1]) > 1e-9:
        ax.plot(xs, (c - b - w[0] * xs) / w[1], **kw)
    else:
        ax.plot([(c - b) / w[0]] * 2, xs, **kw)


def _two_class(ax, X, y, s=20, labels=True):
    """Scatter: blue circles for y = -1, red squares for y = +1."""
    ax.scatter(*X[y < 0].T, s=s, color=BLUE, edgecolor=NAVY, linewidths=0.6, zorder=5, label="$y = -1$" if labels else None)
    ax.scatter(*X[y > 0].T, s=s, color=RED, marker="s", edgecolor="#7B241C", linewidths=0.6, zorder=5, label="$y = +1$" if labels else None)


def _blobs(seed, n=18, gap=1.55, sd=0.62):
    rng = np.random.default_rng(seed)
    u = np.array([1.0, 0.6]) / np.hypot(1.0, 0.6)
    Xn = rng.normal(0, sd, (n, 2)) - gap * u + np.array([3.0, 3.0])
    Xp = rng.normal(0, sd, (n, 2)) + gap * u + np.array([3.0, 3.0])
    return np.vstack([Xn, Xp]), np.r_[-np.ones(n), np.ones(n)]


def fig_svm_boundaries():
    """Many separating lines exist; the max-margin one keeps the largest distance to the data."""
    X, y = _blobs(4)
    w, b, a = _svm_dual(X, y)
    nw = np.linalg.norm(w)
    # other separating lines: rotate the normal and place the offset inside the feasible gap
    others = []
    for deg, pos in [(-24, 0.5), (20, 0.5), (8, 0.12)]:
        t = np.deg2rad(deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        v = R @ (w / nw); p = X @ v
        lo, hi = p[y < 0].max(), p[y > 0].min()
        assert hi > lo, "direction does not separate the data"
        others.append((v, -(lo + pos * (hi - lo)), min(pos, 1 - pos) * (hi - lo)))
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.4))
    lim = (0.2, 5.8)
    ax = axes[0]
    for (v, bb, m), col, ls in zip(others, [GREEN, GRAY, "#B9770E"], ["-", "--", "-."]):
        _line(ax, v, bb, color=col, lw=1.4, ls=ls)
    _line(ax, w, b, color=NAVY, lw=1.4, ls=":")
    _two_class(ax, X, y)
    ax.set_title("訓練データを分ける直線は無数にある", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    v, bb, m = others[2]
    _line(ax, v, bb, color="#B9770E", lw=1.8)
    for c in (-m, m):
        _line(ax, v, bb, c=c, color="#B9770E", lw=0.8, ls="--")
    xx = np.linspace(-10, 10, 2); ax.fill_between(xx, (-m - bb - v[0] * xx) / v[1], (m - bb - v[0] * xx) / v[1], color="#B9770E", alpha=0.15, lw=0)
    _two_class(ax, X, y, labels=False)
    ax.set_title(f"データすれすれの境界（マージン {m:.2f}）", fontsize=9.5)
    ax = axes[2]
    _line(ax, w, b, color=NAVY, lw=1.9)
    for c in (-1, 1):
        _line(ax, w, b, c=c, color=NAVY, lw=0.8, ls="--")
    ax.fill_between(xx, (-1 - b - w[0] * xx) / w[1], (1 - b - w[0] * xx) / w[1], color=NAVY, alpha=0.12, lw=0)
    _two_class(ax, X, y, labels=False)
    ax.scatter(*X[a > 0].T, s=110, facecolor="none", edgecolor=INK_T, linewidths=1.2, zorder=6, label="サポートベクター")
    ax.set_title(f"マージン最大の境界（マージン {1 / nw:.2f}）", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper left")
    for ax in axes:
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    save(fig, "ch10_boundaries")


def fig_svm_distance():
    """Signed distance to a hyperplane, and what scaling (w, b) does."""
    w = np.array([1.0, 1.0]); b = -3.0; nw = np.linalg.norm(w)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    xx = np.array([-1.0, 6.0])
    ax = axes[0]
    ax.fill_between(xx, 3 - xx, 7, color=RED, alpha=0.07, lw=0); ax.fill_between(xx, -2, 3 - xx, color=BLUE, alpha=0.08, lw=0)
    _line(ax, w, b, color=NAVY, lw=1.9)
    x = np.array([4.0, 2.0]); foot = x - (w @ x + b) / nw ** 2 * w
    ax.plot(*np.c_[foot, x], color=INK_T, lw=1.1, ls="--")
    ax.scatter(*x, s=28, color=INK_T, zorder=6); ax.scatter(*foot, s=22, color="white", edgecolor=INK_T, zorder=6)
    ax.text(x[0] + 0.12, x[1] + 0.05, "$\\boldsymbol{x} = (4, 2)$", fontsize=8.5)
    ax.text(foot[0] + 0.22, foot[1] - 0.12, "$\\boldsymbol{x}_\\perp = (2.5, 0.5)$", fontsize=8.5, ha="left", va="top")
    ax.text(3.55, 1.25, "$r = f(\\boldsymbol{x})/\\|\\boldsymbol{w}\\|$\n$= 3/\\sqrt{2} \\approx 2.12$", fontsize=8, ha="left", va="top")
    p0 = np.array([1.0, 2.0])
    ax.annotate("", xy=p0 + w, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
    ax.text(p0[0] + w[0] + 0.05, p0[1] + w[1] + 0.05, "$\\boldsymbol{w} = (1, 1)$\n（法線ベクトル）", fontsize=8.5, color=RED)
    x2 = np.array([0.0, 0.0]); foot2 = x2 - (w @ x2 + b) / nw ** 2 * w
    ax.plot(*np.c_[foot2, x2], color=INK_T, lw=1.1, ls="--"); ax.scatter(*x2, s=28, color=INK_T, zorder=6)
    ax.text(-0.9, -0.55, "$(0, 0)$：$r = -3/\\sqrt{2}$", fontsize=8)
    ax.text(4.3, 4.4, "$f(\\boldsymbol{x}) > 0$ の側", fontsize=9, color="#7B241C", ha="center")
    ax.text(0.2, 1.1, "$f(\\boldsymbol{x}) < 0$\nの側", fontsize=9, color=NAVY, ha="center")
    ax.text(-0.75, 3.95, "$f(\\boldsymbol{x}) = 0$", fontsize=8.5, color=NAVY, rotation=-45, ha="left", va="center")
    ax.set_title("超平面からの符号付き距離", fontsize=9.5)
    ax = axes[1]
    for c in (-2, -1, 0, 1, 2):
        _line(ax, w, b, c=c, color=NAVY, lw=1.9 if c == 0 else 0.9, ls="-" if c == 0 else "--")
        px = (c + 3) / 2 - 1.3
        ax.text(px, c + 3 - px, f"$f = {c}$（$f_2 = {2 * c}$）", fontsize=7, color=INK_T, ha="center", va="center", rotation=-45,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    q0 = np.array([2.5, 0.5]); q1 = q0 + w / nw ** 2
    ax.annotate("", xy=q1, xytext=q0, arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3))
    ax.text(q0[0] + 1.85, q0[1] + 0.15, "間隔 $1/\\|\\boldsymbol{w}\\| \\approx 0.71$", fontsize=8.5, color=RED, ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.text(-0.85, -1.75, "$f(\\boldsymbol{x}) = x_1 + x_2 - 3$、$f_2(\\boldsymbol{x}) = 2x_1 + 2x_2 - 6$\n直線の位置は同じで、値だけが2倍になる", fontsize=8, va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_title("$f$ の等高線と、$(\\boldsymbol{w}, b)$ を2倍にしたときの値", fontsize=9.5)
    for ax in axes:
        ax.set_xlim(-1, 6); ax.set_ylim(-2, 5); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    save(fig, "ch10_distance")


_TOY_X = np.array([[2, 2], [4, 2], [0, 2], [2, 0], [0, 0]], float)
_TOY_Y = np.array([1, 1, -1, -1, -1.0])


def fig_svm_toy():
    """Worked example: candidate boundaries and the max-margin solution with its multipliers."""
    X, y = _TOY_X, _TOY_Y
    w, b, a = _svm_dual(X, y)
    assert np.allclose(w, [1, 1], atol=1e-4) and abs(b + 3) < 1e-4 and np.allclose(a, [1, 0, .5, .5, 0], atol=1e-4)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    ax = axes[0]
    cands = [((1.0, 1.0), -2.5, GREEN, "--", "A"), ((2.0, 1.0), -4.5, "#B9770E", "-.", "B"), ((1.0, 1.0), -3.0, NAVY, "-", "C")]
    for (ww, bb, col, ls, name) in cands:
        ww = np.array(ww); m = (y * (X @ ww + bb)).min() / np.linalg.norm(ww)
        _line(ax, ww, bb, color=col, lw=1.6, ls=ls, label=f"境界{name}：マージン {m:.3f}")
    _two_class(ax, X, y, s=46)
    for i, p in enumerate(X):
        if y[i] > 0:
            ax.text(p[0] + 0.13, p[1] + 0.13, f"$\\boldsymbol{{x}}_{i + 1}$", fontsize=9)
        else:
            ax.text(p[0] - 0.16, p[1] - 0.12, f"$\\boldsymbol{{x}}_{i + 1}$", fontsize=9, ha="right", va="top")
    ax.set_title("3つの境界の候補", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    xx = np.array([-3.0, 7.0])
    ax.fill_between(xx, 2 - xx, 4 - xx, color=NAVY, alpha=0.12, lw=0)
    _line(ax, w, b, color=NAVY, lw=1.9)
    for c in (-1, 1):
        _line(ax, w, b, c=c, color=NAVY, lw=0.9, ls="--")
    _two_class(ax, X, y, s=46, labels=False)
    ax.scatter(*X[a > 0].T, s=190, facecolor="none", edgecolor=INK_T, linewidths=1.3, zorder=6, label="サポートベクター（$\\alpha_i > 0$）")
    for i, (p, ai) in enumerate(zip(X, ["1", "0", "1/2", "1/2", "0"])):
        if y[i] > 0:
            ax.text(p[0] + 0.2, p[1] + 0.16, f"$\\alpha_{i + 1} = {ai}$", fontsize=8.5)
        else:
            ax.text(p[0] - 0.22, p[1] - 0.2, f"$\\alpha_{i + 1} = {ai}$", fontsize=8.5, ha="right", va="top")
    ax.annotate("", xy=(1.0, 3.0), xytext=(0.5, 2.5), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3))
    ax.text(1.25, 3.3, "マージン $1/\\|\\boldsymbol{w}\\| \\approx 0.71$", fontsize=8, color=RED, ha="left", va="center")
    ax.annotate("", xy=(4.0, 0.0), xytext=(3.0, -1.0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    ax.text(4.12, -0.5, "$\\boldsymbol{w} = (1, 1)$", fontsize=8.5, color=RED)
    for c, lab in [(1, "$f = +1$"), (0, "$f = 0$"), (-1, "$f = -1$")]:
        px = -0.95 + 0.5 * c
        ax.text(px + 0.09, 3 + c - px + 0.09, lab, fontsize=8, color=NAVY, rotation=-45, ha="center", va="center")
    ax.set_title("マージン最大の解 $f(\\boldsymbol{x}) = x_1 + x_2 - 3$", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper right")
    for ax in axes:
        ax.set_xlim(-1.7, 5.6); ax.set_ylim(-1.4, 4.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    save(fig, "ch10_toy")


def fig_svm_wb_plane():
    """1-D data: the primal problem drawn in the (w, b) parameter plane."""
    xd = np.array([-2.0, -1.0, 1.0, 2.0]); yd = np.array([-1, -1, 1, 1.0])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5))
    ax = axes[0]
    xs = np.linspace(-2.8, 2.8, 10)
    ax.axhline(0, color=INK_T, lw=0.8)
    for c in (-1, 1):
        ax.axhline(c, color=GRAY, lw=0.9, ls="--")
    ax.plot(xs, xs, color=NAVY, lw=1.9, label="解 $f(x) = x$（$w = 1$、$b = 0$）")
    ax.plot(xs, 2 * xs + 1, color="#B9770E", lw=1.3, ls="-.", label="$f(x) = 2x + 1$（制約は満たすが $w$ が大きい）")
    ax.plot(xs, 0.5 * xs, color=GREEN, lw=1.3, ls=":", label="$f(x) = 0.5x$（$x = \\pm 1$ で制約を破る）")
    ax.scatter(xd[yd < 0], np.zeros(2), s=46, color=BLUE, edgecolor=NAVY, zorder=6, label="$y = -1$")
    ax.scatter(xd[yd > 0], np.zeros(2), s=46, color=RED, marker="s", edgecolor="#7B241C", zorder=6, label="$y = +1$")
    for xi in xd:
        ax.plot([xi, xi], [0, xi], color=NAVY, lw=0.8, ls=":"); ax.scatter([xi], [xi], s=14, color=NAVY, zorder=6)
    ax.text(-0.9, 1.06, "$f = +1$", fontsize=8, color=GRAY, ha="right", va="bottom"); ax.text(1.0, -1.08, "$f = -1$", fontsize=8, color=GRAY, ha="left", va="top")
    ax.set_xlim(-2.8, 2.8); ax.set_ylim(-3.2, 3.2); ax.set_xlabel("入力 $x$"); ax.set_ylabel("$f(x) = wx + b$")
    ax.set_title("入力の空間：データと決定関数", fontsize=9.5); ax.legend(fontsize=6.8, loc="upper left")
    ax = axes[1]
    ws = np.linspace(-0.5, 3.2, 400)
    lower = np.maximum(1 - ws, 1 - 2 * ws); upper = np.minimum(ws - 1, 2 * ws - 1)
    ok = upper >= lower
    ax.fill_between(ws[ok], lower[ok], upper[ok], color=GREEN, alpha=0.22, lw=0, label="実行可能領域（4本の制約をすべて満たす）")
    ax.plot(ws, 1 - ws, color=RED, lw=1.5, label="$x = 1$ の制約：$w + b \\geq 1$")
    ax.plot(ws, 1 - 2 * ws, color=RED, lw=1.0, ls="--", label="$x = 2$ の制約：$2w + b \\geq 1$")
    ax.plot(ws, ws - 1, color=BLUE, lw=1.5, label="$x = -1$ の制約：$w - b \\geq 1$")
    ax.plot(ws, 2 * ws - 1, color=BLUE, lw=1.0, ls="--", label="$x = -2$ の制約：$2w - b \\geq 1$")
    for wc in (0.5, 1.0, 1.5, 2.0, 2.5):
        ax.axvline(wc, color=GRAY, lw=0.7, ls=":")
        ax.text(wc, -2.38, f"{wc ** 2 / 2:.3g}", fontsize=7, color=GRAY, ha="center")
    ax.text(-0.42, -2.38, "$\\frac{1}{2}w^2$ の値：", fontsize=7, color=GRAY, ha="left")
    ax.scatter([1], [0], s=46, color=NAVY, zorder=7)
    ax.annotate("解 $(w, b) = (1, 0)$", xy=(1.03, 0.05), xytext=(1.25, 1.75), fontsize=8.5, arrowprops=dict(arrowstyle="->", color=INK_T, lw=0.8))
    ax.annotate("", xy=(0.0, 0.0), xytext=(1, 0), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
    ax.text(-0.02, 0.1, "$-\\nabla f = (-1, 0)$", fontsize=8, color=NAVY, ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.annotate("", xy=(0.5, -0.5), xytext=(1, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3))
    ax.annotate("", xy=(0.5, 0.5), xytext=(1, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3))
    ax.text(0.47, -0.62, "$\\frac{1}{2}\\nabla g_{(x=1)}$", fontsize=8, color=RED, ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(0.47, 0.62, "$\\frac{1}{2}\\nabla g_{(x=-1)}$", fontsize=8, color=NAVY, ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.scatter([2], [1], s=30, color="#B9770E", marker="D", zorder=7); ax.text(2.0, 1.2, "$(2, 1)$", fontsize=8, color="#B9770E", ha="center")
    ax.scatter([0.5], [0], s=34, color=GREEN, marker="x", zorder=8); ax.text(0.27, -0.1, "$(0.5, 0)$", fontsize=7.5, color=GREEN, ha="center", va="top")
    ax.set_xlim(-0.5, 3.2); ax.set_ylim(-2.5, 2.5); ax.set_xlabel("$w$"); ax.set_ylabel("$b$")
    ax.set_title("パラメータの空間：制約と目的関数 $\\frac{1}{2}w^2$", fontsize=9.5)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    save(fig, "ch10_wb_plane")


def fig_lagrange_ineq():
    """Equality constraint, inactive inequality, active inequality for the same objective."""
    c = np.array([2.0, 1.0])
    U1, U2 = np.meshgrid(np.linspace(-0.6, 4.6, 300), np.linspace(-1.2, 3.6, 300))
    Fv = (U1 - c[0]) ** 2 + (U2 - c[1]) ** 2
    xx = np.array([-0.6, 4.6])
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7))
    cases = [("等式制約 $u_1 + u_2 = 4$", 4.0, "eq", np.array([2.5, 1.5]), "$\\mu = -1$"),
             ("不等式制約 $u_1 + u_2 \\leq 4$（効いていない）", 4.0, "ineq", np.array([2.0, 1.0]), "$\\mu = 0$"),
             ("不等式制約 $u_1 + u_2 \\leq 2$（効いている）", 2.0, "ineq", np.array([1.5, 0.5]), "$\\mu = 1$")]
    for ax, (title, r, kind, sol, mu) in zip(axes, cases):
        ax.contour(U1, U2, Fv, levels=[0.125, 0.5, 1.125, 2.0, 3.125, 4.5], colors=GRAY, linewidths=0.7)
        if kind == "ineq":
            ax.fill_between(xx, -1.2, r - xx, color=GREEN, alpha=0.18, lw=0, label="実行可能領域")
        ax.plot(xx, r - xx, color=GREEN, lw=1.8, label="$g(\\boldsymbol{u}) = 0$" if kind == "ineq" else "実行可能領域（直線上のみ）")
        ax.scatter(*c, marker="+", s=80, color=INK_T, zorder=6, linewidths=1.4, label="制約なしの最小点 $(2, 1)$")
        ax.scatter(*sol, s=40, color=NAVY, zorder=7, label=f"解 $({sol[0]:g}, {sol[1]:g})$、{mu}")
        gf = 2 * (sol - c)
        if np.linalg.norm(gf) > 1e-9:
            tip = sol - 0.42 * gf
            ax.annotate("", xy=tip, xytext=sol, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
            off = (-0.3, 0.12) if gf[0] > 0 else (-0.12, 0.42)
            ax.text(sol[0] + off[0], sol[1] + off[1], "$-\\nabla f$", fontsize=8.5, color=NAVY, ha="right", va="center")
        else:
            ax.text(sol[0], sol[1] - 0.22, "$\\nabla f = \\boldsymbol{0}$", fontsize=8.5, color=NAVY, ha="center", va="top")
        base = np.array([r - 0.3, 0.3]) if r > 3 else np.array([2.6, -0.6])
        ax.annotate("", xy=base + 0.6 * np.array([1.0, 1.0]), xytext=base, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6))
        ax.text(base[0] + 0.66, base[1] + 0.42, "$\\nabla g$", fontsize=8.5, color=GREEN, ha="left")
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(-1.2, 3.6); ax.set_aspect("equal"); ax.set_xlabel("$u_1$"); ax.set_ylabel("$u_2$")
        ax.set_title(title, fontsize=9); ax.legend(fontsize=6.6, loc="upper left")
    save(fig, "ch10_lagrange")


SOFT_SEED = 9


def fig_soft_margin():
    """Overlapping classes: the soft-margin solution for three values of C."""
    X, y = _blobs(SOFT_SEED, n=20, gap=0.82, sd=0.72)
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.5))
    xx = np.array([-10.0, 10.0])
    for ax, C in zip(axes, [100.0, 1.0, 0.03]):
        w, b, a = _svm_dual(X, y, C)
        nw = np.linalg.norm(w); m = y * (X @ w + b)
        ax.fill_between(xx, (-1 - b - w[0] * xx) / w[1], (1 - b - w[0] * xx) / w[1], color=NAVY, alpha=0.12, lw=0)
        _line(ax, w, b, color=NAVY, lw=1.9)
        for c in (-1, 1):
            _line(ax, w, b, c=c, color=NAVY, lw=0.8, ls="--")
        _two_class(ax, X, y, labels=(C == 100.0))
        ax.scatter(*X[a > 0].T, s=100, facecolor="none", edgecolor=INK_T, linewidths=1.0, zorder=6, label="サポートベクター" if C == 100.0 else None)
        mis = m < 0
        ax.scatter(*X[mis].T, s=60, marker="x", color=INK_T, linewidths=1.3, zorder=7, label="誤分類（$\\xi_i > 1$）" if C == 100.0 else None)
        ax.set_title(f"$C = {C:g}$：マージン {1 / nw:.2f}、サポートベクター {int((a > 0).sum())} 個\n"
                     f"違反の合計 $\\sum_i \\xi_i = {np.maximum(0, 1 - m).sum():.1f}$、誤分類 {int(mis.sum())} 件", fontsize=8.5)
        ax.set_xlim(0.3, 5.7); ax.set_ylim(0.3, 5.7); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    axes[0].legend(fontsize=6.8, loc="lower right")
    save(fig, "ch10_soft_margin")


def fig_svm_losses():
    """Slack variables read off the value of f, and the hinge loss next to the 0-1 and logistic losses."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.axvspan(-1, 1, color=NAVY, alpha=0.10, lw=0)
    ax.axvline(0, color=NAVY, lw=1.9)
    for c in (-1, 1):
        ax.axvline(c, color=NAVY, lw=0.9, ls="--")
    pos = [(2.1, 2.6, "$\\xi = 0$"), (1.0, 1.9, "$\\xi = 0$（マージン上）"), (0.4, 1.2, "$\\xi = 0.6$"), (-0.7, 0.5, "$\\xi = 1.7$（誤分類）")]
    for fx, h, lab in pos:
        ax.scatter([fx], [h], s=46, color=RED, marker="s", edgecolor="#7B241C", zorder=6)
        if fx < 1:
            ax.annotate("", xy=(1, h), xytext=(fx, h), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1))
        ax.text(max(fx, 1) + 0.12, h, lab, fontsize=8, color="#7B241C", va="center")
    neg = [(-2.2, -0.6, "$\\xi = 0$", "right"), (-0.5, -1.3, "$\\xi = 0.5$", "right"), (0.6, -2.0, "$\\xi = 1.6$（誤分類）", "right")]
    for fx, h, lab, ha in neg:
        ax.scatter([fx], [h], s=46, color=BLUE, edgecolor=NAVY, zorder=6)
        if fx > -1:
            ax.annotate("", xy=(-1, h), xytext=(fx, h), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.1))
        ax.text(min(fx, -1) - 0.12, h, lab, fontsize=8, color=NAVY, va="center", ha="right")
    ax.text(1.12, 3.75, "赤い四角：$y = +1$\n（$f \\geq 1$ にいてほしい）", fontsize=7.8, color="#7B241C", ha="left", va="top")
    ax.text(-1.12, -2.35, "青丸：$y = -1$\n（$f \\leq -1$ にいてほしい）", fontsize=7.8, color=NAVY, ha="right", va="top")
    for c, lab in [(-1, "$f = -1$"), (0, "$f = 0$\n（決定境界）"), (1, "$f = +1$")]:
        ax.text(c, 3.95, lab, fontsize=7.5, color=NAVY, ha="center", va="bottom")
    ax.set_xlim(-3, 3); ax.set_ylim(-3.4, 3.9); ax.set_yticks([]); ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("決定関数の値 $f(\\boldsymbol{x}) = \\boldsymbol{w}^\\top\\boldsymbol{x} + b$"); ax.grid(False)
    ax.set_title("スラック変数 $\\xi_i$：自分の側のマージン境界までの不足分", fontsize=9.5, pad=24)
    ax = axes[1]
    m = np.linspace(-3, 3.5, 700)
    ax.axvspan(1, 3.5, color=GREEN, alpha=0.08, lw=0)
    ax.plot(m, (m <= 0).astype(float), color=INK_T, lw=1.5, label="0-1 損失（誤分類なら $1$）")
    ax.plot(m, np.maximum(0, 1 - m), color=RED, lw=2.0, label="ヒンジ損失 $\\max(0, 1 - m)$")
    ax.plot(m, np.log1p(np.exp(-m)), color=NAVY, lw=1.6, ls="--", label="ロジスティック損失 $\\log(1 + e^{-m})$")
    ax.scatter([1], [0], s=22, color=RED, zorder=6)
    ax.annotate("折れ点 $m = 1$\n（微分できない）", xy=(1, 0), xytext=(1.25, 1.25), fontsize=7.8, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.text(2.25, 0.42, "ヒンジ損失は\nちょうど $0$", fontsize=7.8, color=GREEN, ha="center")
    ax.set_xlim(-3, 3.5); ax.set_ylim(-0.15, 4.2); ax.set_xlabel("$m = y\\,f(\\boldsymbol{x})$（正なら正しく分類）"); ax.set_ylabel("1件あたりの損失")
    ax.set_title("分類の損失関数の比較", fontsize=9.5); ax.legend(fontsize=7.2, loc="upper right")
    save(fig, "ch10_losses")


def fig_svm_scale():
    """Scaling (w, b) by k on separable data: boundary fixed, probabilities sharpen, the loss decreases but never reaches 0."""
    xs = np.array([-2.0, -1.0, 1.0, 2.0]); ys = np.array([-1.0, -1.0, 1.0, 1.0])
    ks = [(1, 0.35), (3, 0.6), (10, 1.0)]
    nll = lambda k: np.sum(np.log1p(np.exp(-k * ys * xs)))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3))
    xx = np.linspace(-3, 3, 400)
    # Left: the decision function k f(x) as a function of x
    ax = axes[0]
    ax.axhline(0, color=INK_T, lw=0.8); ax.axvline(0, color=NAVY, lw=1.6, ls=":")
    for k, al in ks:
        ax.plot(xx, k * xx, color=RED, lw=1.4, alpha=al, label=f"$k = {k}$")
        ax.scatter(xs, k * xs, s=12, color=RED, alpha=al, zorder=5)
    ax.scatter(xs[ys < 0], 0 * xs[ys < 0], s=40, color=BLUE, edgecolor=NAVY, zorder=6)
    ax.scatter(xs[ys > 0], 0 * xs[ys > 0], s=40, color=RED, marker="s", edgecolor="#7B241C", zorder=6)
    ax.text(0.12, -8.6, "決定境界 $x = 0$\n（どの $k$ でも同じ）", fontsize=7.5, color=NAVY, va="bottom")
    ax.set_xlim(-3, 3); ax.set_ylim(-9, 9); ax.set_xlabel("$x$"); ax.set_ylabel("決定関数の値 $k f(x) = kx$")
    ax.set_title("①決定関数：傾きだけが $k$ 倍になる", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper left")
    # Middle: predicted probability of y = +1
    ax = axes[1]
    ax.axvline(0, color=NAVY, lw=1.6, ls=":"); ax.axhline(0.5, color=INK_T, lw=0.6, ls="--")
    for k, al in ks:
        ax.plot(xx, _sigmoid(k * xx), color=RED, lw=1.4, alpha=al, label=f"$k = {k}$")
        ax.scatter(xs, _sigmoid(k * xs), s=12, color=RED, alpha=al, zorder=5)
    ax.scatter(xs[ys < 0], 0 * xs[ys < 0], s=40, color=BLUE, edgecolor=NAVY, zorder=6, label="$y = -1$ のデータ")
    ax.scatter(xs[ys > 0], 0 * xs[ys > 0] + 1, s=40, color=RED, marker="s", edgecolor="#7B241C", zorder=6, label="$y = +1$ のデータ")
    ax.annotate("$x = 1$ での確率\n$0.73 \\to 0.95 \\to 0.99995$", xy=(1, 0.74), xytext=(0.2, 0.2), fontsize=7, color="#7B241C", arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax.set_xlim(-3, 3); ax.set_ylim(-0.08, 1.08); ax.set_xlabel("$x$"); ax.set_ylabel("$P(y = +1 \\mid x) = \\sigma(k f(x))$")
    ax.set_title("②予測確率：階段に近づく", fontsize=9.5); ax.legend(fontsize=6.8, loc="upper left")
    # Right: negative log-likelihood as a function of k (log scale)
    ax = axes[2]
    kg = np.linspace(0.2, 12, 400)
    ax.semilogy(kg, [nll(k) for k in kg], color=RED, lw=1.8)
    for (k, al), lab, dx in zip(ks, ["0.88", "0.10", "0.00009"], [0.5, 0.5, -0.4]):
        ax.scatter([k], [nll(k)], s=34, color=RED, zorder=6)
        ax.text(k + dx, nll(k) * (1.5 if dx > 0 else 0.35), f"$E({k}) = {lab}$", fontsize=7.8, color="#7B241C", ha="left" if dx > 0 else "right")
    ax.text(6.9, 0.08, "下がり続けるが、\nどの $k$ でも正の値\n（$0$ には届かない）", fontsize=7.8, color=NAVY, va="bottom")
    ax.set_xlim(0, 12); ax.set_ylim(1e-5, 6); ax.set_xlabel("定数倍の大きさ $k$"); ax.set_ylabel("負の対数尤度 $E(k)$（対数目盛）")
    ax.set_title("③損失：$k$ を大きくするほど小さい", fontsize=9.5)
    save(fig, "ch10_scale")


def fig_svm_stages():
    """Road map of the three rewriting stages: which of (objective, condition) each stage changes."""
    yf = "y_i(\\boldsymbol{w}^\\top\\boldsymbol{x}_i + b)"
    nw = "\\|\\boldsymbol{w}\\|"
    rows = [
        ("出発点", "$\\max_{\\boldsymbol{w},\\,b}\\ \\min_i\\ \\dfrac{%s}{%s}$" % (yf, nw), "なし", True, False),
        ("第1段階の後", "$\\max_{\\boldsymbol{w},\\,b}\\ \\dfrac{1}{%s}$" % nw, "$\\min_i\\ %s = 1$" % yf, True, True),
        ("第2段階の後", "$\\min_{\\boldsymbol{w},\\,b}\\ \\dfrac{1}{2}%s^2$" % nw, "$\\min_i\\ %s = 1$" % yf, True, False),
        ("第3段階の後\n（主問題）", "$\\min_{\\boldsymbol{w},\\,b}\\ \\dfrac{1}{2}%s^2$" % nw, "$%s \\geq 1$\n$(i = 1, \\ldots, N)$" % yf, False, True),
    ]
    stages = [
        ("第1段階：$(\\boldsymbol{w}, b)$ の大きさを決める", "定数倍の自由度を使い、最も近いデータで $y_i f = 1$ となる代表だけを考える\n→ 目的関数から $\\min$ が消え、代わりに条件が1つ生まれる"),
        ("第2段階：最大化を最小化に直す", "$1/\\|\\boldsymbol{w}\\|$ が最大 ⇔ $\\frac{1}{2}\\|\\boldsymbol{w}\\|^2$ が最小\n→ 目的関数だけを書き換える（条件はそのまま）"),
        ("第3段階：等式の条件を不等式に緩める", "「最小値がちょうど $1$」を「すべて $1$ 以上」に\n→ 条件だけを書き換える（目的関数はそのまま）"),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 6.3)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10.2)
    xo, wo, xc, wc, h = 1.75, 3.6, 5.75, 4.0, 1.05
    ys = [8.3, 5.75, 3.2, 0.65]
    ax.text(xo + wo / 2, 9.75, "目的関数（何を最大・最小にするか）", ha="center", fontsize=9.5, color=NAVY, weight="bold")
    ax.text(xc + wc / 2, 9.75, "条件（$(\\boldsymbol{w}, b)$ が満たすべきこと）", ha="center", fontsize=9.5, color=NAVY, weight="bold")
    for i, ((name, obj, con, ch_o, ch_c), y) in enumerate(zip(rows, ys)):
        ax.text(0.85, y + h / 2, name, ha="center", va="center", fontsize=9, weight="bold")
        for x, w, txt, ch in [(xo, wo, obj, ch_o), (xc, wc, con, ch_c)]:
            new = ch and i > 0
            ax.add_patch(plt.Rectangle((x, y), w, h, fc="#FBE3E0" if new else "#F2F3F4", ec=RED if new else GRAY, lw=1.5 if new else 1.0))
            ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10.5 if txt != "なし" else 9.5, color="black" if (new or i == 0) else GRAY)
    for (title, why), y0, y1 in zip(stages, ys[:-1], ys[1:]):
        ym = (y0 + y1 + h) / 2
        ax.annotate("", xy=(0.85, y1 + h + 0.08), xytext=(0.85, y0 - 0.08), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))
        ax.text(1.75, ym + 0.33, title, fontsize=9.2, color=NAVY, weight="bold", va="center")
        ax.text(1.75, ym - 0.22, why, fontsize=8, color=INK_T, va="center", linespacing=1.35)
    save(fig, "ch10_stages")


ORANGE = "#B9770E"


def _numline(ax, xs, ys, xlim=(-3, 3)):
    """Draw 1-D labelled data on a number line (blue circles: y = -1, red squares: y = +1)."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    ax.axhline(0, color=INK_T, lw=0.9, zorder=1)
    ax.scatter(xs[ys < 0], 0 * xs[ys < 0], s=60, color=BLUE, edgecolor=NAVY, zorder=6)
    ax.scatter(xs[ys > 0], 0 * xs[ys > 0], s=60, color=RED, marker="s", edgecolor="#7B241C", zorder=6)
    ax.set_xlim(*xlim); ax.set_ylim(-1, 1); ax.set_yticks([]); ax.grid(False); ax.set_xlabel("$x$")


def fig_hard_limits():
    """Two limits of the hard margin: no solution for non-separable data, and sensitivity to one outlier."""
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 4.6))
    # (a) non-separable six points
    ax = axes[0, 0]
    _numline(ax, [-2, -1, 0.5, -0.5, 1, 2], [-1, -1, -1, 1, 1, 1])
    ax.annotate("", xy=(0.5, 0.33), xytext=(-0.5, 0.33), arrowprops=dict(arrowstyle="<->", color=INK_T, lw=1.0))
    ax.text(0, 0.45, "$y = +1$ のデータが\n$y = -1$ のデータより左にある", fontsize=7.8, ha="center", va="bottom")
    ax.text(-2.9, -0.75, "青丸：$y = -1$　赤い四角：$y = +1$", fontsize=7.5, color=INK_T)
    ax.set_title("分離できないデータ（6件）", fontsize=9.5)
    # (b) the two requirements on w do not overlap
    ax = axes[1, 0]
    ax.axhline(0, color=INK_T, lw=0.9)
    ax.plot([1, 4], [0, 0], color=GREEN, lw=7, alpha=0.55, solid_capstyle="butt"); ax.scatter([1], [0], s=40, color=GREEN, zorder=6)
    ax.plot([-4, -2], [0, 0], color=ORANGE, lw=7, alpha=0.55, solid_capstyle="butt"); ax.scatter([-2], [0], s=40, color=ORANGE, zorder=6)
    ax.text(2.4, 0.3, "元の4件の制約：$w \\geq 1$", fontsize=8, color=GREEN, ha="center")
    ax.text(-3.9, 0.3, "加えた2件の制約：$w \\leq -2$", fontsize=8, color="#A04000", ha="left")
    ax.text(-0.5, -0.62, "両方を満たす $w$ はない（実行可能領域が空）", fontsize=8, color=INK_T, ha="center")
    ax.set_xlim(-4, 4); ax.set_ylim(-1, 1); ax.set_yticks([]); ax.grid(False); ax.set_xlabel("$w$")
    ax.set_title("制約が要求する $w$ の範囲", fontsize=9.5)
    # (c) four points: boundary x = 0, margin 1
    ax = axes[0, 1]
    ax.axvspan(-1, 1, color=NAVY, alpha=0.12, lw=0); ax.axvline(0, color=NAVY, lw=1.9)
    for c in (-1, 1):
        ax.axvline(c, color=NAVY, lw=0.8, ls="--")
    _numline(ax, [-2, -1, 1, 2], [-1, -1, 1, 1])
    ax.annotate("", xy=(1, 0.55), xytext=(0, 0.55), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0))
    ax.text(0.5, 0.63, "マージン $1$", fontsize=8, color=NAVY, ha="center", va="bottom")
    ax.text(0.06, -0.8, "境界 $x = 0$", fontsize=8, color=NAVY)
    ax.set_title("元の4件：$(w, b) = (1, 0)$", fontsize=9.5)
    # (d) one added point: boundary x = -0.5, margin 1/2
    ax = axes[1, 1]
    ax.axvspan(-1, 0, color=NAVY, alpha=0.12, lw=0); ax.axvline(-0.5, color=NAVY, lw=1.9)
    for c in (-1, 0):
        ax.axvline(c, color=NAVY, lw=0.8, ls="--")
    _numline(ax, [-2, -1, 0, 1, 2], [-1, -1, 1, 1, 1])
    ax.scatter([0], [0], s=230, facecolor="none", edgecolor=ORANGE, linewidths=1.8, zorder=7)
    ax.annotate("加えた1件\n（$x = 0$、$y = +1$）", xy=(0.1, -0.12), xytext=(0.75, -0.82), fontsize=7.8, color="#A04000", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9))
    ax.annotate("", xy=(0, 0.55), xytext=(-0.5, 0.55), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.0))
    ax.text(0.1, 0.5, "マージン $1/2$", fontsize=8, color=NAVY, ha="left", va="center")
    ax.text(-1.08, -0.8, "境界 $x = -0.5$", fontsize=8, color=NAVY, ha="right")
    ax.set_title("1件加えた5件：$(w, b) = (2, 1)$", fontsize=9.5)
    fig.tight_layout()
    save(fig, "ch10_hard_limits")


def fig_soft_1d():
    """Candidates P (w = 1) and Q (w = 0.5) on the non-separable 1-D data: slack as the shortfall of f."""
    xs = np.array([-2, -1, 0.5, -0.5, 1, 2.0]); ys = np.array([-1, -1, -1, 1, 1, 1.0])
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
    xx = np.linspace(-3, 3, 10)
    for ax, (name, w, best) in zip(axes, [("P", 1.0, "$C = 10$"), ("Q", 0.5, "$C = 0.25$")]):
        f = w * xs; xi = np.maximum(0, 1 - ys * f)
        ax.axvspan(-1 / w, 1 / w, color=NAVY, alpha=0.10, lw=0)
        ax.axhline(0, color=INK_T, lw=0.7); ax.axvline(0, color=NAVY, lw=1.6, ls=":")
        for c in (-1, 1):
            ax.axhline(c, color=NAVY, lw=0.8, ls="--")
        ax.plot(xx, w * xx, color=NAVY, lw=1.8)
        for x, yv, fv, s in zip(xs, ys, f, xi):
            col, edge = (RED, "#7B241C") if yv > 0 else (BLUE, NAVY)
            if s > 0:
                ax.annotate("", xy=(x, yv), xytext=(x, fv), arrowprops=dict(arrowstyle="<->", color=col, lw=1.3, shrinkA=3, shrinkB=0))
                right = (x > 0) if abs(x) < 0.9 else (x < 0)
                ax.text(x + (0.1 if right else -0.1), (yv + fv) / 2, f"$\\xi = {s:g}$", fontsize=8, color=edge, ha="left" if right else "right", va="center")
            ax.scatter([x], [fv], s=46, color=col, marker="s" if yv > 0 else "o", edgecolor=edge, zorder=6)
        ax.text(-2.95, 1.08, "$f = +1$（$y = +1$ の目標）", fontsize=7.3, color=NAVY, ha="left", va="bottom")
        ax.text(2.95, -1.08, "$f = -1$（$y = -1$ の目標）", fontsize=7.3, color=NAVY, ha="right", va="top")
        ax.set_xlim(-3, 3); ax.set_ylim(-2.4, 2.4); ax.set_xlabel("$x$"); ax.set_ylabel("決定関数の値 $f(x)$")
        ax.set_title(f"{name}：$f(x) = {'' if w == 1 else format(w, 'g')}x$、マージン ${1 / w:g}$\n"
                     f"$\\sum_i \\xi_i = {xi.sum():g}$、$\\frac{{1}}{{2}}w^2 = {0.5 * w * w:g}$"
                     f"　→　$J = {0.5 * w * w + 10 * xi.sum():g}$（$C = 10$）、${0.5 * w * w + 0.25 * xi.sum():g}$（$C = 0.25$）\n"
                     f"{best} のときの解", fontsize=8.6)
    fig.tight_layout()
    save(fig, "ch10_soft_1d")


def fig_alpha_types():
    """Soft margin, C = 1: the three kinds of data by multiplier, in input space and in the (y f, alpha) plane."""
    X, y = _blobs(SOFT_SEED, n=20, gap=0.82, sd=0.72); C = 1.0
    w, b, a = _svm_dual(X, y, C); m = y * (X @ w + b)
    bound = a >= C * (1 - 1e-4); free = (a > 0) & ~bound; zero = a == 0
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]; xx = np.array([-10.0, 10.0])
    ax.fill_between(xx, (-1 - b - w[0] * xx) / w[1], (1 - b - w[0] * xx) / w[1], color=NAVY, alpha=0.12, lw=0)
    _line(ax, w, b, color=NAVY, lw=1.9)
    for c in (-1, 1):
        _line(ax, w, b, c=c, color=NAVY, lw=0.8, ls="--")
    _two_class(ax, X, y, labels=False)
    ax.scatter(*X[zero].T, s=95, facecolor="none", edgecolor=GRAY, linewidths=0.9, zorder=6, label=f"$\\alpha_i = 0$（{int(zero.sum())} 件）")
    ax.scatter(*X[free].T, s=150, facecolor="none", edgecolor=GREEN, linewidths=2.2, zorder=7, label=f"$0 < \\alpha_i < C$（{int(free.sum())} 件）")
    ax.scatter(*X[bound].T, s=120, facecolor="none", edgecolor=ORANGE, linewidths=2.0, zorder=7, marker="D", label=f"$\\alpha_i = C$（{int(bound.sum())} 件）")
    ax.set_xlim(0.3, 5.7); ax.set_ylim(0.3, 5.7); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("データの位置と乗数の種類（$C = 1$）", fontsize=9.5); ax.legend(fontsize=7.3, loc="lower right")
    ax = axes[1]
    ax.axvspan(-1.2, 0, color=RED, alpha=0.07, lw=0); ax.axvspan(0, 1, color=NAVY, alpha=0.10, lw=0)
    ax.axvline(1, color=NAVY, lw=0.8, ls="--"); ax.axvline(0, color=NAVY, lw=1.6)
    ax.axhline(C, color=ORANGE, lw=0.9, ls=":"); ax.axhline(0, color=GRAY, lw=0.9, ls=":")
    for mask, mk, ec, s, lw in [(zero, "o", GRAY, 95, 0.9), (free, "o", GREEN, 150, 2.2), (bound, "D", ORANGE, 120, 2.0)]:
        ax.scatter(m[mask], a[mask], s=s, facecolor="none", edgecolor=ec, linewidths=lw, marker=mk, zorder=6)
    ax.scatter(m[y < 0], a[y < 0], s=20, color=BLUE, edgecolor=NAVY, linewidths=0.6, zorder=7)
    ax.scatter(m[y > 0], a[y > 0], s=20, color=RED, marker="s", edgecolor="#7B241C", linewidths=0.6, zorder=7)
    ax.text(-0.6, 0.5, "誤分類\n（$\\xi_i > 1$）", fontsize=8, color="#7B241C", ha="center", va="center")
    ax.text(0.5, 0.5, "帯の内側\n（$0 < \\xi_i \\leq 1$）", fontsize=8, color=NAVY, ha="center", va="center")
    ax.text(2.6, 0.5, "マージンの境界の外側\n（$\\xi_i = 0$）", fontsize=8, color=INK_T, ha="center", va="center")
    ax.text(4.55, C + 0.03, "上限 $\\alpha_i = C$", fontsize=7.8, color="#A04000", ha="right", va="bottom")
    ax.text(1.04, 1.13, "$y_i f = 1$", fontsize=7.8, color=NAVY, ha="left", va="center")
    ax.text(0.04, 1.13, "$y_i f = 0$", fontsize=7.8, color=NAVY, ha="left", va="center")
    ax.set_xlim(-1.2, 4.6); ax.set_ylim(-0.12, 1.22); ax.set_xlabel("$y_i f(\\boldsymbol{x}_i)$"); ax.set_ylabel("乗数 $\\alpha_i$")
    ax.set_title("乗数 $\\alpha_i$ と $y_i f(\\boldsymbol{x}_i)$ の関係", fontsize=9.5)
    fig.tight_layout()
    save(fig, "ch10_alpha_types")


def fig_subgrad():
    """Subgradient descent on the hinge objective (C = 1): constant vs decaying step size, and the boundary over iterations."""
    X, y = _blobs(SOFT_SEED, n=20, gap=0.82, sd=0.72); C = 1.0; T = 10000
    ws, bs, _ = _svm_dual(X, y, C)
    J = lambda w, b: 0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum()

    def run(eta0, decay):
        w = np.zeros(2); b = 0.0; vals = []; snaps = {}
        for t in range(1, T + 1):
            eta = eta0 / np.sqrt(t) if decay else eta0
            v = y * (X @ w + b) < 1  # violating points only
            w, b = (1 - eta) * w + eta * C * (y[v, None] * X[v]).sum(0), b + eta * C * y[v].sum()
            vals.append(J(w, b))
            if t in (10, 100, 1000, T):
                snaps[t] = (w.copy(), b)
        return np.array(vals), snaps

    vc, _ = run(0.01, False); vd, snaps = run(0.1, True)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]; tt = np.arange(1, T + 1)
    ax.loglog(tt, vc, color=RED, lw=1.0, alpha=0.85, label="学習率一定 $\\eta = 0.01$")
    ax.loglog(tt, vd, color=NAVY, lw=1.7, label="学習率の減衰 $\\eta_t = 0.1/\\sqrt{t}$")
    ax.axhline(J(ws, bs), color=GREEN, lw=1.2, ls="--", label=f"最小値 $J = {J(ws, bs):.2f}$（双対問題を解いて求めた解）")
    ax.set_xlabel("反復回数 $t$（対数目盛）"); ax.set_ylabel("目的関数 $J(\\boldsymbol{w}, b)$（対数目盛）")
    ax.set_title("目的関数の推移", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper right"); ax.set_ylim(8, 400)
    ax = axes[1]
    _two_class(ax, X, y, labels=False)
    for (t, (w, b)), al in zip(sorted(snaps.items()), [0.25, 0.45, 0.7, 1.0]):
        _line(ax, w, b, color=NAVY, lw=1.6, alpha=al, label=f"$t = {t}$")
    _line(ax, ws, bs, color=GREEN, lw=1.3, ls="--", label="解")
    ax.set_xlim(0.3, 5.7); ax.set_ylim(0.3, 5.7); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("決定境界の推移（学習率の減衰）", fontsize=9.5); ax.legend(fontsize=7.3, loc="lower right")
    fig.tight_layout()
    print("subgrad: J*", J(ws, bs), "const last100", vc[-100:].min(), vc[-100:].max(), "decay end", vd[-1],
          {t: (np.round(w, 2), round(b, 2), round(J(w, b), 2)) for t, (w, b) in snaps.items()}, "exact", ws, bs)
    save(fig, "ch10_subgrad")


# ---------------------------------------------------------------- appendix B (kernels)
def _ksvm(K, y, C=None):
    """Solve the kernel SVM dual with SLSQP (small N only). K is the Gram matrix. Returns alpha, b."""
    from scipy.optimize import minimize
    N = len(y); Q = K * np.outer(y, y)
    res = minimize(lambda a: 0.5 * a @ Q @ a - a.sum(), np.full(N, 0.01), jac=lambda a: Q @ a - 1,
                   bounds=[(0, C)] * N, constraints=[{"type": "eq", "fun": lambda a: a @ y, "jac": lambda a: y}],
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 3000})
    a = np.clip(res.x, 0, None); a[a < 1e-5 * max(a.max(), 1e-12)] = 0
    g = (a * y) @ K
    free = (a > 0) if C is None else (a > 0) & (a < C * (1 - 1e-3))
    if free.any():
        b = float(np.mean(y[free] - g[free]))
    else:
        cand = y - g
        b = float(min(cand, key=lambda t: np.maximum(0, 1 - y * (g + t)).sum()))
    return a, b


def _k_gauss(A, B, ell):
    """Gaussian kernel matrix exp(-|a - b|^2 / (2 ell^2))."""
    A = np.atleast_2d(A); B = np.atleast_2d(B)
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-np.maximum(d2, 0) / (2 * ell ** 2))


def _moons(n, noise, seed):
    """Two interleaved half circles. y = -1 for the upper arc, +1 for the lower arc."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    up = np.c_[np.cos(t), np.sin(t)]
    t = rng.uniform(0, np.pi, n)
    lo = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([up, lo]) + rng.normal(0, noise, (2 * n, 2))
    return X, np.r_[-np.ones(n), np.ones(n)]


def fig_dual_1d():
    """Lagrangian as a lower bound: min u^2 s.t. u >= 1."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    ax = axes[0]
    u = np.linspace(-0.6, 2.6, 400)
    ax.axvspan(1, 2.6, color=GREEN, alpha=0.10, lw=0)
    ax.plot(u, u ** 2, color=NAVY, lw=2.2, label="目的関数 $f(u) = u^2$")
    for mu, col, ls in [(1, BLUE, "--"), (2, RED, "-"), (3, ORANGE, "-.")]:
        ax.plot(u, u ** 2 + mu * (1 - u), color=col, lw=1.4, ls=ls, label=f"$\\mathcal{{L}}(u, {mu})$")
        ax.plot([mu / 2], [mu - mu ** 2 / 4], "o", color=col, ms=5, zorder=6)
    ax.plot([1], [1], "*", color="k", ms=11, zorder=7)
    ax.annotate("主問題の解 $u^* = 1$、$f^* = 1$", (1, 1), xytext=(1.25, 0.25), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color="k", lw=0.7))
    ax.axvline(1, color=GREEN, lw=1.0, ls=":")
    ax.text(1.75, 5.3, "実行可能領域\n$u \\geq 1$", color=GREEN, fontsize=8.5, ha="center")
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.4, 6.2); ax.set_xlabel("$u$"); ax.set_ylabel("値")
    ax.set_title("ラグランジュ関数は実行可能領域で $f$ 以下", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper left")
    ax = axes[1]
    m = np.linspace(0, 4.4, 300)
    ax.plot(m, m - m ** 2 / 4, color=NAVY, lw=2.2, label="双対関数 $q(\\mu) = \\mu - \\mu^2/4$")
    ax.axhline(1, color=GRAY, lw=1.0, ls="--", label="主問題の最小値 $f^* = 1$")
    for mu, col in [(1, BLUE), (2, RED), (3, ORANGE)]:
        ax.plot([mu], [mu - mu ** 2 / 4], "o", color=col, ms=6, zorder=6)
    ax.plot([2], [1], "*", color="k", ms=11, zorder=7)
    ax.annotate("双対問題の解 $\\mu^* = 2$、$q(\\mu^*) = 1$", (2, 1), xytext=(1.2, 0.3), fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color="k", lw=0.7))
    ax.set_xlim(0, 4.4); ax.set_ylim(-0.5, 1.5); ax.set_xlabel("乗数 $\\mu$"); ax.set_ylabel("値")
    ax.set_title("下界 $q(\\mu)$ を最大にする", fontsize=9.5); ax.legend(fontsize=7.6, loc="lower left")
    save(fig, "appk_dual_1d")


def fig_dual_gap():
    """1-D SVM (x = -2, -1 | 1, 2): the primal comes down to 1/2, the dual comes up to 1/2."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    ax = axes[0]
    w = np.linspace(0, 2.2, 300)
    ax.axvspan(1, 2.2, color=GREEN, alpha=0.10, lw=0)
    ax.plot(w[w < 1], 0.5 * w[w < 1] ** 2, color=GRAY, lw=1.6, ls=":", label="制約を破る（$w < 1$）")
    ax.plot(w[w >= 1], 0.5 * w[w >= 1] ** 2, color=NAVY, lw=2.2, label="主問題の目的関数 $\\frac{1}{2}w^2$（$b = 0$）")
    ax.plot([1], [0.5], "*", color="k", ms=11, zorder=7)
    ax.axhline(0.5, color=RED, lw=1.0, ls="--")
    ax.annotate("", xy=(1.02, 0.56), xytext=(1.9, 1.9), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, alpha=0.6))
    ax.text(1.72, 1.25, "最小化", color=NAVY, fontsize=8.5)
    ax.set_xlabel("重み $w$"); ax.set_ylabel("目的関数の値"); ax.set_xlim(0, 2.2); ax.set_ylim(-0.25, 2.3)
    ax.set_title("主問題：上から $\\frac{1}{2}$ に下がる", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper left")
    ax = axes[1]
    a = np.linspace(0, 1.1, 300)
    ax.plot(a, 2 * a - 2 * a ** 2, color=NAVY, lw=2.2, label="双対問題の目的関数 $2a - 2a^2$")
    ax.plot([0.5], [0.5], "*", color="k", ms=11, zorder=7)
    ax.axhline(0.5, color=RED, lw=1.0, ls="--", label="共通の最適値 $\\frac{1}{2}$")
    ax.annotate("", xy=(0.46, 0.47), xytext=(0.08, 0.02), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, alpha=0.6))
    ax.text(0.03, 0.3, "最大化", color=NAVY, fontsize=8.5)
    ax.set_xlabel("乗数 $a$（$x = \\pm 1$ の2件に共通）"); ax.set_xlim(0, 1.1)
    ax.set_title("双対問題：下から $\\frac{1}{2}$ に上がる", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper right")
    save(fig, "appk_dual_gap")


def fig_dual_toy():
    """Dual objective of the 5-point toy data restricted to alpha_2 = alpha_5 = 0, alpha_1 = alpha_3 + alpha_4."""
    X, y = _TOY_X, _TOY_Y
    def q(a):
        v = (a * y) @ X
        return a.sum() - 0.5 * v @ v
    g = np.linspace(0, 1.25, 241)
    A3, A4 = np.meshgrid(g, g)
    Q = 2 * (A3 + A4) - 2 * A3 ** 2 - 2 * A4 ** 2
    chk = q(np.array([0.7 + 0.2, 0, 0.7, 0.2, 0])); assert abs(chk - (2 * 0.9 - 2 * 0.49 - 2 * 0.04)) < 1e-12
    assert abs(q(np.array([1, 0, .5, .5, 0])) - 1) < 1e-12
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    cs = ax.contour(A3, A4, Q, levels=[-1, -0.5, 0, 0.25, 0.5, 0.75, 0.9, 0.98], colors=NAVY, linewidths=0.9)
    ax.clabel(cs, fmt="%g", fontsize=7.5)
    ax.contourf(A3, A4, Q, levels=[0.9, 1.01], colors=[NAVY], alpha=0.10)
    ax.plot([0.5], [0.5], "*", color=RED, ms=14, zorder=7)
    ax.annotate("最大点 $(\\frac{1}{2}, \\frac{1}{2})$、値 $1$", (0.5, 0.5), xytext=(0.62, 0.9), fontsize=9, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.plot([0], [0], "o", color=GRAY, ms=7, zorder=6, clip_on=False)
    ax.annotate("$\\boldsymbol{\\alpha} = \\boldsymbol{0}$、値 $0$", (0, 0), xytext=(0.1, 0.3), fontsize=8, color=INK_T,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.plot([1.0], [0.25], "D", color=ORANGE, ms=6, zorder=6)
    ax.text(0.93, 0.33, "$(1, \\frac{1}{4})$、値 $0.375$", fontsize=8, color=ORANGE,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
    ax.set_xlabel("$\\alpha_3$"); ax.set_ylabel("$\\alpha_4$"); ax.set_xlim(0, 1.25); ax.set_ylim(0, 1.25); ax.set_aspect("equal")
    ax.set_title("双対問題の目的関数（$\\alpha_1 = \\alpha_3 + \\alpha_4$、$\\alpha_2 = \\alpha_5 = 0$）", fontsize=9)
    print("dual toy: q(1,1/4) =", 2 * 1.25 - 2 - 0.125)
    save(fig, "appk_dual_toy")


def fig_feature_1d():
    """1-D data that no threshold separates becomes separable after x -> (x, x^2)."""
    xs = np.array([-2.0, -1.0, 1.0, 2.0]); ys = np.array([1.0, -1.0, -1.0, 1.0])
    P = np.c_[xs, xs ** 2]
    w, b, a = _svm_dual(P, ys)
    print("feature 1d: w", w, "b", b, "alpha", a, "margin", 1 / np.linalg.norm(w))
    assert np.allclose(w, [0, 2 / 3], atol=1e-5) and abs(b + 5 / 3) < 1e-5
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    ax.axhline(0, color=GRAY, lw=1.0)
    ax.scatter(xs[ys < 0], 0 * xs[ys < 0], s=70, color=BLUE, edgecolor=NAVY, zorder=5, label="$y = -1$")
    ax.scatter(xs[ys > 0], 0 * xs[ys > 0], s=70, color=RED, marker="s", edgecolor="#7B241C", zorder=5, label="$y = +1$")
    for x in xs:
        ax.text(x, -0.16, f"${x:g}$", ha="center", va="top", fontsize=9)
    r = np.sqrt(2.5)
    for c in (-r, r):
        ax.plot([c, c], [-0.35, 0.35], color=NAVY, lw=1.4, ls="--")
    ax.text(0, 0.47, "境界が2つ必要\n（$x = \\pm\\sqrt{2.5} \\approx \\pm 1.58$）", ha="center", fontsize=8.5, color=NAVY)
    ax.set_xlim(-3, 3); ax.set_ylim(-0.9, 1.1); ax.set_yticks([]); ax.set_xlabel("入力 $x$"); ax.grid(False)
    ax.set_title("もとの空間（1次元）：1つの閾値では分けられない", fontsize=9.5); ax.legend(fontsize=8, loc="lower center", ncol=2)
    ax = axes[1]
    t = np.linspace(-2.6, 2.6, 200)
    ax.plot(t, t ** 2, color=GRAY, lw=1.0, ls=":", label="曲線 $(x, x^2)$")
    ax.fill_between([-3, 3], 1, 4, color=NAVY, alpha=0.10, lw=0)
    ax.axhline(2.5, color=NAVY, lw=1.9, label="決定境界 $z_2 = 2.5$")
    for c in (1, 4):
        ax.axhline(c, color=NAVY, lw=0.9, ls="--")
    ax.scatter(P[ys < 0, 0], P[ys < 0, 1], s=70, color=BLUE, edgecolor=NAVY, zorder=5)
    ax.scatter(P[ys > 0, 0], P[ys > 0, 1], s=70, color=RED, marker="s", edgecolor="#7B241C", zorder=5)
    ax.annotate("", xy=(0, 4), xytext=(0, 2.5), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3))
    ax.text(0.12, 3.25, "マージン $1.5$", color=RED, fontsize=8.5, va="center")
    for x in xs:
        ax.plot([x, x], [-0.6, x ** 2], color=GRAY, lw=0.7, ls=":")
    ax.set_xlim(-3, 3); ax.set_ylim(-0.6, 6.2); ax.set_xlabel("$z_1 = x$"); ax.set_ylabel("$z_2 = x^2$")
    ax.set_title("特徴空間（2次元）：直線で分けられる", fontsize=9.5); ax.legend(fontsize=7.8, loc="upper center")
    save(fig, "appk_feature_1d")


def _ring(seed=4, n=30):
    rng = np.random.default_rng(seed)
    r1 = rng.uniform(0.0, 0.9, n) ** 0.5 * 0.95; t1 = rng.uniform(0, 2 * np.pi, n)
    r2 = rng.uniform(1.55, 2.15, n); t2 = rng.uniform(0, 2 * np.pi, n)
    X = np.vstack([np.c_[r1 * np.cos(t1), r1 * np.sin(t1)], np.c_[r2 * np.cos(t2), r2 * np.sin(t2)]])
    return X, np.r_[-np.ones(n), np.ones(n)]


def fig_feature_2d():
    """Ring data: a circle in the input space is a straight line in the (x1^2, x2^2) plane."""
    X, y = _ring()
    Z = X ** 2
    w, b, a = _svm_dual(Z, y)
    print("feature 2d: w", w, "b", b, "nSV", int((a > 0).sum()), "margin(feature)", 1 / np.linalg.norm(w))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    ax = axes[0]
    g = np.linspace(-2.6, 2.6, 300); G1, G2 = np.meshgrid(g, g)
    F = w[0] * G1 ** 2 + w[1] * G2 ** 2 + b
    ax.contourf(G1, G2, F, levels=[-1, 1], colors=[NAVY], alpha=0.10)
    ax.contour(G1, G2, F, levels=[0], colors=NAVY, linewidths=1.9)
    ax.contour(G1, G2, F, levels=[-1, 1], colors=NAVY, linewidths=0.9, linestyles="--")
    _two_class(ax, X, y, s=22)
    ax.scatter(*X[a > 0].T, s=150, facecolor="none", edgecolor=INK_T, linewidths=1.2, zorder=6, label="サポートベクター")
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("もとの空間：境界は楕円", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper right")
    ax = axes[1]
    xx = np.array([-0.5, 6.0])
    for c, lw, ls in [(0, 1.9, "-"), (-1, 0.9, "--"), (1, 0.9, "--")]:
        ax.plot(xx, (c - b - w[0] * xx) / w[1], color=NAVY, lw=lw, ls=ls)
    ax.fill_between(xx, (-1 - b - w[0] * xx) / w[1], (1 - b - w[0] * xx) / w[1], color=NAVY, alpha=0.10, lw=0)
    _two_class(ax, Z, y, s=22, labels=False)
    ax.scatter(*Z[a > 0].T, s=150, facecolor="none", edgecolor=INK_T, linewidths=1.2, zorder=6)
    ax.set_xlim(-0.2, 5.0); ax.set_ylim(-0.2, 5.0); ax.set_aspect("equal"); ax.set_xlabel("$z_1 = x_1^2$"); ax.set_ylabel("$z_2 = x_2^2$")
    ax.set_title("特徴空間：境界は直線", fontsize=9.5)
    save(fig, "appk_feature_2d")


def fig_xor():
    """XOR data with the quadratic polynomial kernel: f(x) = x1 * x2."""
    X = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]); y = np.array([1.0, 1.0, -1.0, -1.0])
    K = (1 + X @ X.T) ** 2
    a, b = _ksvm(K, y)
    print("xor: K\n", K, "\n alpha", a, "b", b, "q", a.sum() - 0.5 * (a * y) @ K @ (a * y))
    assert np.allclose(a, 1 / 8, atol=1e-5) and abs(b) < 1e-5
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    g = np.linspace(-2.2, 2.2, 300); G1, G2 = np.meshgrid(g, g); F = G1 * G2
    ax.contourf(G1, G2, F, levels=[-1, 1], colors=[NAVY], alpha=0.10)
    ax.contour(G1, G2, F, levels=[0], colors=NAVY, linewidths=1.9)
    ax.contour(G1, G2, F, levels=[-1, 1], colors=NAVY, linewidths=0.9, linestyles="--")
    _two_class(ax, X, y, s=60)
    for p, yy in zip(X, y):
        ax.text(p[0] + 0.14 * np.sign(p[0]), p[1] + 0.2 * np.sign(p[1]), f"$({p[0]:g}, {p[1]:g})$", fontsize=8, ha="center", va="center")
    ax.text(1.55, 0.42, "$f = +1$", fontsize=8, color=NAVY); ax.text(1.5, -0.5, "$f = -1$", fontsize=8, color=NAVY)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("もとの空間：$f(\\boldsymbol{x}) = x_1 x_2$、境界は2本の座標軸", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper left")
    ax = axes[1]
    r2 = np.sqrt(2)
    ax.axvspan(-r2, r2, color=NAVY, alpha=0.10, lw=0)
    ax.axvline(0, color=NAVY, lw=1.9)
    for c in (-r2, r2):
        ax.axvline(c, color=NAVY, lw=0.9, ls="--")
    ax.axhline(0, color=GRAY, lw=1.0)
    ax.scatter([-r2], [0], s=90, color=BLUE, edgecolor=NAVY, zorder=5)
    ax.scatter([r2], [0], s=90, color=RED, marker="s", edgecolor="#7B241C", zorder=5)
    ax.text(-r2, 0.2, "$(1,-1)$ と $(-1,1)$\nが重なる", ha="center", fontsize=8, color=NAVY)
    ax.text(r2, 0.2, "$(1,1)$ と $(-1,-1)$\nが重なる", ha="center", fontsize=8, color="#7B241C")
    ax.annotate("", xy=(r2, -0.28), xytext=(0, -0.28), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.3))
    ax.text(r2 / 2, -0.4, "マージン $\\sqrt{2}$", color=RED, fontsize=8.5, ha="center")
    ax.set_xlim(-2.4, 2.4); ax.set_ylim(-0.8, 0.8); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("特徴空間の第5成分 $\\sqrt{2}\\,x_1 x_2$")
    ax.set_title("特徴空間の $\\boldsymbol{w}$ の向きに沿って見る", fontsize=9.5)
    save(fig, "appk_xor")


def fig_rbf_bumps():
    """Gaussian kernel as a similarity, and a 1-D decision function as a sum of bumps."""
    xs = np.array([-2.0, -1.0, 1.0, 2.0]); ys = np.array([1.0, -1.0, -1.0, 1.0])
    ell = 1.0
    K = _k_gauss(xs[:, None], xs[:, None], ell)
    a, b = _ksvm(K, ys)
    print("rbf 1d: K\n", np.round(K, 4), "\n alpha", a, "b", b, "f(x_i)", (a * ys) @ K + b)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax = axes[0]
    d = np.linspace(-4, 4, 400)
    for l, col, ls in [(0.5, BLUE, "--"), (1.0, NAVY, "-"), (2.0, ORANGE, "-.")]:
        ax.plot(d, np.exp(-d ** 2 / (2 * l ** 2)), color=col, lw=1.8, ls=ls, label=f"$\\ell = {l:g}$")
        ax.plot([l, -l], [np.exp(-0.5)] * 2, "o", color=col, ms=4.5, zorder=6)
    ax.axhline(np.exp(-0.5), color=GRAY, lw=0.8, ls=":")
    ax.text(-3.9, np.exp(-0.5) + 0.03, "$e^{-1/2} \\approx 0.61$", fontsize=8, color=GRAY)
    ax.set_xlabel("ずれ $x - z$"); ax.set_ylabel("$k(x, z)$"); ax.set_ylim(-0.05, 1.12)
    ax.set_title("ガウスカーネル：近いほど $1$、遠いほど $0$", fontsize=9.5); ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    t = np.linspace(-4, 4, 500)
    Kt = _k_gauss(t[:, None], xs[:, None], ell)
    f = Kt @ (a * ys) + b
    for i in range(4):
        col = RED if ys[i] > 0 else BLUE
        ax.plot(t, a[i] * ys[i] * Kt[:, i], color=col, lw=1.0, ls="--", alpha=0.9)
    ax.plot([], [], color=RED, lw=1.0, ls="--", label="$y_i = +1$ の山 $\\alpha_i\\,k(x_i, x)$")
    ax.plot([], [], color=BLUE, lw=1.0, ls="--", label="$y_i = -1$ の谷 $-\\alpha_i\\,k(x_i, x)$")
    ax.plot(t, f, color=NAVY, lw=2.2, label="決定関数 $f(x)$")
    ax.axhline(0, color=GRAY, lw=1.0)
    for c in (-1, 1):
        ax.axhline(c, color=NAVY, lw=0.8, ls=":")
    ax.scatter(xs[ys < 0], ys[ys < 0], s=55, color=BLUE, edgecolor=NAVY, zorder=6)
    ax.scatter(xs[ys > 0], ys[ys > 0], s=55, color=RED, marker="s", edgecolor="#7B241C", zorder=6)
    roots = t[:-1][np.sign(f[:-1]) != np.sign(f[1:])]
    for r in roots:
        ax.axvline(r, color=NAVY, lw=1.0, ls="--", alpha=0.6)
    print("rbf 1d roots", roots, "b", b)
    ax.set_xlabel("入力 $x$"); ax.set_ylabel("値"); ax.set_xlim(-4, 4); ax.set_ylim(-4.4, 4.6)
    ax.set_title("決定関数は、サポートベクターを中心とする山と谷の和", fontsize=9.5); ax.legend(fontsize=7.4, loc="upper center", ncol=1)
    save(fig, "appk_rbf_bumps")


def fig_rbf_grid():
    """Two-moons data: the length scale of the Gaussian kernel controls the complexity of the boundary."""
    X, y = _moons(40, 0.22, 5)
    Xt, yt = _moons(400, 0.22, 99)
    C = 10.0
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), sharey=True)
    g1 = np.linspace(-1.9, 2.9, 220); g2 = np.linspace(-1.6, 2.1, 180); G1, G2 = np.meshgrid(g1, g2)
    P = np.c_[G1.ravel(), G2.ravel()]
    for ax, ell, name in zip(axes, [0.08, 0.5, 5.0], ["小さすぎる", "適切", "大きすぎる"]):
        a, b = _ksvm(_k_gauss(X, X, ell), y, C)
        F = (_k_gauss(P, X, ell) @ (a * y) + b).reshape(G1.shape)
        tr = np.mean(np.sign(_k_gauss(X, X, ell) @ (a * y) + b) == y)
        te = np.mean(np.sign(_k_gauss(Xt, X, ell) @ (a * y) + b) == yt)
        nsv = int((a > 0).sum())
        print(f"rbf grid ell={ell}: nSV={nsv} train={tr:.3f} test={te:.3f}")
        ax.contourf(G1, G2, F, levels=[-1e9, 0, 1e9], colors=[BLUE, RED], alpha=0.10)
        ax.contour(G1, G2, F, levels=[0], colors=NAVY, linewidths=1.8)
        ax.contour(G1, G2, F, levels=[-1, 1], colors=NAVY, linewidths=0.7, linestyles="--")
        _two_class(ax, X, y, s=16, labels=False)
        ax.scatter(*X[a > 0].T, s=70, facecolor="none", edgecolor=INK_T, linewidths=0.8, zorder=6)
        ax.set_title(f"$\\ell = {ell:g}$（{name}）\nSV {nsv}件、訓練 {tr * 100:.0f}%、テスト {te * 100:.1f}%", fontsize=9)
        ax.set_xlim(-1.9, 2.9); ax.set_ylim(-1.6, 2.1); ax.set_aspect("equal"); ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    save(fig, "appk_rbf_grid")


def fig_cv_grid():
    """5-fold cross-validation accuracy over (C, ell) for the two-moons data."""
    X, y = _moons(40, 0.22, 5)
    Cs = [0.1, 1.0, 10.0, 100.0]; ells = [0.08, 0.2, 0.5, 1.0, 2.0, 5.0]
    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); folds = np.array_split(idx, 5)
    acc = np.zeros((len(Cs), len(ells)))
    for i, C in enumerate(Cs):
        for j, ell in enumerate(ells):
            ok = 0
            for f in folds:
                tr = np.setdiff1d(idx, f)
                a, b = _ksvm(_k_gauss(X[tr], X[tr], ell), y[tr], C)
                ok += np.sum(np.sign(_k_gauss(X[f], X[tr], ell) @ (a * y[tr]) + b) == y[f])
            acc[i, j] = ok / len(y)
    print("cv grid\n", np.round(acc * 100, 1))
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    im = ax.imshow(acc * 100, cmap="Blues", vmin=40, vmax=100, aspect="auto", origin="lower")
    for i in range(len(Cs)):
        for j in range(len(ells)):
            v = acc[i, j] * 100
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 80 else "black",
                    weight="bold" if v >= acc.max() * 100 - 1e-9 else "normal")
    ax.set_xticks(range(len(ells))); ax.set_xticklabels([f"{e:g}" for e in ells])
    ax.set_yticks(range(len(Cs))); ax.set_yticklabels([f"{c:g}" for c in Cs])
    ax.set_xlabel("ガウスカーネルの幅 $\\ell$"); ax.set_ylabel("$C$"); ax.grid(False)
    ax.set_title("5分割交差検証の正解率（%）", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    save(fig, "appk_cv_grid")


def fig_krr():
    """Kernel ridge regression on the 11 points of chapter 1."""
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 11); y = np.sin(2 * np.pi * x) * 0.8 + rng.normal(0, 0.18, x.size)
    xs = np.linspace(-0.02, 1.02, 300)
    ell = 0.15
    K = _k_gauss(x[:, None], x[:, None], ell); Ks = _k_gauss(xs[:, None], x[:, None], ell)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
    for ax, lam, lab in zip(axes, [1e-6, 1e-2, 1.0], ["10^{-6}", "0.01", "1"]):
        c = np.linalg.solve(K + lam * np.eye(11), y)
        ax.plot(xs, np.sin(2 * np.pi * xs) * 0.8, color=GRAY, ls="--", lw=1.2, label="真の関係")
        ax.plot(xs, Ks @ c, color=RED, lw=1.8, label="カーネルリッジ回帰")
        ax.scatter(x, y, s=22, color=NAVY, zorder=5, label="訓練データ")
        tr = np.mean((K @ c - y) ** 2)
        print(f"krr lam={lam}: train mse {tr:.4f}  |c| max {np.abs(c).max():.2f}")
        ax.set_title(f"$\\lambda = {lab}$", fontsize=9.5); ax.set_xlabel("$x$"); ax.set_ylim(-1.6, 1.6)
    axes[0].set_ylabel("$y$"); axes[0].legend(fontsize=7.3, loc="lower left")
    save(fig, "appk_krr")


# ---------------------------------------------------------------- chapter 11 (neural networks)
def _act(name):
    """Activation function and its derivative (as a function of the pre-activation z)."""
    if name == "tanh":
        return np.tanh, lambda z: 1 - np.tanh(z) ** 2
    if name == "relu":
        return lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)
    if name == "sigmoid":
        sg = lambda z: 1 / (1 + np.exp(-z))
        return sg, lambda z: sg(z) * (1 - sg(z))
    raise ValueError(name)


def _mlp_init(sizes, rng, scale=None):
    """Weights ~ N(0, scale^2 / n_in) (scale=1: LeCun), zero biases."""
    sc = 1.0 if scale is None else scale
    return [[rng.normal(0, sc / np.sqrt(m), (n, m)), np.zeros(n)] for m, n in zip(sizes[:-1], sizes[1:])]


def _mlp_forward(P, X, act):
    """Forward pass. Hidden layers use `act`, the output layer is linear (logit). Returns zs, as_ (as_[0] = X)."""
    h, _ = _act(act)
    A = [X]; Z = []
    for l, (W, b) in enumerate(P):
        z = A[-1] @ W.T + b
        Z.append(z)
        A.append(z if l == len(P) - 1 else h(z))
    return Z, A


def _mlp_grad(P, X, y, act, wd=0.0):
    """Mean cross-entropy loss with a sigmoid output, and its gradient by backpropagation."""
    _, dh = _act(act)
    Z, A = _mlp_forward(P, X, act)
    logit = Z[-1][:, 0]
    p = 1 / (1 + np.exp(-logit))
    loss = np.mean(np.logaddexp(0, logit) - y * logit)
    delta = ((p - y) / len(y))[:, None]
    G = [None] * len(P)
    for l in range(len(P) - 1, -1, -1):
        G[l] = [delta.T @ A[l] + wd * P[l][0], delta.sum(0)]
        if l > 0:
            delta = (delta @ P[l][0]) * dh(Z[l - 1])
    return loss, G


def _mlp_train(X, y, sizes, act="tanh", lr=0.5, steps=2000, seed=0, wd=0.0, adam=False, scale=None, record=0):
    """Full-batch gradient descent (or Adam). Returns parameters and the loss history."""
    rng = np.random.default_rng(seed)
    P = _mlp_init(sizes, rng, scale)
    hist = []; snaps = []
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in P]; v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in P]
    for t in range(1, steps + 1):
        loss, G = _mlp_grad(P, X, y, act, wd)
        hist.append(loss)
        if record and (t - 1) % record == 0:
            snaps.append([[W.copy(), b.copy()] for W, b in P])
        for l in range(len(P)):
            for k in range(2):
                if adam:
                    m[l][k] = 0.9 * m[l][k] + 0.1 * G[l][k]; v[l][k] = 0.999 * v[l][k] + 0.001 * G[l][k] ** 2
                    P[l][k] -= lr * (m[l][k] / (1 - 0.9 ** t)) / (np.sqrt(v[l][k] / (1 - 0.999 ** t)) + 1e-8)
                else:
                    P[l][k] -= lr * G[l][k]
    return (P, np.array(hist), snaps) if record else (P, np.array(hist))


def _mlp_logit(P, X, act):
    return _mlp_forward(P, X, act)[0][-1][:, 0]


_XOR_X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
_XOR_Y = np.array([0.0, 0.0, 1.0, 1.0])


def _pts01(ax, X, y, s=70, labels=True):
    """Scatter with y in {0, 1}: blue circles for 0, red squares for 1."""
    ax.scatter(*X[y == 0].T, s=s, color=BLUE, edgecolor=NAVY, zorder=5, label="$y = 0$" if labels else None)
    ax.scatter(*X[y == 1].T, s=s, color=RED, marker="s", edgecolor="#7B241C", zorder=5, label="$y = 1$" if labels else None)


def fig_nn_xor_step():
    """XOR with two step neurons (OR and AND): the hidden space is linearly separable."""
    X, y = _XOR_X, _XOR_Y
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    ax = axes[0]
    t = np.array([-0.6, 1.6])
    ax.fill_between(t, 0.5 - t, 1.5 - t, color=RED, alpha=0.10, lw=0)
    ax.plot(t, 0.5 - t, color=GREEN, lw=1.8, label="ニューロン1の境界 $x_1 + x_2 = 0.5$")
    ax.plot(t, 1.5 - t, color=ORANGE, lw=1.8, ls="--", label="ニューロン2の境界 $x_1 + x_2 = 1.5$")
    _pts01(ax, X, y)
    for p in X:
        ax.text(p[0] + 0.07, p[1] + 0.09, f"$({p[0]:g}, {p[1]:g})$", fontsize=8.5)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("入力の空間：1本の直線では分けられない", fontsize=9.5); ax.legend(fontsize=7.4, loc="lower left")
    ax = axes[1]
    H = np.c_[(X.sum(1) > 0.5).astype(float), (X.sum(1) > 1.5).astype(float)]
    ax.fill_between(t, t - 0.5, -0.6, color=RED, alpha=0.10, lw=0)
    ax.plot(t, t - 0.5, color=NAVY, lw=1.9, label="出力のニューロンの境界 $a_1 - a_2 = 0.5$")
    _pts01(ax, H, y, labels=False)
    ax.text(0.06, 0.1, "$(0,0)$ から", fontsize=8.5); ax.text(1.07, -0.02, "$(0,1)$ と $(1,0)$ から\n（2件が重なる）", fontsize=8.5, va="top")
    ax.text(0.62, 1.07, "$(1,1)$ から", fontsize=8.5)
    ax.set_xlim(-0.6, 1.9); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal")
    ax.set_xlabel("ニューロン1の出力 $a_1$"); ax.set_ylabel("ニューロン2の出力 $a_2$")
    ax.set_title("中間層の出力の空間：1本の直線で分けられる", fontsize=9.5); ax.legend(fontsize=7.4, loc="upper left")
    save(fig, "ch11_xor_step")


def fig_nn_activations():
    """Activation functions and their derivatives."""
    z = np.linspace(-5, 5, 600)
    sg = 1 / (1 + np.exp(-z))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    ax = axes[0]
    ax.plot(z, (z > 0).astype(float), color=GRAY, lw=1.3, ls=":", label="ステップ関数")
    ax.plot(z, sg, color=NAVY, lw=2.0, label="シグモイド $\\sigma(z)$")
    ax.plot(z, np.tanh(z), color=GREEN, lw=1.8, ls="--", label="$\\tanh(z)$")
    ax.plot(z, np.maximum(z, 0), color=RED, lw=1.8, ls="-.", label="ReLU $\\max(0, z)$")
    ax.axhline(0, color="0.6", lw=0.7); ax.axvline(0, color="0.6", lw=0.7)
    ax.set_ylim(-1.3, 3.0); ax.set_xlabel("$z$"); ax.set_ylabel("$h(z)$"); ax.set_title("活性化関数", fontsize=9.5); ax.legend(fontsize=7.8, loc="upper left")
    ax = axes[1]
    ax.plot(z, sg * (1 - sg), color=NAVY, lw=2.0, label="シグモイドの微分（最大 $0.25$）")
    ax.plot(z, 1 - np.tanh(z) ** 2, color=GREEN, lw=1.8, ls="--", label="$\\tanh$ の微分（最大 $1$）")
    ax.plot(z, (z > 0).astype(float), color=RED, lw=1.8, ls="-.", label="ReLU の微分（$0$ または $1$）")
    ax.axhline(0, color="0.6", lw=0.7); ax.axvline(0, color="0.6", lw=0.7)
    ax.set_ylim(-0.1, 1.45); ax.set_xlabel("$z$"); ax.set_ylabel("$h'(z)$"); ax.set_title("活性化関数の微分", fontsize=9.5); ax.legend(fontsize=7.8, loc="upper left")
    save(fig, "ch11_activations")


def _node(ax, xy, text, r=0.32, fc="white", ec=NAVY, fs=9, color=INK_T):
    ax.add_patch(plt.Circle(xy, r, fc=fc, ec=ec, lw=1.3, zorder=4))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, zorder=5, color=color)


def _edge(ax, p, q, r=0.32, color=GRAY, lw=0.9, **kw):
    p = np.array(p, float); q = np.array(q, float); u = (q - p) / np.linalg.norm(q - p)
    ax.annotate("", xy=q - r * u, xytext=p + r * u, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, **kw), zorder=2)


def fig_nn_xor_net():
    """Wiring diagram of the three step neurons that compute XOR."""
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    xin = [(0, 2.4), (0, 0.4)]; hid = [(3.6, 2.4), (3.6, 0.4)]; out = (7.2, 1.4); r = 0.42
    cols = [GREEN, ORANGE]; fcs = ["#E8F3EC", "#FDF1E3"]
    for i, p in enumerate(xin):
        _node(ax, p, f"$x_{i + 1}$", r=r, fc="#EAF1F8", fs=10)
        for q in hid:
            _edge(ax, p, q, r=r, color=NAVY, lw=1.1)
    for j, q in enumerate(hid):
        _node(ax, q, f"$a_{j + 1}$", r=r, fc=fcs[j], ec=cols[j], fs=10)
        _edge(ax, q, out, r=r, color=NAVY, lw=1.1)
    _node(ax, out, "$\\hat{y}$", r=r, fc="#FBEAE8", ec=RED, fs=10)
    bb = dict(fc="white", ec="none", pad=1.0)
    # weights on the edges (all input-to-hidden weights are 1)
    for xy in [(1.8, 2.4), (1.8, 0.4), (0.9, 1.9), (0.9, 0.9)]:
        ax.text(*xy, "$1$", ha="center", va="center", fontsize=9.5, color=NAVY, bbox=bb, zorder=3)
    ax.text(5.4, 1.9, "$1$", ha="center", va="center", fontsize=9.5, color=NAVY, bbox=bb, zorder=3)
    ax.text(5.4, 0.9, "$-1$", ha="center", va="center", fontsize=9.5, color=NAVY, bbox=bb, zorder=3)
    # biases and the computation of each neuron
    ax.text(3.6, 3.05, "ニューロン1（OR）\n$a_1 = h(x_1 + x_2 - 0.5)$", ha="center", va="bottom", fontsize=9, color=GREEN)
    ax.text(3.6, -0.25, "ニューロン2（AND）\n$a_2 = h(x_1 + x_2 - 1.5)$", ha="center", va="top", fontsize=9, color=ORANGE)
    ax.text(7.2, 2.05, "出力のニューロン\n$\\hat{y} = h(a_1 - a_2 - 0.5)$", ha="center", va="bottom", fontsize=9, color=RED)
    ax.text(0, 3.05, "入力", ha="center", va="bottom", fontsize=9, color=NAVY)
    ax.set_xlim(-0.9, 9.0); ax.set_ylim(-1.3, 4.0); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch11_xor_net")


def fig_nn_diagram():
    """Structure of a two-layer network (2 inputs, 3 hidden units, 1 output)."""
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    xin = [(0, 2.4), (0, 0.6)]; hid = [(3.2, 3.0), (3.2, 1.5), (3.2, 0.0)]; out = (6.4, 1.5)
    for i, p in enumerate(xin):
        _node(ax, p, f"$x_{i + 1}$", fc="#EAF1F8")
        for q in hid:
            _edge(ax, p, q)
    for j, q in enumerate(hid):
        _node(ax, q, f"$a^{{(1)}}_{j + 1}$", fc="#FDF1E3", ec=ORANGE, fs=8.5)
        _edge(ax, q, out)
    _node(ax, out, "$a^{(2)}$", fc="#FBEAE8", ec=RED, fs=9)
    ax.annotate("", xy=(8.0, 1.5), xytext=(6.72, 1.5), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9))
    ax.text(8.1, 1.5, "予測 $\\hat{y}$", fontsize=9.5, va="center")
    ax.text(0, 3.75, "入力層", ha="center", fontsize=9.5, color=NAVY); ax.text(3.2, 3.75, "中間層（隠れ層）", ha="center", fontsize=9.5, color=ORANGE)
    ax.text(6.4, 3.75, "出力層", ha="center", fontsize=9.5, color=RED)
    ax.text(1.6, -0.95, "第1層\n$\\boldsymbol{z}^{(1)} = \\boldsymbol{W}^{(1)}\\boldsymbol{x} + \\boldsymbol{b}^{(1)}$\n$\\boldsymbol{a}^{(1)} = h(\\boldsymbol{z}^{(1)})$", ha="center", va="top", fontsize=8.8)
    ax.text(4.8, -0.95, "第2層\n$z^{(2)} = \\boldsymbol{w}^{(2)\\top}\\boldsymbol{a}^{(1)} + b^{(2)}$\n$a^{(2)} = h_{\\mathrm{out}}(z^{(2)})$", ha="center", va="top", fontsize=8.8)
    ax.text(1.45, 2.95, "$W^{(1)}_{11}$", fontsize=8, color=GRAY); ax.text(1.4, 0.05, "$W^{(1)}_{32}$", fontsize=8, color=GRAY)
    ax.text(4.75, 2.55, "$w^{(2)}_{1}$", fontsize=8, color=GRAY); ax.text(4.75, 0.45, "$w^{(2)}_{3}$", fontsize=8, color=GRAY)
    ax.set_xlim(-0.8, 9.3); ax.set_ylim(-2.3, 4.1); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch11_network")


def fig_nn_relu_xor():
    """A hand-made ReLU network that computes XOR."""
    X, y = _XOR_X, _XOR_Y
    f = lambda s: np.maximum(s, 0) - 2 * np.maximum(s - 1, 0)
    assert np.allclose(f(X.sum(1)), y)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = axes[0]
    s = np.linspace(-1, 3, 400)
    ax.plot(s, np.maximum(s, 0), color=GREEN, lw=1.5, ls="--", label="$a_1 = \\max(0, s)$")
    ax.plot(s, -2 * np.maximum(s - 1, 0), color=ORANGE, lw=1.5, ls="-.", label="$-2a_2 = -2\\max(0, s - 1)$")
    ax.plot(s, f(s), color=NAVY, lw=2.2, label="出力 $a_1 - 2a_2$")
    ax.axhline(0.5, color=RED, lw=0.9, ls=":")
    ax.scatter([0, 2], [0, 0], s=60, color=BLUE, edgecolor=NAVY, zorder=5); ax.scatter([1], [1], s=60, color=RED, marker="s", edgecolor="#7B241C", zorder=5)
    ax.set_xlabel("$s = x_1 + x_2$"); ax.set_ylabel("値"); ax.set_ylim(-2.3, 3.1); ax.set_title("折れ線を足し合わせて山を作る", fontsize=9.5); ax.legend(fontsize=7.2, loc="upper left")
    ax = axes[1]
    g = np.linspace(-0.6, 1.6, 300); G1, G2 = np.meshgrid(g, g); F = f(G1 + G2)
    ax.contourf(G1, G2, F, levels=[0.5, 10], colors=[RED], alpha=0.10)
    ax.contour(G1, G2, F, levels=[0.5], colors=NAVY, linewidths=1.8)
    cs = ax.contour(G1, G2, F, levels=[-0.5, 0, 0.25, 0.75, 1.0], colors=GRAY, linewidths=0.6)
    _pts01(ax, X, y)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("入力の空間：出力が $0.5$ を超える帯", fontsize=9.5); ax.legend(fontsize=7.4, loc="lower left")
    ax = axes[2]
    H = np.c_[np.maximum(X.sum(1), 0), np.maximum(X.sum(1) - 1, 0)]
    t = np.array([-0.4, 2.6])
    ax.fill_between(t, (t - 0.5) / 2, -0.6, color=RED, alpha=0.10, lw=0)
    ax.plot(t, (t - 0.5) / 2, color=NAVY, lw=1.8, label="$a_1 - 2a_2 = 0.5$")
    _pts01(ax, H, y, labels=False)
    ax.text(0.08, 0.12, "$(0,0)$", fontsize=8.5); ax.text(1.0, -0.2, "$(0,1)$、$(1,0)$", fontsize=8.5, ha="center", va="top"); ax.text(2.0, 1.12, "$(1,1)$", fontsize=8.5, ha="center")
    ax.set_xlim(-0.4, 2.6); ax.set_ylim(-0.6, 1.6); ax.set_xlabel("$a_1$"); ax.set_ylabel("$a_2$")
    ax.set_title("中間層の出力の空間", fontsize=9.5); ax.legend(fontsize=7.4, loc="upper left")
    save(fig, "ch11_relu_xor")


def fig_nn_relu_pieces():
    """One-dimensional ReLU networks are piecewise-linear functions; more units give a better approximation."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax = axes[0]
    x = np.linspace(0, 1, 500)
    units = [(1.5, 0.0), (-3.0, 0.3), (3.5, 0.7)]
    tot = np.zeros_like(x)
    for (c, k), col, ls in zip(units, [GREEN, ORANGE, BLUE], ["--", "-.", ":"]):
        u = c * np.maximum(x - k, 0); tot += u
        ax.plot(x, u, color=col, lw=1.4, ls=ls, label=f"${c:g}\\,\\max(0,\\ x - {k:g})$")
        ax.axvline(k, color=col, lw=0.6, ls=":")
    ax.plot(x, tot, color=NAVY, lw=2.2, label="3つの和")
    ax.set_xlabel("$x$"); ax.set_ylabel("値"); ax.set_title("ReLU の和は折れ線になる", fontsize=9.5); ax.legend(fontsize=7.4, loc="lower left")
    print("relu pieces: slopes", 1.5, 1.5 - 3.0, 1.5 - 3.0 + 3.5, "values at 0.3, 0.7, 1:", 0.45, 0.45 - 1.5 * 0.4, 0.45 - 0.6 + 2 * 0.3)
    ax = axes[1]
    target = np.sin(2 * np.pi * x)
    ax.plot(x, target, color=GRAY, lw=1.3, ls="--", label="目標 $\\sin(2\\pi x)$")
    for H, col, ls in [(2, ORANGE, "-."), (4, GREEN, "--"), (16, RED, "-")]:
        kn = np.arange(H) / H
        Phi = np.c_[np.ones_like(x), np.maximum(x[:, None] - kn[None, :], 0)]
        c = np.linalg.lstsq(Phi, target, rcond=None)[0]
        err = np.max(np.abs(Phi @ c - target))
        print(f"relu fit H={H}: max err {err:.3f}")
        ax.plot(x, Phi @ c, color=col, lw=1.6, ls=ls, label=f"中間層 {H} 個（最大誤差 {err:.2f}）")
    ax.set_xlabel("$x$"); ax.set_ylabel("値"); ax.set_title("ニューロンを増やすと近似がよくなる", fontsize=9.5); ax.legend(fontsize=7.4, loc="upper right")
    save(fig, "ch11_relu_pieces")


def _box(ax, xy, text, w=1.1, h=0.62, fc="white", ec=NAVY, fs=9):
    ax.add_patch(mpatches.FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=1.2, zorder=4))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, zorder=5)


def fig_nn_compgraph():
    """Computational graph of one sigmoid neuron with the cross-entropy loss: forward values and backward derivatives."""
    x, w, b, y = 2.0, 0.5, -1.0, 1.0
    z = w * x + b; a = 1 / (1 + np.exp(-z)); L = -np.log(a)
    dLda = -1 / a; dadz = a * (1 - a); dLdz = dLda * dadz
    print("compgraph: z", z, "a", a, "L", L, "dL/da", dLda, "da/dz", dadz, "dL/dz", dLdz, "dL/dw", dLdz * x, "dL/db", dLdz)
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    pos = {"w": (0, 2.7), "x": (0, 1.2), "b": (0, -0.3), "z": (3.9, 1.2), "a": (7.7, 1.2), "L": (11.5, 1.2)}
    _box(ax, pos["w"], "$w = 0.5$", w=1.2, fc="#EAF1F8"); _box(ax, pos["x"], "$x = 2$", w=1.2, fc="#F2F2F2", ec=GRAY); _box(ax, pos["b"], "$b = -1$", w=1.2, fc="#EAF1F8")
    _box(ax, pos["z"], "$z = wx + b$", w=1.6); _box(ax, pos["a"], "$a = \\sigma(z)$", w=1.6); _box(ax, pos["L"], "$L = -\\log a$", w=1.7, fc="#FBEAE8", ec=RED)
    def pair(s, e, off):
        s = np.array(s, float); e = np.array(e, float); o = np.array(off, float)
        ax.annotate("", xy=e + o, xytext=s + o, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1))
        ax.annotate("", xy=s - o, xytext=e - o, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1, ls="--"))
    pair((0.7, 2.6), (3.0, 1.45), (0.03, 0.08)); pair((0.7, -0.2), (3.0, 0.95), (-0.03, 0.08))
    ax.annotate("", xy=(3.0, 1.2), xytext=(0.7, 1.2), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1))
    pair((4.8, 1.2), (6.8, 1.2), (0, 0.08)); pair((8.6, 1.2), (10.55, 1.2), (0, 0.08))
    ax.text(5.8, 1.42, "$z = 0$", ha="center", va="bottom", fontsize=8.6, color=NAVY)
    ax.text(9.57, 1.42, "$a = 0.5$", ha="center", va="bottom", fontsize=8.6, color=NAVY)
    ax.text(11.5, 1.72, "$L = 0.693$", ha="center", va="bottom", fontsize=8.6, color=NAVY)
    ax.text(9.57, 0.72, "$\\dfrac{\\partial L}{\\partial a} = -\\dfrac{1}{a} = -2$", ha="center", va="top", fontsize=8.6, color=RED)
    ax.text(5.8, 0.72, "$\\dfrac{\\partial L}{\\partial z} = -2 \\times 0.25 = -0.5$", ha="center", va="top", fontsize=8.6, color=RED)
    ax.text(7.7, 1.72, "この箱の微分\n$\\partial a/\\partial z = a(1 - a) = 0.25$", ha="center", va="bottom", fontsize=8.0, color=GRAY)
    ax.text(3.9, 1.72, "この箱の微分\n$\\partial z/\\partial w = x = 2$、$\\partial z/\\partial b = 1$", ha="center", va="bottom", fontsize=8.0, color=GRAY)
    ax.text(0, 3.2, "$\\dfrac{\\partial L}{\\partial w} = -0.5 \\times 2 = -1$", ha="center", va="bottom", fontsize=8.6, color=RED)
    ax.text(0, -0.8, "$\\dfrac{\\partial L}{\\partial b} = -0.5 \\times 1 = -0.5$", ha="center", va="top", fontsize=8.6, color=RED)
    ax.plot([], [], color=NAVY, lw=1.1, label="順方向：値を計算する"); ax.plot([], [], color=RED, lw=1.1, ls="--", label="逆方向：微分を掛けながら戻る")
    ax.legend(fontsize=8.2, loc="lower right", frameon=False)
    ax.set_xlim(-1.6, 12.6); ax.set_ylim(-1.7, 4.0); ax.axis("off")
    save(fig, "ch11_compgraph")


def fig_nn_bp_steps():
    """Four stages of backpropagation in a two-layer network, one diagram per stage."""
    titles = ["段階1：出力層の誤差信号", "段階2：出力層の重みについての微分", "段階3：誤差信号を中間層に戻す", "段階4：中間層の重みについての微分"]
    FADE = "#C9CED3"; MUTE = "#D98880"

    def arrow(ax, p, q, color=GRAY, lw=1.1, ls="-", z=2):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=z)

    def rbox(ax, xy, w, h, text, ec=NAVY, fc="white", lw=1.3, fs=10):
        ax.add_patch(mpatches.FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.04", fc=fc, ec=ec, lw=lw, zorder=4))
        ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, zorder=5)

    for st in (1, 2, 3, 4):
        fig, ax = plt.subplots(figsize=(8.6, 3.0))
        # faded part: the other inputs and the other hidden neurons
        ax.add_patch(plt.Circle((0, 0.5), 0.38, fc="white", ec=FADE, lw=1.1, zorder=4))
        rbox(ax, (3.6, 0.5), 1.6, 0.66, "", ec=FADE, lw=1.1)
        for p, q in [((0.4, 2.2), (2.74, 0.62)), ((0.4, 0.6), (2.74, 2.18)), ((0.4, 0.5), (2.74, 0.5)), ((4.46, 0.5), (6.54, 1.22))]:
            arrow(ax, p, q, color=FADE, lw=0.9, z=1)
        # focused path: x_k -> neuron j -> output -> loss
        ax.add_patch(plt.Circle((0, 2.3), 0.38, fc="#EAF1F8", ec=NAVY, lw=1.3, zorder=4)); ax.text(0, 2.3, "$x_k$", ha="center", va="center", fontsize=10.5, zorder=5)
        rbox(ax, (3.6, 2.3), 1.6, 0.66, "$z^{(1)}_j \\rightarrow a^{(1)}_j$", ec=RED if st == 3 else ORANGE, fc="#FDF1E3", lw=2.4 if st == 3 else 1.3)
        rbox(ax, (7.4, 1.4), 1.6, 0.66, "$z^{(2)} \\rightarrow \\hat{y}$", ec=RED, fc="#FBEAE8", lw=2.4 if st == 1 else 1.3)
        rbox(ax, (10.0, 1.4), 0.7, 0.66, "$L$", ec=GRAY, fc="#F2F3F4")
        e1 = ((0.4, 2.3), (2.74, 2.3)); e2 = ((4.46, 2.25), (6.54, 1.6))
        arrow(ax, *e1, color=RED if st == 4 else NAVY, lw=3.0 if st == 4 else 1.2)
        arrow(ax, *e2, color=RED if st == 2 else NAVY, lw=3.0 if st == 2 else 1.2)
        arrow(ax, (8.26, 1.5), (9.6, 1.5), color=NAVY, lw=1.2)
        ax.text(1.55, 2.45, "$W^{(1)}_{jk}$", ha="center", va="bottom", fontsize=10, color=RED if st == 4 else NAVY)
        ax.text(5.65, 2.02, "$w^{(2)}_j$", ha="left", va="bottom", fontsize=10, color=RED if st == 2 else NAVY)
        ax.text(3.6, 2.72, "活性化関数 $h$", ha="center", va="bottom", fontsize=7.5, color=GRAY) if st == 1 else None
        # backward flow from the loss to the output neuron
        arrow(ax, (9.6, 1.27), (8.3, 1.27), color=RED if st == 1 else MUTE, lw=1.6 if st == 1 else 1.1, ls="--")
        if st == 1:
            ax.text(7.4, 0.72, "$\\delta^{(2)} = \\frac{\\partial L}{\\partial z^{(2)}} = \\hat{y} - y$", ha="center", va="top", fontsize=12, color=RED)
            ax.text(8.95, 1.14, "損失から戻る", ha="center", va="top", fontsize=7.5, color=RED)
        else:
            ax.text(7.4, 0.86, "$\\delta^{(2)}$", ha="center", va="top", fontsize=11, color=RED if st in (2, 3) else MUTE)
        if st == 2:
            ax.text(6.0, 3.05, "$\\frac{\\partial L}{\\partial w^{(2)}_j} = \\delta^{(2)}\\, a^{(1)}_j$", ha="center", va="bottom", fontsize=12.5, color=RED)
            ax.annotate("入ってくる値 $a^{(1)}_j$", xy=(4.5, 2.24), xytext=(4.3, 2.85), fontsize=7.8, color=RED, ha="right", va="bottom", arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
            ax.annotate("誤差信号 $\\delta^{(2)}$", xy=(6.75, 1.72), xytext=(7.1, 2.45), fontsize=7.8, color=RED, ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
        if st >= 3:
            # backward flow from the output neuron to hidden neuron j, along the same connection
            arrow(ax, (6.5, 1.3), (4.5, 1.93), color=RED if st == 3 else MUTE, lw=1.6 if st == 3 else 1.1, ls="--")
        if st == 3:
            ax.text(5.35, 1.42, "$\\times\\, w^{(2)}_j$", ha="right", va="top", fontsize=10.5, color=RED)
            ax.text(3.6, 1.82, "$\\times\\, h'(z^{(1)}_j)$", ha="center", va="top", fontsize=10.5, color=RED)
            ax.text(3.6, 2.82, "$\\delta^{(1)}_j = \\delta^{(2)}\\, w^{(2)}_j\\, h'(z^{(1)}_j)$", ha="center", va="bottom", fontsize=12.5, color=RED)
        if st == 4:
            ax.text(3.6, 2.76, "誤差信号 $\\delta^{(1)}_j$", ha="center", va="bottom", fontsize=9.5, color=RED)
            ax.text(1.3, 3.2, "$\\frac{\\partial L}{\\partial W^{(1)}_{jk}} = \\delta^{(1)}_j\\, x_k$", ha="center", va="bottom", fontsize=12.5, color=RED)
            ax.annotate("入ってくる値 $x_k$", xy=(0.7, 2.27), xytext=(1.0, 1.75), fontsize=7.8, color=RED, ha="left", va="top", bbox=dict(fc="white", ec="none", pad=1.0), zorder=6, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
        ax.text(-0.75, 3.95, titles[st - 1], ha="left", va="top", fontsize=10, color=INK_T, fontweight="bold")
        ax.set_xlim(-0.8, 10.7); ax.set_ylim(0.0, 4.0); ax.set_aspect("equal"); ax.axis("off")
        save(fig, f"ch11_bp_step{st}")


def fig_nn_backprop():
    """Numerical example of backpropagation in a 2-2-1 ReLU network."""
    x = np.array([1.0, 2.0]); y = 1.0
    W1 = np.array([[1.0, 1.0], [1.0, -1.0]]); b1 = np.array([0.0, 0.5]); w2 = np.array([0.5, -1.0]); b2 = 0.5
    def fwd(W1, b1, w2, b2):
        z1 = W1 @ x + b1; a1 = np.maximum(z1, 0); yh = w2 @ a1 + b2
        return z1, a1, yh, 0.5 * (yh - y) ** 2
    z1, a1, yh, L = fwd(W1, b1, w2, b2)
    d2 = yh - y; d1 = d2 * w2 * (z1 > 0)
    gW1 = np.outer(d1, x)
    eps = 1e-6; num = np.zeros_like(W1)
    for i in range(2):
        for j in range(2):
            Wp = W1.copy(); Wp[i, j] += eps; Wm = W1.copy(); Wm[i, j] -= eps
            num[i, j] = (fwd(Wp, b1, w2, b2)[3] - fwd(Wm, b1, w2, b2)[3]) / (2 * eps)
    assert np.allclose(num, gW1, atol=1e-6)
    eta = 0.1
    L2 = fwd(W1 - eta * gW1, b1 - eta * d1, w2 - eta * d2 * a1, b2 - eta * d2)
    print("backprop ex: z1", z1, "a1", a1, "yhat", yh, "L", L, "d2", d2, "d1", d1, "gW1", gW1.tolist(), "gw2", d2 * a1, "after:", L2[2], L2[3])
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    xin = [(0, 2.6), (0, 0.4)]; hid = [(3.6, 2.6), (3.6, 0.4)]; out = (7.2, 1.5); r = 0.42
    _node(ax, xin[0], "$x_1 = 1$", r=r, fc="#F2F2F2", ec=GRAY, fs=8.3); _node(ax, xin[1], "$x_2 = 2$", r=r, fc="#F2F2F2", ec=GRAY, fs=8.3)
    _node(ax, hid[0], "$z = 3$\n$a = 3$", r=0.5, fc="#FDF1E3", ec=ORANGE, fs=8.3); _node(ax, hid[1], "$z = -0.5$\n$a = 0$", r=0.5, fc="#FDF1E3", ec=ORANGE, fs=8.3)
    _node(ax, out, "$\\hat{y} = 2$", r=0.5, fc="#FBEAE8", ec=RED, fs=8.8)
    lab = [[("$1$", (1.5, 2.78)), ("$1$", (1.15, 1.25))], [("$1$", (1.15, 1.95)), ("$-1$", (1.5, 0.2))]]
    for j, q in enumerate(hid):
        for i, p in enumerate(xin):
            _edge(ax, p, q, r=0.5, color=NAVY)
            ax.text(*lab[j][i][1], lab[j][i][0], fontsize=8.5, color=NAVY, ha="center")
        _edge(ax, q, out, r=0.5, color=NAVY)
    ax.text(5.4, 2.3, "$0.5$", fontsize=8.5, color=NAVY); ax.text(5.4, 0.62, "$-1$", fontsize=8.5, color=NAVY)
    ax.text(3.6, 3.3, "$b^{(1)}_1 = 0$", fontsize=8, ha="center", color=NAVY); ax.text(3.6, -0.3, "$b^{(1)}_2 = 0.5$", fontsize=8, ha="center", va="top", color=NAVY)
    ax.text(7.2, 2.2, "$b^{(2)} = 0.5$", fontsize=8, ha="center", color=NAVY)
    ax.annotate("", xy=(9.0, 1.5), xytext=(7.75, 1.5), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.0))
    ax.text(9.1, 1.5, "$L = \\frac{1}{2}(\\hat{y} - y)^2 = 0.5$\n（正解 $y = 1$）", fontsize=8.8, va="center")
    ax.text(7.2, 0.72, "$\\delta^{(2)} = \\hat{y} - y = 1$", fontsize=8.5, color=RED, ha="center", va="top")
    ax.text(3.6, 1.95, "$\\delta^{(1)}_1 = 1 \\times 0.5 \\times 1 = 0.5$", fontsize=8.5, color=RED, ha="center", va="top")
    ax.text(3.6, 1.05, "$\\delta^{(1)}_2 = 1 \\times (-1) \\times 0 = 0$", fontsize=8.5, color=RED, ha="center", va="bottom")
    ax.annotate("", xy=(4.3, 1.5), xytext=(6.6, 1.5), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3, ls="--"))
    ax.text(5.45, 1.58, "誤差を逆向きに伝える", fontsize=8, color=RED, ha="center")
    ax.plot([], [], color=NAVY, lw=1.1, label="順伝播（紺）：値 $z$、$a$、$\\hat{y}$"); ax.plot([], [], color=RED, lw=1.1, ls="--", label="逆伝播（赤）：誤差信号 $\\delta$")
    ax.legend(fontsize=8, loc="lower right", frameon=False, bbox_to_anchor=(1.0, -0.08))
    ax.set_xlim(-0.8, 11.6); ax.set_ylim(-0.9, 3.7); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "ch11_backprop")


def fig_nn_train_xor():
    """Training a 2-2-1 network on XOR from different initial values."""
    X, y = _XOR_X, _XOR_Y
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
    ax = axes[0]
    res = {}
    for H in (2, 4):
        ok = 0; runs = []
        for seed in range(20):
            P, hist = _mlp_train(X, y, [2, H, 1], act="tanh", lr=0.5, steps=3000, seed=seed, scale=2.0)
            good = bool(np.all((_mlp_logit(P, X, "tanh") > 0) == (y > 0.5)))
            ok += good; runs.append((seed, hist, good, P))
        res[H] = (ok, runs)
        print(f"train xor H={H}: success {ok}/20, final losses", np.round(sorted(r[1][-1] for r in runs), 3))
    for seed, hist, good, P in res[2][1]:
        ax.plot(hist, color=NAVY if good else RED, lw=0.9, alpha=0.75)
    ax.plot([], [], color=NAVY, lw=1.2, label=f"4件とも正しく分類（{res[2][0]} 回）"); ax.plot([], [], color=RED, lw=1.2, label=f"途中で止まる（{20 - res[2][0]} 回）")
    ax.set_xscale("log"); ax.set_xlabel("更新の回数"); ax.set_ylabel("損失（交差エントロピーの平均）"); ax.set_title("中間層 2 個：初期値を変えた 20 回", fontsize=9.5); ax.legend(fontsize=7.5, loc="lower left")
    g = np.linspace(-0.6, 1.6, 200); G1, G2 = np.meshgrid(g, g); Pg = np.c_[G1.ravel(), G2.ravel()]
    for ax, want, title in [(axes[1], True, "成功した例"), (axes[2], False, "失敗した例")]:
        sel = [r for r in res[2][1] if r[2] == want]
        if not sel:
            ax.axis("off"); continue
        seed, hist, good, P = sel[0]
        F = (1 / (1 + np.exp(-_mlp_logit(P, Pg, "tanh")))).reshape(G1.shape)
        cf = ax.contourf(G1, G2, F, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.55)
        ax.contour(G1, G2, F, levels=[0.5], colors=NAVY, linewidths=1.8)
        _pts01(ax, X, y, labels=False)
        pr = 1 / (1 + np.exp(-_mlp_logit(P, X, "tanh")))
        print(f"  {title}: seed {seed} final loss {hist[-1]:.4f} probs {np.round(pr, 3)}")
        for p, q in zip(X, pr):
            ax.text(p[0] + 0.08, p[1] + 0.1, f"{q:.2f}", fontsize=8.5)
        ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
        ax.set_title(f"{title}（損失 {hist[-1]:.3f}）", fontsize=9.5)
    save(fig, "ch11_train_xor")


def fig_nn_init():
    """Scale of the initial weights and the spread of activations across layers (tanh, width 200, 10 layers)."""
    rng = np.random.default_rng(0)
    n, Lyr = 200, 10
    X = rng.normal(0, 1, (1000, n))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax = axes[0]; store = {}
    for sc, col, ls, name in [(0.3, BLUE, "--", "小さすぎる（標準偏差 $0.3/\\sqrt{n}$）"), (1.0, NAVY, "-", "LeCun の初期化（$1/\\sqrt{n}$）"), (4.0, RED, "-.", "大きすぎる（$4/\\sqrt{n}$）")]:
        A = X; sd = [A.std()]; sat = []
        for l in range(Lyr):
            W = rng.normal(0, sc / np.sqrt(n), (n, n)); A = np.tanh(A @ W.T); sd.append(A.std()); sat.append(np.mean(np.abs(A) > 0.97))
        store[sc] = A
        print(f"init scale {sc}: std by layer", np.round(sd, 4), "saturated last", sat[-1])
        ax.plot(range(Lyr + 1), sd, marker="o", color=col, ls=ls, lw=1.6, ms=4, label=name)
    ax.set_yscale("log"); ax.set_xlabel("層の番号（0 は入力）"); ax.set_ylabel("出力の標準偏差"); ax.set_title("層を通るごとの出力の広がり", fontsize=9.5); ax.legend(fontsize=7.6, loc="lower left")
    ax = axes[1]
    bins = np.linspace(-1, 1, 41)
    for sc, col, name in [(0.3, BLUE, "小さすぎる"), (1.0, NAVY, "LeCun"), (4.0, RED, "大きすぎる")]:
        ax.hist(store[sc].ravel(), bins=bins, histtype="step", color=col, lw=1.5, density=True, label=name)
    ax.set_yscale("log"); ax.set_xlabel("第10層の出力 $a$"); ax.set_ylabel("密度（対数目盛り）"); ax.set_title("第10層の出力の分布", fontsize=9.5); ax.legend(fontsize=7.6, loc="upper center")
    save(fig, "ch11_init")


def fig_nn_overfit():
    """Two-moons data: number of hidden units and weight decay."""
    X, y = _moons(40, 0.35, 5); y01 = (y > 0).astype(float)
    Xt, yt = _moons(1000, 0.35, 99); yt01 = (yt > 0).astype(float)
    cfgs = [(1, 0.0, "中間層 1 個"), (4, 0.0, "中間層 4 個"), (100, 0.0, "中間層 100 個"), (100, 3e-3, "中間層 100 個＋重み減衰")]
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.3), sharey=True)
    g1 = np.linspace(-1.9, 2.9, 200); g2 = np.linspace(-1.6, 2.1, 160); G1, G2 = np.meshgrid(g1, g2); Pg = np.c_[G1.ravel(), G2.ravel()]
    for ax, (H, wd, name) in zip(axes, cfgs):
        P, hist = _mlp_train(X, y01, [2, H, 1], act="tanh", lr=0.02, steps=5000 if H == 1 else 20000, seed=1, wd=wd, adam=True, scale=2.0)
        tr = np.mean((_mlp_logit(P, X, "tanh") > 0) == (y01 > 0.5)); te = np.mean((_mlp_logit(P, Xt, "tanh") > 0) == (yt01 > 0.5))
        print(f"overfit H={H} wd={wd}: loss {hist[-1]:.4f} train {tr:.3f} test {te:.3f}")
        F = _mlp_logit(P, Pg, "tanh").reshape(G1.shape)
        ax.contourf(G1, G2, F, levels=[-1e9, 0, 1e9], colors=[BLUE, RED], alpha=0.10)
        ax.contour(G1, G2, F, levels=[0], colors=NAVY, linewidths=1.7)
        _pts01(ax, X, y01, s=16, labels=False)
        ax.set_title(f"{name}\n訓練 {tr * 100:.0f}%、テスト {te * 100:.1f}%", fontsize=9)
        ax.set_xlim(-1.9, 2.9); ax.set_ylim(-1.6, 2.1); ax.set_aspect("equal"); ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    save(fig, "ch11_overfit")


def fig_nn_hidden():
    """The trained 2-2-1 network on XOR: what the two hidden units learned."""
    X, y = _XOR_X, _XOR_Y
    P, hist = _mlp_train(X, y, [2, 2, 1], act="tanh", lr=0.5, steps=3000, seed=2, scale=2.0)
    Z, A = _mlp_forward(P, X, "tanh")
    W1, b1 = P[0]; w2, b2 = P[1][0][0], P[1][1][0]
    print("hidden (trained xor): W1", np.round(W1, 2).tolist(), "b1", np.round(b1, 2), "w2", np.round(w2, 2), "b2", round(float(b2), 2), "\n  hidden", np.round(A[1], 2).tolist(), "loss", hist[-1])
    assert np.all((Z[-1][:, 0] > 0) == (y > 0.5))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    ax = axes[0]
    g = np.linspace(-0.6, 1.6, 300); G1, G2 = np.meshgrid(g, g)
    F = _mlp_logit(P, np.c_[G1.ravel(), G2.ravel()], "tanh").reshape(G1.shape)
    ax.contourf(G1, G2, F, levels=[0, 1e9], colors=[RED], alpha=0.10)
    ax.contour(G1, G2, F, levels=[0], colors=NAVY, linewidths=1.8)
    t = np.array([-0.6, 1.6])
    for j, (col, ls) in enumerate([(GREEN, "-"), (ORANGE, "--")]):
        ax.plot(t, -(b1[j] + W1[j, 0] * t) / W1[j, 1], color=col, lw=4.5, alpha=0.45, ls="-", label=f"ニューロン{j + 1}の $z^{{(1)}}_{j + 1} = 0$")
    ax.plot([], [], color=NAVY, lw=1.8, label="決定境界（出力 $0.5$）")
    _pts01(ax, X, y)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("入力の空間", fontsize=9.5); ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax = axes[1]
    Hd = A[1]
    t = np.array([-1.25, 1.25]); yy = -(b2 + w2[0] * t) / w2[1]
    ax.plot(t, yy, color=NAVY, lw=1.8, label="出力のニューロンの境界")
    side = 1.3 if w2[1] > 0 else -1.3
    ax.fill_between(t, yy, side, color=RED, alpha=0.10, lw=0)
    _pts01(ax, Hd, y, labels=False)
    ax.text(Hd[0, 0] + 0.1, Hd[0, 1] + 0.12, "$(0,0)$ と $(1,1)$\n（ほぼ重なる）", fontsize=8.5, ha="left")
    ax.text(Hd[2, 0] - 0.05, Hd[2, 1] + 0.12, "$(0,1)$", fontsize=8.5, ha="right"); ax.text(Hd[3, 0] + 0.1, Hd[3, 1] - 0.02, "$(1,0)$", fontsize=8.5, ha="left", va="top")
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.set_xlabel("ニューロン1の出力 $a^{(1)}_1$"); ax.set_ylabel("ニューロン2の出力 $a^{(1)}_2$")
    ax.set_title("中間層の出力の空間（学習された特徴）", fontsize=9.5); ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, "ch11_hidden")


if __name__ == "__main__":
    print("generating figures...")
    fig_fit(); fig_error_curve()
    fig_vec_ops(); fig_projection(); fig_cossim(); fig_attention(); fig_neuron()
    fig_neuron_diagram(); fig_layer_diagram(); fig_attention_flow(); fig_embedding()
    fig_span(); fig_independence(); fig_linearmap(); fig_matmul(); fig_colspace_sweep(); fig_colspace(); fig_flat_valley()
    fig_eigen(); fig_eigen_ml()
    fig_param_to_distance(); fig_ls_projection()
    fig_gradient_concept(); fig_definiteness(); fig_ls_gradient(); fig_pseudoinverse()
    fig_gd_1d(); fig_gd_path(); fig_gd_ls_update(); fig_scaling(); fig_correlation(); fig_eigen_recap(); fig_optimizers(); fig_minibatch(); fig_epoch(); fig_convex_set(); fig_convex()
    fig_poly_ridge(); fig_ridge_path(); fig_rent_ridge(); fig_shrink(); fig_validation(); fig_kfold(); fig_bias_variance(); fig_constraint()
    fig_events(); fig_addition(); fig_cond_prob(); fig_total_prob(); fig_test_tree(); fig_gaussian(); fig_expectation(); fig_lln(); fig_coin_likelihood(); fig_coin_update(); fig_coin_posterior()
    fig_gen_disc(); fig_likelihood(); fig_naive_graph(); fig_spam_weights(); fig_loglik(); fig_smoothing(); fig_mle_map_bayes(); fig_gauss_nb(); fig_sigmoid()
    fig_noise_model(); fig_prior_post_1d(); fig_map_contour(); fig_priors(); fig_logistic_map(); fig_bayes_linreg(); fig_freq_bayes()
    fig_svm_boundaries(); fig_svm_distance(); fig_svm_toy(); fig_svm_wb_plane(); fig_lagrange_ineq(); fig_soft_margin(); fig_svm_losses(); fig_svm_scale(); fig_svm_stages(); fig_hard_limits(); fig_soft_1d(); fig_alpha_types(); fig_subgrad()
    fig_dual_1d(); fig_dual_gap(); fig_dual_toy(); fig_feature_1d(); fig_feature_2d(); fig_xor(); fig_rbf_bumps(); fig_rbf_grid(); fig_cv_grid(); fig_krr()
    fig_nn_xor_step(); fig_nn_xor_net(); fig_nn_activations(); fig_nn_diagram(); fig_nn_relu_xor(); fig_nn_relu_pieces(); fig_nn_compgraph(); fig_nn_bp_steps(); fig_nn_backprop(); fig_nn_train_xor(); fig_nn_init(); fig_nn_overfit(); fig_nn_hidden()
