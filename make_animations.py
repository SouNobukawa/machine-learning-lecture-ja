"""Generate short silent animations of selected figures in text.tex.

The animations show how a figure is built up step by step. They are meant to be
embedded in the lecture slides (16:9, H.264, yuv420p plays in PowerPoint and Keynote).

Usage (from class_ML/):
    uv run --with matplotlib --with numpy --with scipy python make_animations.py [name ...]
Outputs: figures/anim/<name>.mp4 and figures/anim/<name>_poster.png (last frame, for the slide thumbnail)
Requires: ffmpeg on PATH.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import make_figures as mf
from make_figures import BLUE, GRAY, GREEN, NAVY, ORANGE, RED

OUT = Path(__file__).resolve().parent / "figures" / "anim"
OUT.mkdir(parents=True, exist_ok=True)

FPS = 30
RC = {"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 16, "legend.fontsize": 12.5,
      "xtick.labelsize": 12, "ytick.labelsize": 12, "figure.dpi": 160}


def _ease(u):
    """Smooth step from 0 to 1."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _scene(frames, seconds, make):
    """Append `seconds` of frames; make(u) returns the state at progress u in [0, 1]."""
    n = max(int(round(seconds * FPS)), 1)
    for i in range(n):
        frames.append(make(i / max(n - 1, 1)))


def _render(name, fig, frames, draw):
    """Render all frames to an mp4 and save the last frame as a poster image."""
    writer = FFMpegWriter(fps=FPS, codec="h264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with writer.saving(fig, str(OUT / f"{name}.mp4"), dpi=160):
        for st in frames:
            draw(st)
            writer.grab_frame()
    fig.savefig(OUT / f"{name}_poster.png", dpi=160)
    plt.close(fig)
    print(f"  figures/anim/{name}.mp4 ({len(frames) / FPS:.1f} s) + _poster.png")


def _caption(fig, text):
    fig.text(0.5, 0.045, text, ha="center", va="center", fontsize=19, color=NAVY)


# ---------------------------------------------------------------- chapter 11
def anim_relu_xor():
    """Two ReLU units are added up to make the tent-shaped output that solves XOR (figure ch11_relu_xor)."""
    X, y = mf._XOR_X, mf._XOR_Y
    s = np.linspace(-1, 3, 400)
    g = np.linspace(-0.6, 1.6, 220); G1, G2 = np.meshgrid(g, g); GS = G1 + G2
    relu = lambda v: np.maximum(v, 0)

    frames = []
    base = dict(line=None, p1=0.0, p2=0.0, w=0.0, thr=0.0, cap="")
    S = lambda **kw: {**base, **kw}
    c0 = "XOR のデータ：$s = x_1 + x_2$ で見ると、正解は $0 \\to 1 \\to 0$ と上がって下がる"
    c1 = "直線（1次式）では、上がって下がる形を作れない"
    c2 = "ニューロン1：$a_1 = \\max(0,\\ s)$　　$s = 0$ で折れる"
    c3 = "ニューロン2：$a_2 = \\max(0,\\ s - 1)$　　$s = 1$ で折れる"
    c4 = "$a_2$ に負の重み $w$ を掛けて足すと、$s = 1$ から先が下がりはじめる"
    c5 = "$w = -2$ で「山」になる。出力が $0.5$ を超える範囲が、$y = 1$ のデータだけを含む帯になる"
    _scene(frames, 2.5, lambda u: S(cap=c0))
    _scene(frames, 1.5, lambda u: S(line=1.0, cap=c1))
    _scene(frames, 2.5, lambda u: S(line=1.0 - _ease(u), cap=c1))
    _scene(frames, 1.0, lambda u: S(line=0.0, cap=c1))
    _scene(frames, 2.5, lambda u: S(p1=_ease(u), cap=c2))
    _scene(frames, 1.0, lambda u: S(p1=1.0, cap=c2))
    _scene(frames, 2.5, lambda u: S(p1=1.0, p2=_ease(u), cap=c3))
    _scene(frames, 1.0, lambda u: S(p1=1.0, p2=1.0, cap=c3))
    _scene(frames, 6.0, lambda u: S(p1=1.0, p2=1.0, w=-2.0 * _ease(u), wshow=True, cap=c4))
    _scene(frames, 1.0, lambda u: S(p1=1.0, p2=1.0, w=-2.0, wshow=True, thr=_ease(u), cap=c5))
    _scene(frames, 4.0, lambda u: S(p1=1.0, p2=1.0, w=-2.0, wshow=True, thr=1.0, cap=c5))

    with plt.rc_context(RC):
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 6.75))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.21, wspace=0.24)

        def draw(st):
            for t in list(fig.texts):
                t.remove()
            axL.cla(); axR.cla()
            # output as a function of s for the current state (None = nothing to show yet)
            if st["line"] is not None:
                f = lambda v: st["line"] * v
            elif st["p1"] > 0:
                f = lambda v: relu(v) + st["w"] * relu(v - 1)
            else:
                f = None
            # ---- left panel: values along s
            axL.axhline(0, color=GRAY, lw=0.8); axL.axvline(0, color=GRAY, lw=0.8)
            if st["line"] is not None:
                axL.plot(s, f(s), color=NAVY, lw=3, label=f"直線　出力 $= {st['line']:.2f}\\,s$")
            if st["p1"] > 0:
                m1 = s <= -1 + 4 * st["p1"]
                axL.plot(s[m1], relu(s[m1]), color=GREEN, lw=2.2, ls="--", label="$a_1 = \\max(0,\\ s)$")
            if st["p2"] > 0:
                m2 = s <= -1 + 4 * st["p2"]
                if st.get("wshow"):
                    axL.plot(s[m2], st["w"] * relu(s[m2] - 1), color=ORANGE, lw=2.2, ls="-.", label=f"$w\\,a_2$　（$w = {st['w']:.2f}$）")
                else:
                    axL.plot(s[m2], relu(s[m2] - 1), color=ORANGE, lw=2.2, ls="-.", label="$a_2 = \\max(0,\\ s - 1)$")
            if st["p1"] >= 1 and st["p2"] >= 1 and st.get("wshow"):
                axL.plot(s, f(s), color=NAVY, lw=3.2, label="出力 $= a_1 + w\\,a_2$")
            if st["thr"] > 0:
                axL.axhline(0.5, color=RED, lw=1.6, ls=":", alpha=st["thr"])
                axL.text(2.95, 0.58, "$0.5$", color=RED, ha="right", va="bottom", fontsize=13, alpha=st["thr"])
            axL.scatter([0, 2], [0, 0], s=170, color=BLUE, edgecolor=NAVY, zorder=5, label="$y = 0$ のデータ")
            axL.scatter([1], [1], s=170, color=RED, marker="s", edgecolor="#7B241C", zorder=5, label="$y = 1$ のデータ")
            axL.set_xlim(-1, 3); axL.set_ylim(-2.3, 3.1); axL.set_xlabel("$s = x_1 + x_2$"); axL.set_ylabel("値")
            axL.set_title("$s$ の関数として見た出力"); axL.legend(loc="upper left", framealpha=0.95)
            # ---- right panel: input space
            if f is not None:
                F = f(GS)
                axR.contourf(G1, G2, F, levels=[0.5, 1e9], colors=[RED], alpha=0.16)
                axR.contour(G1, G2, F, levels=[0.5], colors=[NAVY], linewidths=2.6)
            axR.scatter(X[y == 0, 0], X[y == 0, 1], s=170, color=BLUE, edgecolor=NAVY, zorder=5)
            axR.scatter(X[y == 1, 0], X[y == 1, 1], s=170, color=RED, marker="s", edgecolor="#7B241C", zorder=5)
            for p in X:
                axR.annotate(f"({p[0]:g}, {p[1]:g})", p, xytext=(9, 9), textcoords="offset points", fontsize=13)
            axR.set_xlim(-0.6, 1.6); axR.set_ylim(-0.6, 1.6); axR.set_aspect("equal")
            axR.set_xlabel("$x_1$"); axR.set_ylabel("$x_2$")
            axR.set_title("入力の空間（赤い範囲：出力 $> 0.5$）")
            _caption(fig, st["cap"])

        _render("ch11_relu_xor", fig, frames, draw)


def _relu_fit(x, target, H):
    """Least-squares fit by H ReLU units with equally spaced kinks (same as in fig_nn_relu_pieces)."""
    kn = np.arange(H) / H
    Phi = np.c_[np.ones_like(x), np.maximum(x[:, None] - kn[None, :], 0)]
    c = np.linalg.lstsq(Phi, target, rcond=None)[0]
    fit = Phi @ c
    kv = np.c_[np.ones_like(kn), np.maximum(kn[:, None] - kn[None, :], 0)] @ c
    return fit, kn, kv, float(np.max(np.abs(fit - target)))


def anim_relu_pieces():
    """Each ReLU unit adds one kink; more units approximate a smooth curve better (figure ch11_relu_pieces)."""
    x = np.linspace(0, 1, 500)
    units = [(1.5, 0.0, GREEN, "--"), (-3.0, 0.3, ORANGE, "-."), (3.5, 0.7, BLUE, ":")]
    target = np.sin(2 * np.pi * x)
    Hs = [1, 2, 3, 4, 6, 8, 12, 16, 32]
    fits = {H: _relu_fit(x, target, H) for H in Hs}

    frames = []
    base = dict(c=[0.0, 0.0, 0.0], n=0, H=None, Hprev=None, mix=1.0, cap="")
    S = lambda **kw: {**base, **kw}
    caps = ["ニューロン1個：$x = 0$ で折れる折れ線",
            "2個目を足す：$x = 0.3$ に折れ目が増える",
            "3個目を足す：$x = 0.7$ に折れ目が増える",
            "中間層のニューロン1個につき、折れ目を1つ作れる"]
    full = [u[0] for u in units]
    for k in range(3):
        def mk(u, k=k):
            c = [full[j] if j < k else 0.0 for j in range(3)]; c[k] = full[k] * _ease(u)
            return S(c=c, n=k + 1, cap=caps[k])
        _scene(frames, 2.5, mk)
        _scene(frames, 1.0, lambda u, k=k: S(c=[full[j] if j <= k else 0.0 for j in range(3)], n=k + 1, cap=caps[k]))
    _scene(frames, 2.0, lambda u: S(c=full, n=3, cap=caps[3]))
    cap_fit = "折れ目を増やすと、折れ線は滑らかな曲線 $\\sin(2\\pi x)$ に近づく"
    prev = None
    for H in Hs:
        if prev is not None:
            _scene(frames, 0.7, lambda u, H=H, prev=prev: S(c=full, n=3, H=H, Hprev=prev, mix=_ease(u), cap=cap_fit))
        _scene(frames, 1.3, lambda u, H=H: S(c=full, n=3, H=H, cap=cap_fit))
        prev = H
    _scene(frames, 2.5, lambda u: S(c=full, n=3, H=Hs[-1], cap=cap_fit))

    with plt.rc_context(RC):
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 6.75))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.21, wspace=0.22)

        def draw(st):
            for t in list(fig.texts):
                t.remove()
            axL.cla(); axR.cla()
            # ---- left panel: a sum of three ReLU units
            tot = np.zeros_like(x)
            for j, (cf, k, col, ls) in enumerate(units):
                if j >= st["n"]:
                    continue
                u = st["c"][j] * np.maximum(x - k, 0); tot += u
                axL.plot(x, u, color=col, lw=2.0, ls=ls, label=f"${st['c'][j]:.1f}\\,\\max(0,\\ x - {k:g})$")
                axL.axvline(k, color=col, lw=1.0, ls=":")
            axL.plot(x, tot, color=NAVY, lw=3.2, label="和（ネットワークの出力）")
            axL.set_xlim(0, 1); axL.set_ylim(-2.3, 1.7); axL.set_xlabel("入力 $x$"); axL.set_ylabel("値")
            axL.set_title("ReLU の和は折れ線になる"); axL.legend(loc="lower left", framealpha=0.95)
            # ---- right panel: approximation of sin(2 pi x)
            axR.plot(x, target, color=GRAY, lw=2.0, ls="--", label="目標 $\\sin(2\\pi x)$")
            if st["H"] is not None:
                fit, kn, kv, err = fits[st["H"]]
                if st["Hprev"] is not None and st["mix"] < 1:
                    fit = (1 - st["mix"]) * fits[st["Hprev"]][0] + st["mix"] * fit
                    err = float(np.max(np.abs(fit - target)))
                    axR.plot(x, fit, color=RED, lw=2.8)
                else:
                    axR.plot(x, fit, color=RED, lw=2.8, label="ネットワークの出力")
                    axR.scatter(kn, kv, s=42, color="white", edgecolor=RED, linewidth=1.6, zorder=5, label="折れ目")
                axR.text(0.97, 0.95, f"中間層 {st['H']} 個\n最大誤差 {err:.2f}", transform=axR.transAxes, ha="right", va="top",
                         fontsize=17, color=RED, bbox=dict(fc="white", ec=RED, lw=1.0, pad=6))
            axR.set_xlim(0, 1); axR.set_ylim(-1.45, 1.75); axR.set_xlabel("入力 $x$"); axR.set_ylabel("値")
            axR.set_title("ニューロンを増やすと近似がよくなる"); axR.legend(loc="lower left", framealpha=0.95)
            _caption(fig, st["cap"])

        _render("ch11_relu_pieces", fig, frames, draw)


def anim_train_xor():
    """Training the 2-2-1 network on XOR: one run that succeeds and one that stalls (figure ch11_train_xor)."""
    X, y = mf._XOR_X, mf._XOR_Y
    steps = 3000
    sig = lambda v: 1 / (1 + np.exp(-v))
    runs = {}
    for seed in range(20):
        P, hist, snaps = mf._mlp_train(X, y, [2, 2, 1], act="tanh", lr=0.5, steps=steps, seed=seed, scale=2.0, record=1)
        snaps.append(P); hist = np.append(hist, mf._mlp_grad(P, X, y, "tanh")[0])  # state after the last update
        good = bool(np.all((mf._mlp_logit(P, X, "tanh") > 0) == (y > 0.5)))
        runs[seed] = (hist, snaps, good)
    ok = next(s for s in runs if runs[s][2]); ng = next(s for s in runs if not runs[s][2])  # same examples as the figure
    nok = sum(r[2] for r in runs.values())
    print(f"  train xor: success seed {ok}, failure seed {ng}, {nok}/20 succeed")
    g = np.linspace(-0.6, 1.6, 140); G1, G2 = np.meshgrid(g, g); Pg = np.c_[G1.ravel(), G2.ravel()]
    kk = np.arange(1, steps + 1)

    frames = []
    c0 = "同じネットワーク、同じデータ、同じ学習率。違うのは初期値の乱数だけ"
    c1 = "誤差逆伝播法で勾配を求め、勾配降下法で重みを更新する（横軸は対数目盛り）"
    c2 = f"損失は凸でない：初期値によって結果が変わる（20回のうち成功は {nok} 回）"
    _scene(frames, 3.0, lambda u: dict(k=0, cap=c0))
    _scene(frames, 15.0, lambda u: dict(k=int(round(10 ** (u * np.log10(steps)))), cap=c1))
    _scene(frames, 5.0, lambda u: dict(k=steps, cap=c2, final=True))

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(12, 6.75), gridspec_kw={"width_ratios": [1.15, 1, 1]})
        fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.24, wspace=0.27)

        def draw(st):
            k = st["k"]
            for t in list(fig.texts):
                t.remove()
            for ax in axes:
                ax.cla()
            # ---- left panel: loss curves up to the current update
            ax = axes[0]
            if st.get("final"):
                for s_, (h, _, good) in runs.items():
                    if s_ not in (ok, ng):
                        ax.plot(kk, h[1:], color=NAVY if good else RED, lw=0.9, alpha=0.30)
            for s_, col, name in [(ok, NAVY, "成功した例"), (ng, RED, "失敗した例")]:
                h = runs[s_][0]
                if k >= 1:
                    ax.plot(kk[:k], h[1:k + 1], color=col, lw=2.8)
                ax.scatter([max(k, 1)], [h[k]], s=110, color=col, edgecolor="white", zorder=5, label=f"{name}（損失 {h[k]:.3f}）")
            ax.set_xscale("log"); ax.set_xlim(1, steps * 1.15); ax.set_ylim(-0.03, 1.3)
            ax.set_xlabel("更新の回数"); ax.set_ylabel("損失（交差エントロピーの平均）")
            ax.set_title("損失の変化"); ax.legend(loc="upper right", framealpha=0.95)
            # ---- centre and right panels: output of the two networks over the input space
            for ax, s_, col, name in [(axes[1], ok, NAVY, "成功した例"), (axes[2], ng, RED, "失敗した例")]:
                P = runs[s_][1][k]
                F = sig(mf._mlp_logit(P, Pg, "tanh")).reshape(G1.shape)
                ax.contourf(G1, G2, F, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.55)
                if F.min() < 0.5 < F.max():
                    ax.contour(G1, G2, F, levels=[0.5], colors=[NAVY], linewidths=2.6)
                ax.scatter(X[y == 0, 0], X[y == 0, 1], s=150, color=BLUE, edgecolor=NAVY, zorder=5)
                ax.scatter(X[y == 1, 0], X[y == 1, 1], s=150, color=RED, marker="s", edgecolor="#7B241C", zorder=5)
                for p, q in zip(X, sig(mf._mlp_logit(P, X, "tanh"))):
                    ax.text(p[0] + 0.09, p[1] + 0.10, f"{q:.2f}", fontsize=14, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
                ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
                ax.set_title(name, color=col)
            fig.text(0.5, 0.945, f"更新 {k} 回", ha="center", va="center", fontsize=20, color=NAVY)
            fig.text(0.69, 0.125, "色：出力（赤いほど $1$、青いほど $0$）　太線：決定境界　数字：各データに対する出力",
                     ha="center", va="center", fontsize=11.5, color=GRAY)
            _caption(fig, st["cap"])

        _render("ch11_train_xor", fig, frames, draw)


def anim_init():
    """Distribution of the outputs layer by layer for three scales of the initial weights (figure ch11_init)."""
    rng = np.random.default_rng(0)
    n, Lyr = 200, 10
    X = rng.normal(0, 1, (1000, n))
    cfgs = [(0.3, BLUE, "小さすぎる：標準偏差 $0.3/\\sqrt{n}$"), (1.0, NAVY, "LeCun の初期化：$1/\\sqrt{n}$"), (4.0, RED, "大きすぎる：$4/\\sqrt{n}$")]
    edges = np.linspace(-1, 1, 42); cen = (edges[:-1] + edges[1:]) / 2
    hist = {}; sd = {}; sat = {}
    for sc, _, _ in cfgs:  # same random numbers as fig_nn_init
        A = X; hist[sc] = [None]; sd[sc] = [A.std()]; sat[sc] = [0.0]
        for l in range(Lyr):
            W = rng.normal(0, sc / np.sqrt(n), (n, n)); A = np.tanh(A @ W.T)
            hist[sc].append(np.histogram(A.ravel(), bins=edges)[0] / A.size); sd[sc].append(A.std()); sat[sc].append(np.mean(np.abs(A) > 0.97))
        print(f"  init scale {sc}: std", np.round(sd[sc], 4), "saturated", round(sat[sc][-1], 3))

    frames = []
    c0 = "各層200個、10層、$\\tanh$。重みの初期値の大きさだけを変えて順伝播させる"
    c1 = "層を1つ通るたびに、出力の分布がどう変わるか"
    c2 = "小さすぎると信号が消え、大きすぎると $\\pm 1$ に張りつく（飽和）。$1/\\sqrt{n}$ なら広がりが保たれる"
    _scene(frames, 3.5, lambda u: dict(l=1, lp=1, mix=1.0, cap=c0))
    for l in range(2, Lyr + 1):
        _scene(frames, 0.8, lambda u, l=l: dict(l=l, lp=l - 1, mix=_ease(u), cap=c1))
        _scene(frames, 1.0, lambda u, l=l: dict(l=l, lp=l, mix=1.0, cap=c1))
    _scene(frames, 5.0, lambda u: dict(l=Lyr, lp=Lyr, mix=1.0, cap=c2))

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(12, 6.75))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], left=0.075, right=0.98, top=0.865, bottom=0.215, hspace=0.62, wspace=0.2)
        axH = [fig.add_subplot(gs[0, j]) for j in range(3)]; axS = fig.add_subplot(gs[1, :])
        yt = [0, 0.01, 0.05, 0.2, 0.5, 1.0]

        def draw(st):
            l, lp, mix = st["l"], st["lp"], st["mix"]
            for t in list(fig.texts):
                t.remove()
            for ax in axH + [axS]:
                ax.cla()
            for ax, (sc, col, name) in zip(axH, cfgs):
                h = (1 - mix) * hist[sc][lp] + mix * hist[sc][l]
                ax.bar(cen, h, width=edges[1] - edges[0], color=col, alpha=0.75, edgecolor="white", linewidth=0.4)
                # square-root vertical scale so that both flat and sharply peaked distributions are visible
                ax.set_yscale("function", functions=(np.sqrt, np.square)); ax.set_ylim(0, 1.05); ax.set_yticks(yt)
                ax.set_yticklabels([f"{v:g}" for v in yt]); ax.set_xlim(-1.08, 1.08); ax.set_xlabel("出力 $a$")
                ax.set_title(name, color=col, fontsize=14.5)
                e = int(np.floor(np.log10(sd[sc][l])))
                lab = f"標準偏差 ${sd[sc][l] / 10.0 ** e:.0f} \\times 10^{{{e}}}$" if sd[sc][l] < 0.01 else f"標準偏差 {sd[sc][l]:.2f}"
                if sc == 4.0:
                    lab += f"\n$|a| > 0.97$：{sat[sc][l] * 100:.0f}%"
                if mix >= 1:
                    ax.text(0.5, 0.93, lab, transform=ax.transAxes, ha="center", va="top", fontsize=13.5, color=col, bbox=dict(fc="white", ec=col, lw=0.8, pad=4))
            axH[0].set_ylabel("割合（平方根目盛り）")
            for sc, col, name in cfgs:
                axS.plot(range(0, l + 1) if mix >= 1 else range(0, lp + 1), sd[sc][:(l if mix >= 1 else lp) + 1], marker="o", color=col, lw=2.2, ms=7)
            axS.axvline(l if mix >= 1 else lp + mix, color=GRAY, lw=1.2, ls=":")
            axS.set_yscale("log"); axS.set_xlim(-0.3, Lyr + 0.3); axS.set_ylim(1e-6, 4); axS.set_xticks(range(Lyr + 1))
            axS.set_xlabel("層の番号（0 は入力）"); axS.set_ylabel("出力の標準偏差")
            fig.text(0.5, 0.945, f"第 {l if mix >= 0.5 else lp} 層の出力の分布", ha="center", va="center", fontsize=20, color=NAVY)
            _caption(fig, st["cap"])

        _render("ch11_init", fig, frames, draw)


ANIMATIONS = {"ch11_relu_xor": anim_relu_xor, "ch11_relu_pieces": anim_relu_pieces, "ch11_train_xor": anim_train_xor, "ch11_init": anim_init}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(ANIMATIONS)):
        ANIMATIONS[name]()
