"""阶段4 评估图：并排对比、径向剖面、流场、热点轨迹（合成 + 真实 M87*）。

天文惯例：inferno 色图、对数拉伸、μas 坐标、North up / East left（本图未做坐标翻转，
仅作数值展示；正式论文图需 N 上 E 左，可加 origin='lower' + 翻转）。

产出（outputs/stage4/）：
  fig1_synthetic_compare.png   合成：真值/A/B/B2/C 并排（4 帧）
  fig2_real_compare.png        真实 M87*：A/B/B2/C 并排（2 帧）
  fig3_radial_profile.png      径向剖面（合成重建 vs 真值；真实 vs 官方 42μas 环）
  fig4_flow_field.png          流场（真值/C/B2），合成
  fig5_trajectory.png          热点轨迹（旋转角 vs 帧）

用法（WSL，eht 环境）：
    python experiments/make_figures.py
"""
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CMAP = "inferno"


def _load_arr(p):
    if p.endswith(".npy"):
        return np.load(p)
    from astropy.io import fits
    with fits.open(p) as h:
        # ehtim 存 FITS 时垂直翻转了 imvec；flipud 还原（保证 N 上 E 左正确朝向）
        return np.flipud(np.asarray(h[0].data, dtype=float))


def _norm(a):
    a = np.asarray(a, dtype=float)
    a = np.maximum(a, 0.0)
    s = a.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return a / s


def _imshow(ax, arr, fov_uas, title=None):
    """对数拉伸显示，μas 坐标。arr:(H,W)。"""
    arr = np.maximum(np.asarray(arr, dtype=float), 0)
    vmax = arr.max()
    vmin = max(arr[arr > 0].min() if (arr > 0).any() else 0, vmax * 1e-4)
    ax.imshow(arr, cmap=CMAP, origin="lower",
              norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax),
              extent=[-fov_uas / 2, fov_uas / 2, -fov_uas / 2, fov_uas / 2])
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def _fmt_fov(fov_uas):
    return np.linspace(-fov_uas / 2, fov_uas / 2, 5)


def fig1_synthetic(truth, recon_a, recon_b, recon_b2, recon_c, outdir, fov=160.0):
    """合成并排：真值 + A/B/B2/C，取 4 帧。"""
    frames = [0, 2, 4, 6]
    methods = [("Truth", truth, None),
               ("A static", recon_a, None),
               ("B R_dt", recon_b, None),
               ("B2 R_flow", recon_b2, None),
               ("C Flow-Warp", recon_c, None)]
    fig, axes = plt.subplots(len(methods), len(frames),
                             figsize=(len(frames) * 2.2, len(methods) * 2.2))
    for i, (name, arr, _) in enumerate(methods):
        arr = _norm(arr) if name != "Truth" else _norm(arr)
        for j, t in enumerate(frames):
            _imshow(axes[i, j], arr[t], fov)
            if i == 0:
                axes[i, j].set_title("t=%d" % t, fontsize=9)
            if j == 0:
                axes[i, j].set_ylabel(name, fontsize=9)
    fig.suptitle("Synthetic rotating crescent (64^2 / 160 uas)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(outdir, "fig1_synthetic_compare.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def fig2_real(recon_a, b_frames, b2_frames, c_frames, outdir, fov=128.0):
    """真实 M87* 并排：A/B/B2/C，取 2 帧。"""
    frames = [0, 3]
    methods = [("A static", recon_a, None),
               ("B R_dt", b_frames, None),
               ("B2 R_flow", b2_frames, None),
               ("C Flow-Warp", c_frames, None)]
    fig, axes = plt.subplots(len(methods), len(frames),
                             figsize=(len(frames) * 2.4, len(methods) * 2.4))
    for i, (name, arr, _) in enumerate(methods):
        for j, t in enumerate(frames):
            _imshow(axes[i, j], arr[t], fov)
            if i == 0:
                axes[i, j].set_title("frame %d" % t, fontsize=9)
            if j == 0:
                axes[i, j].set_ylabel(name, fontsize=9)
    fig.suptitle("Real M87* (64^2 / 128 uas, 6 snapshots over 2h)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(outdir, "fig2_real_compare.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def fig3_radial(truth, recon_c, static_selfcal, c_real, outdir,
                syn_fov=160.0, real_fov=128.0):
    """径向 + 方位向剖面：合成径向（真值 vs C）、真实径向（vs 官方环）、
    真实方位向（南新月方向稳定性诊断）。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # 合成：真值 vs C（取 t=6）
    def radial(img, fov):
        img = np.asarray(img, dtype=float)
        n = img.shape[0]
        cc = (n - 1) / 2.0
        y, x = np.mgrid[0:n, 0:n]
        r = np.sqrt((x - cc) ** 2 + (y - cc) ** 2) * fov / n
        rmax = fov / 2
        bins = np.linspace(0, rmax, 40)
        prof, _ = np.histogram(r, bins=bins, weights=img)
        cnt, _ = np.histogram(r, bins=bins)
        return 0.5 * (bins[:-1] + bins[1:]), prof / np.maximum(cnt, 1)

    def azimuthal(img, fov, rin=10.0, rout=32.0, nbins=36):
        """环带内的方位向强度剖面。PA 按天文惯例：0=N, 90=E(左), 180=S, 270=W，
        自北向东逆时针。ehtim imarr 约定：行0=北(顶)、列0=东(左)，故
        North=+(cc-j)、East=+(cc-i)。"""
        img = np.asarray(img, dtype=float)
        n = img.shape[0]
        cc = (n - 1) / 2.0
        j, i = np.mgrid[0:n, 0:n]
        r = np.sqrt((i - cc) ** 2 + (j - cc) ** 2) * fov / n
        north = cc - j
        east = cc - i
        pa = np.degrees(np.arctan2(east, north)) % 360.0
        m = (r >= rin) & (r < rout)
        bins = np.linspace(0, 360, nbins + 1)
        w, _ = np.histogram(pa[m], bins=bins, weights=img[m])
        cnt, _ = np.histogram(pa[m], bins=bins)
        prof = w / np.maximum(cnt, 1)
        return 0.5 * (bins[:-1] + bins[1:]), prof

    ax = axes[0]
    r_t, p_t = radial(truth[6], syn_fov)
    r_c, p_c = radial(recon_c[6], syn_fov)
    ax.plot(r_t, p_t / p_t.max(), label="truth", lw=2)
    ax.plot(r_c, p_c / p_c.max(), label="C Flow-Warp", lw=2, ls="--")
    ax.axvline(21, color="gray", ls=":", lw=1)
    ax.text(21, 1.02, "ring r0=21", fontsize=8, color="gray")
    ax.set_xlabel("radius (uas)")
    ax.set_ylabel("norm. radial intensity")
    ax.set_title("Synthetic (t=6)")
    ax.legend(fontsize=8)

    # 真实：自校静态图 vs 官方环
    ax = axes[1]
    r_s, p_s = radial(static_selfcal, real_fov)
    ax.plot(r_s, p_s / p_s.max(), label="static self-cal", lw=2)
    ax.axvspan(21 - 1.5, 21 + 1.5, color="gold", alpha=0.25)
    ax.axvline(21, color="gold", lw=2)
    ax.text(21, 0.9, "official ring 42+-3 uas (r=21)", fontsize=8, color="darkgoldenrod")
    ax.set_xlabel("radius (uas)")
    ax.set_ylabel("norm. radial intensity")
    ax.set_title("Real M87* (self-cal)")
    ax.legend(fontsize=8)

    # 真实：方位向剖面（南新月方向稳定性诊断，据实）
    ax = axes[2]
    pa_s, a_s = azimuthal(static_selfcal, real_fov)
    pa_c, a_c = azimuthal(c_real, real_fov)
    # 归一化到各自峰值（展示形状，隐藏不同像素分辨率下的绝对强度差异）
    ax.plot(pa_s, a_s / np.max(a_s), label="static 128px", lw=2)
    ax.plot(pa_c, a_c / np.max(a_c), label="C Flow-Warp 64px", lw=2, ls="--")
    pk_s = pa_s[np.argmax(a_s)]
    pk_c = pa_c[np.argmax(a_c)]
    ax.axvline(180, color="darkgoldenrod", lw=2, ls="-")
    ax.text(180, 1.02, "official\nsouth PA=180", fontsize=8,
            color="darkgoldenrod", ha="center", va="bottom")
    ax.set_xlabel("position angle PA (deg, N=0 E=90)")
    ax.set_ylabel("norm. azimuthal intensity (ring 10-32 uas)")
    ax.set_title("Azimuthal (south crescent)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1.35)
    ax.grid(alpha=0.25)
    ax.text(0.02, 0.06,
            "peak PA: static=%.0f, C=%.0f (unstable)" % (pk_s, pk_c),
            transform=ax.transAxes, fontsize=8, color="dimgray")

    fig.suptitle("Radial & azimuthal profiles", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(outdir, "fig3_radial_profile.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def fig4_flow(flow_true, flow_c, flow_b2, truth, outdir, fov=160.0):
    """流场可视化：真值 / C / B2（合成，帧 2，箭头）。

    注意 B2(R_flow) 返回单个稳态流场 (H,W,2)，真值/C 为逐帧 (T-1,H,W,2)。
    """
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    t = 2
    for ax, flow, name in [(axes[0], flow_true, "truth"),
                           (axes[1], flow_c, "C Flow-Warp (joint)"),
                           (axes[2], flow_b2, "B2 R_flow")]:
        u = flow[t] if flow.ndim == 4 else flow  # (H,W,2)
        vmag = np.sqrt(u[..., 0] ** 2 + u[..., 1] ** 2)
        ax.imshow(np.asarray(truth[t], dtype=float), cmap="gray_r", origin="lower",
                  extent=[-fov / 2, fov / 2, -fov / 2, fov / 2], alpha=0.5)
        H, W = u.shape[:2]
        step = 4
        y, x = np.mgrid[0:H:step, 0:W:step]
        # 像素 -> μas 坐标
        xs = (x - (W - 1) / 2) * fov / W
        ys = (y - (H - 1) / 2) * fov / H
        ux = u[::step, ::step, 0]
        uy = u[::step, ::step, 1]
        ax.quiver(xs, ys, ux, uy, angles="xy", scale_units="xy",
                  scale=1.0, color="red", width=0.004)
        ax.set_title("%s (|u| mean=%.2f px)" % (name, vmag.mean()), fontsize=9)
        ax.set_xlim(-fov / 2, fov / 2)
        ax.set_ylim(-fov / 2, fov / 2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Flow field (synthetic, frame 2; red arrows = warp displacement)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(outdir, "fig4_flow_field.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def fig5_trajectory(outdir):
    """热点轨迹：旋转角 vs 帧。真值 30°/帧 线性；C(干净帧) 18.1°/帧；C(联合) ~0.2°/帧。"""
    import json
    import os as _os
    rec = {}
    rj = _os.path.join("outputs/stage2", "flow_recovery_test.json")
    if _os.path.exists(rj):
        with open(rj) as f:
            rec = json.load(f)
    rot_true = rec.get("rotation_true_deg", 30.0)
    rot_clean = rec.get("rotation_C_deg", 18.1)
    rot_joint = 0.2  # 据 RESULTS.md：全联合流场恢复 ~0.2°（稀疏重建伪影限制）

    fig, ax = plt.subplots(figsize=(5.5, 4))
    t = np.arange(7)
    ax.plot(t, rot_true * t, "k-", lw=2, label="truth (%.1f deg/frame)" % rot_true)
    ax.plot(t, rot_clean * t, "C0--", lw=2,
            label="C on clean frames (%.1f deg/frame)" % rot_clean)
    ax.plot(t, rot_joint * t, "C1:", lw=2,
            label="C joint (%.1f deg/frame)" % rot_joint)
    ax.set_xlabel("frame index")
    ax.set_ylabel("cumulative rotation angle (deg)")
    ax.set_title("Hotspot trajectory (rotation recovery)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = _os.path.join(outdir, "fig5_trajectory.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def main():
    outdir = "outputs/stage4"
    os.makedirs(outdir, exist_ok=True)

    # 合成
    truth = np.load("data/synthetic/truth.npz")["truth"]
    flow_true = np.load("data/synthetic/truth.npz")["flow_true"]
    s2 = "outputs/stage2"
    recon_a = _norm(np.load(os.path.join(s2, "recon_A.npy")))
    recon_b = _norm(np.load(os.path.join(s2, "recon_B.npy")))
    recon_b2 = _norm(np.load(os.path.join(s2, "recon_B2.npy")))
    recon_c = _norm(np.load(os.path.join(s2, "recon_C_joint.npy")))
    flow_c = np.load(os.path.join(s2, "flow_C_joint.npy"))
    flow_b2 = np.load(os.path.join(s2, "flow_B2.npy"))

    fig1_synthetic(truth, recon_a, recon_b, recon_b2, recon_c, outdir)
    fig4_flow(flow_true, flow_c, flow_b2, truth, outdir)

    # 真实（环形先验 r0=21μas/σ=10μas + 自校数据）
    init = np.load("outputs/stage3/init_static_C_real_ring_r21.0_s10.0.npy")  # (6,64,64) = A 静态逐帧
    b_frames = np.stack([_load_arr("outputs/stage3/movie_dt_ring/dt_ring_frame%02d.fits" % i)
                         for i in range(6)])
    b2_frames = np.stack([_load_arr("outputs/stage3/movie_flow_ring/flow_ring_frame%02d.fits" % i)
                          for i in range(6)])
    c_frames = np.stack([_load_arr("outputs/stage3/C_real_ring_frame%02d.fits" % i)
                         for i in range(6)])

    fig2_real(init, b_frames, b2_frames, c_frames, outdir)

    static_selfcal = _load_arr("outputs/stage3/static_selfcal_ring.fits")
    fig3_radial(truth, recon_c, static_selfcal, c_frames[0], outdir)
    fig5_trajectory(outdir)

    print("\nall figures ->", outdir)


if __name__ == "__main__":
    main()
