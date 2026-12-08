"""补充论文图：先验结构演进 + 流场寻优演变。

回应两点：
1. 未加约束（结构化先验）前反演对比 —— 真值 → 平先验(无结构,弥漫晕) → 高斯先验40μas
   → 环形先验(紧致环)。展示论文核心结论 #1「先验结构主导图像质量」。
   据实：平先验面板直接复用项目旧缓存 outputs/stage2/init_static_flux.npy（该缓存由旧代码
   add_gauss(FWHM=40, 无 RADPERUAS 换算) 产生，实际是 ~平先验而非 40μas 高斯——已在下游论文
   文本据实更正；本图用正确的 40μas 高斯重算，展示平→高斯→环的连续演进）。
2. flow 寻优过程中演变 —— 解析刚性旋转 Ω 随 Adam 迭代收敛（0°→30°，标注 coarse-to-fine
   层级）。据实：此收敛只在**干净真值帧**上成立（隔离流场估计算法）；全联合优化流场塌缩~0
   已在论文如实交代，本图不与其混淆。

据实原则：所有数据来自项目实际产出（合成旋转新月环，64²/160μas，snap_007 模板）。

产出（outputs/stage4/）：
  fig2_prior_progression.png   真值/平先验/高斯先验/环形先验 并排（frame 0）
  fig5_flow_evolution.png      解析 Ω 收敛曲线（干净真值帧）

用法（WSL eht 环境；先有 data/synthetic/truth.npz + manifest）：
    python experiments/make_extra_figures.py
"""
import argparse
import json
import os
import sys as _sys

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh  # noqa: E402  必须先于 torch

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)
import patch_ehtim  # noqa: F401,E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.flow.joint_opt import _warp_grid  # noqa: E402  复用精确 grid_sample warp 实现
from src.metrics.metrics import ssim  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CMAP = "inferno"


def load_obs(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    for attr, val in [("ra", eh.imaging.RA_M87), ("dec", eh.imaging.DEC_M87),
                      ("rf", eh.imaging.RF_DEFAULT), ("source", "M87")]:
        if getattr(obs, attr, None) is None:
            setattr(obs, attr, val)
    return obs


def flux_est(obs):
    uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
    return float(np.nanmedian(np.abs(obs.data["vis"][uvd < 0.5e9])))


def norm_unit_flux(arr):
    arr = np.maximum(np.asarray(arr, dtype=float), 0.0)
    s = arr.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return arr / s


def static_rml_gauss_or_ring(obs, npix, fov_uas, flux0, prior_type,
                             prior_r0=21.0, prior_sigma=5.0, prior_fwhm=40.0,
                             simple_w=100.0, tv2_w=1.0, maxit=200):
    """单帧静态 RML（vis+amp，合成干净数据）。prior_type='gauss'（FWHM=prior_fwhm μas，正确
    乘 RADPERUAS）或 'ring'（r0=prior_r0 μas）。"""
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    if prior_type == "gauss":
        prior = prior.add_gauss(flux0, (prior_fwhm * eh.RADPERUAS,
                                        prior_fwhm * eh.RADPERUAS, 0.0))
    else:  # ring
        prior = prior.add_ring_m1(flux0, 0.0, prior_r0 * eh.RADPERUAS, 0.0,
                                  prior_sigma * eh.RADPERUAS)
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux0,
        data_term={"vis": 1.0, "amp": 1.0},
        reg_term={"tv2": tv2_w, "simple": simple_w}, maxit=maxit, stop=1e-8)
    return np.asarray(imager.make_image_I(niter=1).imarr(), dtype=float)


def _imshow(ax, arr, fov_uas, title=None, annot=None):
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
    if annot:
        ax.text(0.02, 0.04, annot, transform=ax.transAxes, fontsize=8,
                color="white", bbox=dict(facecolor="black", alpha=0.4))


def fig_prior_progression(truth0, flat, gauss, ring, outdir, fov=160.0,
                          s_flat=None, s_gauss=None, s_ring=None):
    """真值 / 平先验(无结构) / 高斯先验40μas / 环形先验 并排。"""
    panels = [("Truth", truth0, None),
              ("Flat prior", flat,
               ("SSIM=%.2f" % s_flat) if s_flat is not None else None),
              ("Gaussian prior (40 uas)", gauss,
               ("SSIM=%.2f" % s_gauss) if s_gauss is not None else None),
              ("Ring prior (r0=21 uas)", ring,
               ("SSIM=%.2f" % s_ring) if s_ring is not None else None)]
    fig, axes = plt.subplots(1, len(panels), figsize=(len(panels) * 2.4, 2.6))
    for ax, (name, arr, annot) in zip(axes, panels):
        _imshow(ax, norm_unit_flux(arr), fov, title=name, annot=annot)
    fig.suptitle("Prior structure dominates image quality (synthetic, frame 0)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(outdir, "fig2_prior_progression.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def analytic_rotation_history(I_np, n_levels=3, n_iter=900, lr=0.05):
    """解析刚性旋转 Ω 在干净帧上随 Adam 迭代的演变（复制 joint_opt._estimate_flow_analytic
    的 rotation 分支，附加历史记录）。返回 list[(global_step, omega_deg, loss)]。"""
    T, H, W = I_np.shape
    scale = float(np.max(I_np)) + 1e-12
    In = torch.tensor((I_np / scale)[:, None].astype(np.float32))

    pyr = [In]
    for _ in range(n_levels - 1):
        pyr.append(F.interpolate(pyr[-1], scale_factor=0.5, mode="area"))
    pyr = pyr[::-1]

    def make_flow_at(theta, h, w):
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                torch.arange(w, dtype=torch.float32), indexing="ij")
        xr = xx - cx
        yr = yy - cy
        c = torch.cos(theta[0])
        s = torch.sin(theta[0])
        ux = xr * (1.0 - c) - yr * s
        uy = xr * s + yr * (1.0 - c)
        return torch.stack([ux, uy], dim=-1).unsqueeze(0)

    theta = torch.zeros(1, dtype=torch.float32)
    it_per_level = max(n_iter // n_levels, 1)
    hist = []
    step = 0
    for lv in range(n_levels):
        h, w = pyr[lv].shape[2:]
        theta = theta.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=lr)
        for _ in range(it_per_level):
            opt.zero_grad()
            u = make_flow_at(theta, h, w)
            loss = 0.0
            for t in range(T - 1):
                loss = loss + ((pyr[lv][t + 1:t + 2] - _warp_grid(pyr[lv][t:t + 1], u)) ** 2).sum()
            loss = loss / (T - 1)
            loss.backward()
            opt.step()
            hist.append((step, float(np.degrees(theta.detach()[0])), float(loss.item())))
            step += 1
        theta = theta.detach()
    return hist


def fig_flow_evolution(truth_n, outdir, n_levels=3, n_iter=900):
    """解析 Ω 收敛曲线（干净真值帧），标注 coarse-to-fine 层级边界。"""
    hist = analytic_rotation_history(truth_n, n_levels=n_levels, n_iter=n_iter)
    steps = [h[0] for h in hist]
    omegas = [h[1] for h in hist]
    it_per_level = n_iter // n_levels

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

    ax = axes[0]
    ax.plot(steps, omegas, lw=2)
    for lv in range(1, n_levels):
        x = lv * it_per_level
        ax.axvline(x, color="gray", ls=":", lw=1)
        ax.text(x, min(omegas), "level %d" % (lv + 1), fontsize=8,
                color="dimgray", rotation=90, va="bottom", ha="right")
    ax.axhline(30.0, color="darkgoldenrod", ls="--", lw=1)
    ax.text(0, 30.5, "truth = 30 deg/frame", fontsize=8, color="darkgoldenrod")
    ax.set_xlabel("Adam iteration (total)")
    ax.set_ylabel("recovered rotation Ω (deg/frame)")
    ax.set_title("Analytic rotation convergence")
    ax.set_ylim(-5, 38)
    ax.grid(alpha=0.3)
    print("final recovered Ω = %.2f deg/frame (after %d iters)" %
          (omegas[-1], steps[-1]))

    # 右：收敛后流场（u=R(Ω)·x，精确刚性旋转）
    ax = axes[1]
    T, H, W = truth_n.shape
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    xs = (xx - (W - 1) / 2) * 160.0 / W
    ys = (yy - (H - 1) / 2) * 160.0 / H
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0
    om = np.radians(omegas[-1])
    c, s = np.cos(om), np.sin(om)
    xr = xx - cx
    yr = yy - cy
    ux = xr * (1.0 - c) - yr * s
    uy = xr * s + yr * (1.0 - c)
    ax.imshow(np.asarray(truth_n[0], dtype=float), cmap="gray_r", origin="lower",
              extent=[-80, 80, -80, 80], alpha=0.5)
    ax.quiver(xs, ys, ux, uy, angles="xy", scale_units="xy", scale=1.0,
              color="red", width=0.004)
    ax.set_title("Converged flow field (Ω=%.1f deg/frame)" % omegas[-1], fontsize=9)
    ax.set_xlim(-80, 80)
    ax.set_ylim(-80, 80)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle("Flow recovery during optimization (clean truth frames)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(outdir, "fig5_flow_evolution.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("saved", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/synthetic/uvfits/manifest.json")
    ap.add_argument("--snapdir", default="data/synthetic/uvfits")
    ap.add_argument("--truth", default="data/synthetic/truth.npz")
    ap.add_argument("--flat_cache", default="outputs/stage2/init_static_flux.npy")
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--outdir", default="outputs/stage4")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    z = np.load(args.truth)
    truth = z["truth"]
    truth_n = np.stack([norm_unit_flux(t) for t in truth])
    truth0 = truth[0]
    t0_n = norm_unit_flux(truth0)

    with open(args.manifest) as f:
        man = json.load(f)
    snap0 = man["snaps"][0]
    obs0 = load_obs(os.path.join(args.snapdir, snap0["file"]))
    flux0 = flux_est(obs0)

    # 平先验：直接复用项目旧缓存（旧代码 add_gauss FWHM=40 未乘 RADPERUAS → 实际平先验）
    flat = np.load(args.flat_cache)[0]
    f_n = norm_unit_flux(flat)
    s_flat = ssim(f_n[None, None, ...], t0_n[None, None, ...])
    print("flat (cache) f0max=%.4f SSIM=%.4f" % (flat.max(), s_flat))

    # 正确单位的 40μas 高斯先验 与 环形先验（frame 0）
    print("static RML: gauss 40uas ...")
    gauss = static_rml_gauss_or_ring(obs0, args.npix, args.fov_uas, flux0, "gauss",
                                     prior_fwhm=40.0)
    print("static RML: ring r0=21uas ...")
    ring = static_rml_gauss_or_ring(obs0, args.npix, args.fov_uas, flux0, "ring",
                                    prior_r0=21.0, prior_sigma=5.0)

    g_n = norm_unit_flux(gauss)
    r_n = norm_unit_flux(ring)
    s_gauss = ssim(g_n[None, None, ...], t0_n[None, None, ...])
    s_ring = ssim(r_n[None, None, ...], t0_n[None, None, ...])
    print("gauss SSIM=%.4f | ring SSIM=%.4f" % (s_gauss, s_ring))

    fig_prior_progression(truth0, flat, gauss, ring, args.outdir,
                          fov=args.fov_uas, s_flat=s_flat,
                          s_gauss=s_gauss, s_ring=s_ring)
    fig_flow_evolution(truth_n, args.outdir)


if __name__ == "__main__":
    main()
