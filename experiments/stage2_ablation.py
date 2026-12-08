"""阶段2 消融：合成数据上对比 静态RML(A) / R_dt(B) / R_flow(B2) / Flow-Warp(C)。

流程：
1) 读 gen_truth 真值 + uv_sim 产出的合成 uvfits（manifest）。
2) 四路重建（--methods 可选子集，便于增量跑）。
3) 与真值比较 RMSE/SSIM（图像，通量归一化）与 EPE（流场，B2/C）。

用法（WSL 内，eht 环境；先跑 gen_truth.py + uv_sim.py）：
    python experiments/stage2_ablation.py \
        --manifest data/synthetic/uvfits/manifest.json \
        --snapdir data/synthetic/uvfits \
        --truth data/synthetic/truth.npz \
        --methods A,C --npix 64 --fov_uas 160
"""
import argparse
import json
import os
import sys as _sys

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh

# 项目根与 src/ 加入路径（脚本在 experiments/ 下），便于 import src.* 与 patch_ehtim
_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)
import patch_ehtim  # noqa: F401  （闭合量 tlist bug；即便用 vis 也保留，以防切闭合）

from ehtim.imaging import dynamical_imaging as di

from src.metrics.metrics import epe, report, rmse, ssim


def load_obs(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    from ehtim import imaging as _img
    if getattr(obs, "ra", None) is None:
        obs.ra = _img.RA_M87
    if getattr(obs, "dec", None) is None:
        obs.dec = _img.DEC_M87
    if getattr(obs, "rf", None) is None:
        obs.rf = _img.RF_DEFAULT
    if getattr(obs, "source", None) is None:
        obs.source = "M87"
    return obs


def make_prior(obs, npix, fov_uas, flux0, prior_type="ring", prior_r0=21.0,
               prior_sigma=5.0, prior_fwhm=20.0):
    """先验：ring=环形（对称环 I1=0，适合环源）；gauss=紧致高斯（点/热点源）；
    flat=均匀（平移不变，适合平移热点，避免中心先验冻结位置）。"""
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    if prior_type == "flat":
        prior = prior.add_flat(flux0)
    elif prior_type == "gauss":
        prior = prior.add_gauss(flux0, (prior_fwhm * eh.RADPERUAS,
                                        prior_fwhm * eh.RADPERUAS, 0.0))
    else:
        prior = prior.add_ring_m1(flux0, 0.0, prior_r0 * eh.RADPERUAS, 0.0,
                                  prior_sigma * eh.RADPERUAS)
    return prior


def static_rml_frame(obs, npix, fov_uas, flux0, prior_type="ring",
                     prior_r0=21.0, prior_sigma=5.0, prior_fwhm=20.0,
                     simple_w=100.0, tv2_w=1.0, maxit=200):
    """单帧静态 RML（合成数据用 vis+amp 数据项，干净数据无需闭合量）。

    simple_w<=0 时关闭 MEM（仅 tv2），用于 flat 先验的平移不变重建。
    """
    prior = make_prior(obs, npix, fov_uas, flux0, prior_type, prior_r0,
                       prior_sigma, prior_fwhm)
    reg_term = {"tv2": tv2_w}
    if simple_w > 0:
        reg_term["simple"] = simple_w
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux0,
        data_term={"vis": 1.0, "amp": 1.0},
        reg_term=reg_term, maxit=maxit, stop=1e-8)
    return imager.make_image_I(niter=1)


def run_dynamical(obs_list, prior, flux_list, npix, mode, maxit=150,
                  alpha_dt=10.0, alpha_flow=1.0, alpha_flow_tv=50.0,
                  alpha_s2=100.0):
    """ehtim 原生动态成像：mode='dt' -> R_dt(L2)；mode='flow' -> R_flow(D2)。

    alpha_s2 是 MEM("simple" 熵) 权重；flat 先验平移不变场景建议设 0 只留 tv2。
    """
    init_ims = [prior.copy() for _ in obs_list]
    kwargs = dict(
        obs_input=obs_list, init_ims=init_ims, Prior=prior, flux_List=flux_list,
        d1="vis", d2="amp", d3=False,
        alpha_d1=1.0, alpha_d2=1.0, alpha_d3=1.0,
        entropy1="tv2", entropy2="simple", alpha_s1=1.0, alpha_s2=alpha_s2,
        maxit=maxit, stop=1e-10, ttype="nfft", norm_reg=True,
        processes=-1, minimizer_method="L-BFGS-B")
    if mode == "dt":
        kwargs["R_dt"] = {"alpha": alpha_dt, "metric": "Dp", "p": 2.0,
                          "sigma_dt": 0.0}
        result = di.dynamical_imaging(**kwargs)
        return result, None
    else:
        kwargs["R_flow"] = {"alpha": alpha_flow, "metric": "D2",
                            "alpha_flow_tv": alpha_flow_tv}
        kwargs["Flow_Init"] = np.zeros((npix, npix, 2), dtype=float)
        result = di.dynamical_imaging(**kwargs)
        return result["Frames"], result["Flow"]


def ims_to_array(imgs):
    return np.stack([np.asarray(im.imarr(), dtype=float) for im in imgs])


def norm_unit_flux(arr):
    """逐帧归一化到单位总通量（RMSE/SSIM 用，比绝对亮度口径更公平）。"""
    arr = np.asarray(arr, dtype=float)
    arr = np.maximum(arr, 0.0)
    s = arr.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return arr / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--snapdir", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--methods", default="A,B,B2,C")
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--prior_type", default="ring", choices=["ring", "gauss", "flat"],
                    help="先验形状：ring=环形（环源），gauss=紧致高斯（热点源），"
                         "flat=均匀（平移不变，适合平移热点）")
    ap.add_argument("--prior_r0", type=float, default=21.0)
    ap.add_argument("--prior_sigma", type=float, default=5.0)
    ap.add_argument("--prior_fwhm", type=float, default=20.0,
                    help="gauss 先验 FWHM uas（ring 先验用 prior_r0/prior_sigma）")
    ap.add_argument("--simple_w", type=float, default=100.0,
                    help="静态 RML 的 MEM 权重；flat 先验建议设 0 关 MEM 保持平移不变")
    ap.add_argument("--maxit_static", type=int, default=200)
    ap.add_argument("--maxit_dyn", type=int, default=150)
    ap.add_argument("--alpha_dt", type=float, default=10.0)
    ap.add_argument("--alpha_flow", type=float, default=1.0)
    ap.add_argument("--alpha_flow_tv", type=float, default=50.0)
    ap.add_argument("--alpha_s2", type=float, default=100.0,
                    help="动态成像 MEM(simple 熵) 权重；flat 先验建议 0")
    ap.add_argument("--lam_w", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.1)
    ap.add_argument("--outdir", default="outputs/stage2")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    os.makedirs(args.outdir, exist_ok=True)

    # 载入真值
    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    fov_uas = float(z["fov_uas"])
    npix = int(z["npix"])
    T = truth.shape[0]
    truth_norm = norm_unit_flux(truth)

    # 载入合成观测
    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]

    def flux_est(obs):
        # 短基线（源未分辨）幅值中位估总通量；全局中位会被长基线分辨压低
        uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
        short = uvd < 0.5e9
        return float(np.nanmedian(np.abs(obs.data["vis"][short])))

    obs_list, flux_list = [], []
    for s in snaps:
        o = load_obs(os.path.join(args.snapdir, s["file"]))
        obs_list.append(o)
        flux_list.append(flux_est(o))
    flux0 = float(np.nanmedian(flux_list))
    print("loaded %d synthetic snapshots, flux0=%.3f Jy, fov=%.0fuas npix=%d" %
          (len(obs_list), flux0, fov_uas, npix))

    prior = make_prior(obs_list[0], npix, fov_uas, flux0, args.prior_type,
                       args.prior_r0, args.prior_sigma, args.prior_fwhm)

    results = {}

    # ---- A: 静态 RML（逐帧）----
    if "A" in methods:
        print("\n=== A: static RML per frame ===")
        static_ims = [static_rml_frame(o, npix, fov_uas, flux0,
                                       prior_type=args.prior_type,
                                       prior_r0=args.prior_r0,
                                       prior_sigma=args.prior_sigma,
                                       prior_fwhm=args.prior_fwhm,
                                       simple_w=args.simple_w,
                                       maxit=args.maxit_static)
                      for o in obs_list]
        static_arr = norm_unit_flux(ims_to_array(static_ims))
        results["A"] = {"imgs": static_arr}
        print("A  rmse=%.4f  ssim=%.4f" %
              (rmse(static_arr, truth_norm), ssim(static_arr, truth_norm)))

    # ---- B / B2: ehtim 原生动态成像 ----
    for m, mode in (("B", "dt"), ("B2", "flow")):
        if m not in methods:
            continue
        print("\n=== %s: ehtim dynamical_imaging (%s) ===" % (m, mode))
        frames, flow = run_dynamical(
            obs_list, prior, flux_list, npix, mode,
            maxit=args.maxit_dyn, alpha_dt=args.alpha_dt,
            alpha_flow=args.alpha_flow, alpha_flow_tv=args.alpha_flow_tv,
            alpha_s2=args.alpha_s2)
        arr = norm_unit_flux(ims_to_array(frames))
        results[m] = {"imgs": arr, "flow": flow}
        met = {"rmse": rmse(arr, truth_norm), "ssim": ssim(arr, truth_norm)}
        if flow is not None:
            met["epe"] = epe(flow[None, ...], flow_true[0][None, ...])
        print("  ".join("%s=%.4f" % (k, v) for k, v in met.items()))

    # ---- C: Flow-Warp ----
    if "C" in methods:
        print("\n=== C: Flow-Warp (static anchors + warp refine) ===")
        # 锚点 = A 的静态 RML（若未单独跑 A，则现算）
        if "A" in results:
            anchors = results["A"]["imgs"]
        else:
            static_ims = [static_rml_frame(o, npix, fov_uas, flux0,
                                           prior_type=args.prior_type,
                                           prior_r0=args.prior_r0,
                                           prior_sigma=args.prior_sigma,
                                           prior_fwhm=args.prior_fwhm,
                                           simple_w=args.simple_w,
                                           maxit=args.maxit_static)
                          for o in obs_list]
            anchors = norm_unit_flux(ims_to_array(static_ims))

        from src.flow.alt_opt import flow_warp_refine
        from src.flow.warp import brightness_mask
        # 掩码：亮度高于峰值 1%（流场有定义区）。
        # 用数据派生的锚点（静态 RML）而非真值，避免信息泄漏，贴近真实实验。
        mask = brightness_mask(anchors[0], thresh_frac=0.01)
        ref_imgs, ref_flow = flow_warp_refine(
            [anchors[t] for t in range(T)], lam_w=args.lam_w, lam_s=args.lam_s,
            n_outer=3, n_inner_img=100, n_inner_flow=100,
            lr_img=0.05, lr_flow=0.05, mask=mask, verbose=True)
        ref_imgs = norm_unit_flux(ref_imgs)
        results["C"] = {"imgs": ref_imgs, "flow": ref_flow}
        met = {"rmse": rmse(ref_imgs, truth_norm), "ssim": ssim(ref_imgs, truth_norm),
               "epe": epe(ref_flow, flow_true)}
        print("  ".join("%s=%.4f" % (k, v) for k, v in met.items()))

    # ---- 汇总表 ----
    print("\n=== summary (vs truth) ===")
    table = []
    for m in methods:
        if m not in results:
            continue
        r = results[m]
        row = {"method": m, "rmse": rmse(r["imgs"], truth_norm),
               "ssim": ssim(r["imgs"], truth_norm)}
        if r.get("flow") is not None:
            fl = r["flow"]
            ft = flow_true[0] if fl.ndim == 3 else flow_true
            row["epe"] = epe(fl[None, ...] if fl.ndim == 3 else fl, ft)
        table.append(row)
        print("  ".join("%s=%s" % (k, ("%.4f" % v) if isinstance(v, float) else v)
                        for k, v in row.items()))

    with open(os.path.join(args.outdir, "stage2_summary.json"), "w") as f:
        json.dump(table, f, indent=2)
    print("saved summary -> %s" % os.path.join(args.outdir, "stage2_summary.json"))

    # 保存重建图像（npy）供后续绘图
    for m in methods:
        if m in results:
            np.save(os.path.join(args.outdir, "recon_%s.npy" % m),
                    results[m]["imgs"])
            if results[m].get("flow") is not None:
                np.save(os.path.join(args.outdir, "flow_%s.npy" % m),
                        results[m]["flow"])
    print("saved recon arrays -> %s" % args.outdir)


if __name__ == "__main__":
    main()
