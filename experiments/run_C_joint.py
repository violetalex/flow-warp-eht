"""方法 C（Flow-Warp 联合优化）正确实现：χ² + 显式 grid_sample warp + 交替优化。

与 run_C_from_anchors.py（锚点后处理版）的区别：I 步直接拟合数据 χ²（ehtim 前向模型），
而不是锚到静态 RML 输出。静态 RML 仅作热启动初始值。

用法（WSL 内，eht 环境；需先跑 gen_truth.py + uv_sim.py 产出合成数据）：
    python experiments/run_C_joint.py \
        --manifest data/synthetic/uvfits/manifest.json \
        --snapdir data/synthetic/uvfits \
        --truth data/synthetic/truth.npz \
        --outdir outputs/stage2
"""
import argparse
import json
import os
import sys as _sys

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh  # noqa: E402  必须先于 torch import（torch 会污染 libstdc++ 搜索路径）

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)
import patch_ehtim  # noqa: E402

import torch  # noqa: E402  （在 ehtim 之后 import）

from src.flow.joint_opt import joint_flow_rml
from src.metrics.metrics import (emission_mask, flow_report, recovered_translation,
                                 rmse, ssim)


def load_obs(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    if getattr(obs, "ra", None) is None:
        obs.ra = eh.imaging.RA_M87
    if getattr(obs, "dec", None) is None:
        obs.dec = eh.imaging.DEC_M87
    if getattr(obs, "rf", None) is None:
        obs.rf = eh.imaging.RF_DEFAULT
    if getattr(obs, "source", None) is None:
        obs.source = "M87"
    return obs


def make_prior(obs, npix, fov_uas, flux0, prior_type="ring", prior_r0=21.0,
               prior_sigma=5.0, prior_fwhm=20.0):
    """先验：ring=环形（对称环 I1=0，M87* 环源）；gauss=紧致高斯（热点源）；
    flat=均匀（平移不变，适合平移热点，避免中心先验冻结位置）。

    关键（读图诊断结论）：环源用宽高斯先验(40μas) + MEM 会把 73% 通量摊到弥漫晕；
    环形先验让 MEM 拉向「环」。点/热点源则用紧致高斯先验。
    """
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
                     simple_w=100.0, tv2_w=1.0, maxit=120):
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


def norm_unit_flux(arr):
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
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--prior_type", default="ring", choices=["ring", "gauss", "flat"],
                    help="先验形状：ring=环形（环源），gauss=紧致高斯（热点源），"
                         "flat=均匀（平移不变，适合平移热点）")
    ap.add_argument("--prior_r0", type=float, default=21.0,
                    help="环形先验半径 (uas)")
    ap.add_argument("--prior_sigma", type=float, default=5.0,
                    help="环形先验宽度 (uas)")
    ap.add_argument("--prior_fwhm", type=float, default=20.0,
                    help="gauss 先验 FWHM (uas)")
    ap.add_argument("--lam_w", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.01)
    ap.add_argument("--lam_tv", type=float, default=0.01)
    ap.add_argument("--lam_simple", type=float, default=100.0,
                    help="MEM(simple 熵)权重，与热启动静态 RML 的 simple_w 一致；flat 先验建议 0")
    ap.add_argument("--simple_w", type=float, default=100.0,
                    help="热启动静态 RML 的 MEM 权重；flat 先验建议 0 关 MEM")
    ap.add_argument("--flow_model", default="free",
                    choices=["free", "rotation", "translation", "rot_trans", "affine"],
                    help="流场参数化：free=逐像素+拉普拉斯光滑；其余=解析流场（低维正则）")
    ap.add_argument("--n_outer", type=int, default=8)
    ap.add_argument("--n_levels", type=int, default=3)
    ap.add_argument("--n_iter_flow", type=int, default=300)
    ap.add_argument("--lr_flow", type=float, default=0.05)
    ap.add_argument("--outdir", default="outputs/stage2")
    args = ap.parse_args()

    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    T = truth.shape[0]
    truth_norm = norm_unit_flux(truth)

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]

    def flux_est(obs):
        uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
        short = uvd < 0.5e9
        return float(np.nanmedian(np.abs(obs.data["vis"][short])))

    obs_list, flux_list = [], []
    for s in snaps:
        o = load_obs(os.path.join(args.snapdir, s["file"]))
        obs_list.append(o)
        flux_list.append(flux_est(o))
    flux0 = float(np.nanmedian(flux_list))
    print("loaded %d snapshots, flux0=%.3f Jy" % (len(obs_list), flux0))

    prior = make_prior(obs_list[0], args.npix, args.fov_uas, flux0,
                       args.prior_type, args.prior_r0, args.prior_sigma,
                       args.prior_fwhm)

    # 热启动：静态 RML（flux 单位），给联合优化一个好的数据贴合起点。
    # 缓存键含先验参数，换先验时自动失效重算。
    if args.prior_type == "flat":
        init_cache = os.path.join(
            args.outdir, "init_static_flux_flat_sw%.1f.npy" % args.simple_w)
    elif args.prior_type == "gauss":
        init_cache = os.path.join(
            args.outdir, "init_static_flux_%s_f%.1f.npy" %
            (args.prior_type, args.prior_fwhm))
    else:
        init_cache = os.path.join(
            args.outdir, "init_static_flux_r%.1f_s%.1f.npy" %
            (args.prior_r0, args.prior_sigma))
    if os.path.exists(init_cache):
        init = [np.asarray(a, dtype=np.float32) for a in np.load(init_cache)]
        print("loaded cached static RML init (%d frames)" % len(init))
    else:
        print("warm-start static RML (%d frames, ring prior)..." % T)
        init = [np.asarray(static_rml_frame(o, args.npix, args.fov_uas, flux0,
                                            prior_type=args.prior_type,
                                            prior_r0=args.prior_r0,
                                            prior_sigma=args.prior_sigma,
                                            prior_fwhm=args.prior_fwhm,
                                            simple_w=args.simple_w,
                                            maxit=120).imarr(), dtype=np.float32)
                for o in obs_list]
        os.makedirs(args.outdir, exist_ok=True)
        np.save(init_cache, np.stack(init))
        print("static RML done (cached).")

    flow_meta = {}
    imgs, flow = joint_flow_rml(
        obs_list, prior, init_imgs=init, lam_w=args.lam_w, lam_s=args.lam_s,
        lam_tv=args.lam_tv, lam_simple=args.lam_simple, n_outer=args.n_outer,
        n_levels=args.n_levels, n_iter_flow=args.n_iter_flow, lr_flow=args.lr_flow,
        mask=None, verbose=True, flow_model=args.flow_model, flow_meta=flow_meta)

    imgs_norm = norm_unit_flux(imgs)
    fr = flow_report(flow, flow_true, img_for_mask=truth[0])
    met = {"rmse": rmse(imgs_norm, truth_norm),
           "ssim": ssim(imgs_norm, truth_norm),
           "masked_epe": fr["masked_epe"],
           "rot_deg": fr["rotation_deg"],
           "rot_true_deg": fr["rotation_true_deg"]}
    # 平移恢复（热点模式）：发射区时间平均流场 -> 恢复 (dx,dy)，对比真值常数平移
    mask = emission_mask(truth[0], 0.01)
    dx_est, dy_est = recovered_translation(flow.mean(axis=0), mask=mask)
    met["trans_dx"] = dx_est
    met["trans_dy"] = dy_est
    if "dx_px" in z and "dy_px" in z:
        met["trans_dx_true"] = float(z["dx_px"])
        met["trans_dy_true"] = float(z["dy_px"])
    # 解析流场参数（flow_model != free）：直接报告恢复的解析运动律
    if flow_meta.get("theta") is not None:
        th = flow_meta["theta"]
        if args.flow_model == "rotation":
            met["omega_rad"] = float(th[0])
            met["omega_deg"] = float(np.degrees(th[0]))
        elif args.flow_model == "translation":
            met["vx"] = float(th[0])
            met["vy"] = float(th[1])
        elif args.flow_model == "rot_trans":
            met["omega_deg"] = float(np.degrees(th[0]))
            met["vx"] = float(th[1])
            met["vy"] = float(th[2])
        elif args.flow_model == "affine":
            met["a"], met["b"], met["c"] = float(th[0]), float(th[1]), float(th[2])
            met["d"], met["e"], met["f"] = float(th[3]), float(th[4]), float(th[5])
    print("method=C(joint)  " + "  ".join("%s=%.4f" % (k, v) for k, v in met.items()))

    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "recon_C_joint.npy"), imgs_norm)
    np.save(os.path.join(args.outdir, "flow_C_joint.npy"), flow)
    print("saved recon_C_joint.npy + flow_C_joint.npy -> %s" % args.outdir)


if __name__ == "__main__":
    main()
