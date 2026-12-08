"""阶段4 敏感性分析：Flow-Warp 超参数 λ_warp / λ_smooth 对图像质量与流场恢复的影响。

在合成旋转新月环真值（8 帧，64²/160μas，240 vis/帧）上：
1. λ_w（warp 时序一致项权重）一维扫描：{0.1, 0.3, 1.0, 3.0, 10.0}（λ_s=0.01 固定）
2. λ_s（流场拉普拉斯光滑权重）一维扫描：{0.001, 0.01, 0.1}（λ_w=1.0 固定）

每点报告 SSIM / RMSE（通量归一化 vs 真值）与恢复旋转角（发射区掩码 EPE 口径）。
用于论文「方法对超参数的稳健性」表。

用法（WSL，eht 环境；复用 stage2 的热启动缓存 init_static_flux.npy）：
    python experiments/sensitivity.py --outdir outputs/stage4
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
import patch_ehtim  # noqa: E402

import torch  # noqa: E402

from src.flow.joint_opt import joint_flow_rml
from src.metrics.metrics import flow_report, rmse, ssim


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
    arr = np.asarray(arr, dtype=float)
    arr = np.maximum(arr, 0.0)
    s = arr.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return arr / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/synthetic/uvfits/manifest.json")
    ap.add_argument("--snapdir", default="data/synthetic/uvfits")
    ap.add_argument("--truth", default="data/synthetic/truth.npz")
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--prior_r0", type=float, default=21.0)
    ap.add_argument("--prior_sigma", type=float, default=5.0)
    ap.add_argument("--n_outer", type=int, default=6)
    ap.add_argument("--n_levels", type=int, default=3)
    ap.add_argument("--n_iter_flow", type=int, default=300)
    ap.add_argument("--init_cache",
                    default="outputs/stage2/init_static_flux_r21.0_s5.0.npy")
    ap.add_argument("--outdir", default="outputs/stage4")
    args = ap.parse_args()

    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    truth_norm = norm_unit_flux(truth)

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]

    obs_list, flux_list = [], []
    for s in snaps:
        o = load_obs(os.path.join(args.snapdir, s["file"]))
        obs_list.append(o)
        flux_list.append(flux_est(o))
    flux0 = float(np.nanmedian(flux_list))
    print("loaded %d snapshots, flux0=%.3f Jy" % (len(obs_list), flux0))

    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], args.npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, args.prior_r0 * eh.RADPERUAS, 0.0,
                              args.prior_sigma * eh.RADPERUAS)

    if os.path.exists(args.init_cache):
        init = [np.asarray(a, dtype=np.float32) for a in np.load(args.init_cache)]
        print("loaded cached static RML init (%d frames)" % len(init))
    else:
        raise FileNotFoundError("热启动缓存缺失，请先跑 stage2: " + args.init_cache)

    os.makedirs(args.outdir, exist_ok=True)
    results = {}

    def run_one(tag, lam_w, lam_s, lam_tv):
        imgs, flow = joint_flow_rml(
            obs_list, prior, init_imgs=init, lam_w=lam_w, lam_s=lam_s,
            lam_tv=lam_tv, n_outer=args.n_outer, n_levels=args.n_levels,
            n_iter_flow=args.n_iter_flow, lr_flow=0.05, mask=None, verbose=False)
        imgs_norm = norm_unit_flux(imgs)
        fr = flow_report(flow, flow_true, img_for_mask=truth[0])
        m = {"ssim": ssim(imgs_norm, truth_norm),
             "rmse": rmse(imgs_norm, truth_norm),
             "masked_epe": fr["masked_epe"],
             "rot_deg": fr["rotation_deg"],
             "rot_true_deg": fr["rotation_true_deg"]}
        results[tag] = {"lam_w": lam_w, "lam_s": lam_s, "lam_tv": lam_tv, **m}
        print("[%s] lam_w=%.2f lam_s=%.3f -> SSIM=%.4f RMSE=%.5f rot=%.2f deg" %
              (tag, lam_w, lam_s, m["ssim"], m["rmse"], m["rot_deg"]), flush=True)
        np.save(os.path.join(args.outdir, "recon_%s.npy" % tag), imgs_norm)
        np.save(os.path.join(args.outdir, "flow_%s.npy" % tag), flow)

    # 1. λ_w 扫描（λ_s=0.01 固定）
    print("\n=== sweep lambda_warp (lam_s=0.01 fixed) ===", flush=True)
    for lw in [0.1, 0.3, 1.0, 3.0, 10.0]:
        run_one("lamw_%.1f" % lw, lam_w=lw, lam_s=0.01, lam_tv=0.01)

    # 2. λ_s 扫描（λ_w=1.0 固定）
    print("\n=== sweep lambda_smooth (lam_w=1.0 fixed) ===", flush=True)
    for ls in [0.001, 0.01, 0.1]:
        run_one("lams_%.3f" % ls, lam_w=1.0, lam_s=ls, lam_tv=0.01)

    out = os.path.join(args.outdir, "sensitivity.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved ->", out)

    print("\n=== sensitivity summary ===")
    print("method(lam_w=%.2f, lam_s=%.2f): SSIM=%.4f (ring-prior baseline)" %
          (1.0, 0.01, results["lamw_1.0"]["ssim"]))
    for tag in ["lamw_0.1", "lamw_0.3", "lamw_1.0", "lamw_3.0", "lamw_10.0",
                "lams_0.001", "lams_0.100"]:
        r = results[tag]
        print("  %-12s lam_w=%-5.2f lam_s=%-5.3f  SSIM=%.4f  RMSE=%.5f  rot=%.2f deg" %
              (tag, r["lam_w"], r["lam_s"], r["ssim"], r["rmse"], r["rot_deg"]))


if __name__ == "__main__":
    main()
