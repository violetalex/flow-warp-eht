"""阶段3 方法 C（Flow-Warp）真实 M87* 数据实验。

与合成实验（run_C_joint.py）的区别：
- 真实数据相位含大气/仪器误差，数据保真项用**闭合量** amp+cphase+logcamp（对相位稳健），
  而非合成干净数据的 vis+amp。
- 无真值，故不对比 flow 恢复率；改为逐帧物理诊断（环直径/亮新月方向/通量）与
  **流场幅度**（物理预期：M87* 在 2h 窗口内基本静止，flow ≈ 0，不应出现大位移）。

用法（WSL，eht 环境）：
    python experiments/run_C_real.py \
        --manifest data/processed/manifest.json --snapdir data/processed \
        --npix 128 --fov_uas 160 --outdir outputs/stage3 --tag C_real
"""
import argparse
import json
import os
import sys as _sys

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh  # noqa: E402  先于 torch

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)
import patch_ehtim  # noqa: E402  闭合量快照 bug 修复

import torch  # noqa: E402  ehtim 之后

from src.flow.joint_opt import joint_flow_rml  # noqa: E402


def load_fixed(uvfits):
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


def flux_est(obs):
    uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
    short = uvd < 0.5e9
    return float(np.nanmedian(np.abs(obs.data["vis"][short])))


def static_rml_frame(obs, npix, fov_uas, flux0, prior_r0=21.0, prior_sigma=10.0,
                     amp_w=1.0, simple_w=100.0, tv2_w=10.0, maxit=120):
    """真实数据静态 RML 热启动（闭合量配方 + 环形先验，与静态自校对照一致）。"""
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, prior_r0 * eh.RADPERUAS, 0.0,
                              prior_sigma * eh.RADPERUAS)
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux0,
        data_term={"amp": amp_w, "cphase": 1.0, "logcamp": 1.0},
        reg_term={"simple": simple_w, "tv2": tv2_w},
        maxit=maxit, stop=1e-8)
    return imager.make_image_I(niter=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--snapdir", required=True)
    ap.add_argument("--npix", type=int, default=128)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--prior_fwhm", type=float, default=25.0,
                    help="（兼容旧高斯先验；环形先验用 prior_r0/prior_sigma）")
    ap.add_argument("--prior_r0", type=float, default=21.0,
                    help="环形先验半径（μas，官方环 r=21μas）")
    ap.add_argument("--prior_sigma", type=float, default=10.0,
                    help="环形先验高斯厚度（μas）")
    ap.add_argument("--flux_override", type=float, default=None,
                    help="覆盖 flux_est 的总通量（自校后应为 ~0.6Jy）")
    ap.add_argument("--lam_w", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.01)
    ap.add_argument("--lam_tv", type=float, default=0.01)
    ap.add_argument("--lam_simple", type=float, default=100.0,
                    help="MEM(simple 熵)权重，与热启动静态 RML 的 simple_w 一致")
    ap.add_argument("--n_outer", type=int, default=8)
    ap.add_argument("--n_levels", type=int, default=3)
    ap.add_argument("--n_iter_flow", type=int, default=300)
    ap.add_argument("--lr_flow", type=float, default=0.05)
    ap.add_argument("--flow_model", default="free",
                    choices=["free", "rotation", "translation", "rot_trans", "affine"],
                    help="流场参数化：free=逐像素+拉普拉斯；其余=解析流场（低维正则）")
    ap.add_argument("--outdir", default="outputs/stage3")
    ap.add_argument("--tag", default="C_real")
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]

    obs_list, flux_list = [], []
    for s in snaps:
        o = load_fixed(os.path.join(args.snapdir, s["file"]))
        obs_list.append(o)
        flux_list.append(flux_est(o))
    flux0 = float(np.nanmedian(flux_list))
    if args.flux_override is not None:
        flux0 = args.flux_override
    T = len(obs_list)
    print("loaded %d snapshots, flux0=%.3f Jy" % (T, flux0))

    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], args.npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, args.prior_r0 * eh.RADPERUAS, 0.0,
                              args.prior_sigma * eh.RADPERUAS)

    # 热启动：逐帧静态 RML（缓存）
    os.makedirs(args.outdir, exist_ok=True)
    init_cache = os.path.join(args.outdir,
                              "init_static_%s_r%.1f_s%.1f.npy" %
                              (args.tag, args.prior_r0, args.prior_sigma))
    if os.path.exists(init_cache):
        init = [np.asarray(a, dtype=np.float32) for a in np.load(init_cache)]
        print("loaded cached static RML init (%d frames)" % len(init))
    else:
        print("warm-start static RML (%d frames, closure data)..." % T)
        init = [np.asarray(static_rml_frame(o, args.npix, args.fov_uas, flux0,
                                            prior_r0=args.prior_r0,
                                            prior_sigma=args.prior_sigma,
                                            maxit=120).imarr(), dtype=np.float32)
                for o in obs_list]
        np.save(init_cache, np.stack(init))
        print("static RML done (cached).")

    flow_meta = {}
    imgs, flow = joint_flow_rml(
        obs_list, prior, init_imgs=init, lam_w=args.lam_w, lam_s=args.lam_s,
        lam_tv=args.lam_tv, lam_simple=args.lam_simple, n_outer=args.n_outer,
        n_levels=args.n_levels, n_iter_flow=args.n_iter_flow, lr_flow=args.lr_flow,
        mask=None, verbose=True,
        data_terms=("amp", "cphase", "logcamp"),
        flow_model=args.flow_model, flow_meta=flow_meta)

    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "recon_%s.npy" % args.tag), imgs)
    np.save(os.path.join(args.outdir, "flow_%s.npy" % args.tag), flow)
    # 逐帧保存 fits（供 physical_check.py 与画图）
    for i in range(T):
        im = eh.image.Image(imgs[i], prior.psize, prior.ra, prior.dec,
                            rf=prior.rf, source=prior.source, pulse=prior.pulse)
        im.save_fits(os.path.join(args.outdir, "%s_frame%02d.fits" % (args.tag, i)))

    # 流场幅度（物理预期 ≈0：M87* 2h 内基本静止）
    vmag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)  # px
    dpix = args.fov_uas / args.npix
    print("\n[flow magnitude] mean=%.3f px = %.3f uas, max=%.3f px" %
          (vmag.mean(), vmag.mean() * dpix, vmag.max()))
    if flow_meta.get("theta") is not None:
        th = flow_meta["theta"]
        if args.flow_model == "rotation":
            print("[analytic rotation] Omega = %.5f rad = %.4f deg/frame" %
                  (float(th[0]), float(np.degrees(th[0]))))
        elif args.flow_model == "translation":
            print("[analytic translation] (vx,vy) = (%.4f, %.4f) px/frame" %
                  (float(th[0]), float(th[1])))
        elif args.flow_model == "rot_trans":
            print("[analytic rot_trans] Omega=%.4f deg, (vx,vy)=(%.4f,%.4f)" %
                  (float(np.degrees(th[0])), float(th[1]), float(th[2])))
    print("physical expectation: M87* ~static over 2h -> flow should be ~0 "
          "(no spurious large displacement)\n")

    print("saved recon/flow/fits -> %s" % args.outdir)


if __name__ == "__main__":
    main()
