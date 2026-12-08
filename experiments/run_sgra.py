"""Sgr A* 动态成像（回应 R1#7/#8）：A(静态逐帧) + C(Flow-Warp 联合) 对比。

与 M87*（run_C_real.py）的区别：
- Sgr A* 在 EHT 分辨率下近似点源/紧致（~50μas），用**紧致高斯先验**而非 M87 的环形先验；
- 通量逐帧变化（Sgr A* 已知在分钟尺度上变化），每帧单独估计 flux（短基线中位 |vis|）；
- 数据项用闭合量 amp+cphase+logcamp（对残余增益/相位误差稳健），数据为已自校 uvfits。

用法（WSL，eht 环境）：
    python experiments/run_sgra.py \
        --manifest data/sgra_096_sc/manifest.json --snapdir data/sgra_096_sc \
        --start_idx 33 --n_snaps 11 --npix 64 --fov_uas 128 \
        --prior_fwhm 40 --outdir outputs/sgra --tag Sgra096_C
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
import patch_ehtim  # noqa: E402

import torch  # noqa: E402  ehtim 之后

from src.flow.joint_opt import joint_flow_rml  # noqa: E402


def load_fixed(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    # Sgr A* uvfits 已内嵌 ra/dec/rf/source，此处仅为兜底
    if getattr(obs, "ra", None) is None:
        obs.ra = eh.imaging.RA_M87
    if getattr(obs, "dec", None) is None:
        obs.dec = eh.imaging.DEC_M87
    if getattr(obs, "rf", None) is None:
        obs.rf = eh.imaging.RF_DEFAULT
    if getattr(obs, "source", None) is None:
        obs.source = "SGRA"
    return obs


def flux_est(obs, cut=0.5e9):
    uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
    short = uvd < cut
    if short.sum() == 0:
        short = uvd < 1.0e9
    return float(np.nanmedian(np.abs(obs.data["vis"][short])))


def static_rml_frame(obs, npix, fov_uas, flux0, prior_fwhm=40.0,
                     amp_w=1.0, simple_w=100.0, tv2_w=1.0, maxit=200):
    """Sgr A* 静态 RML 热启动：紧致高斯先验 + 闭合量。"""
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    prior = prior.add_gauss(flux0, (prior_fwhm * eh.RADPERUAS,
                                    prior_fwhm * eh.RADPERUAS, 0))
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
    ap.add_argument("--start_idx", type=int, default=33)
    ap.add_argument("--n_snaps", type=int, default=11)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--prior_fwhm", type=float, default=40.0)
    ap.add_argument("--lam_w", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.01)
    ap.add_argument("--lam_tv", type=float, default=0.01)
    ap.add_argument("--lam_simple", type=float, default=100.0)
    ap.add_argument("--n_outer", type=int, default=6)
    ap.add_argument("--n_iter_flow", type=int, default=300)
    ap.add_argument("--flow_model", default="rotation",
                    choices=["free", "rotation", "translation", "rot_trans", "affine"])
    ap.add_argument("--outdir", default="outputs/sgra")
    ap.add_argument("--tag", default="Sgra_C")
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"][args.start_idx:args.start_idx + args.n_snaps]
    obs_list, flux_list = [], []
    for s in snaps:
        o = load_fixed(os.path.join(args.snapdir, s["file"]))
        obs_list.append(o)
        flux_list.append(flux_est(o))
    T = len(obs_list)
    print("loaded %d snapshots (idx %d..%d), per-frame flux (Jy):"
          % (T, args.start_idx, args.start_idx + T - 1))
    for i, (s, fl) in enumerate(zip(snaps, flux_list)):
        print("  t_mid=%.3f h  n_vis=%d  flux=%.3f Jy" % (s["t_mid"], s["n_vis"], fl))
    flux0 = float(np.nanmedian(flux_list))
    print("median flux0 = %.3f Jy" % flux0)

    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], args.npix, fov)
    prior = prior.add_gauss(flux0, (args.prior_fwhm * eh.RADPERUAS,
                                    args.prior_fwhm * eh.RADPERUAS, 0))

    os.makedirs(args.outdir, exist_ok=True)
    init_cache = os.path.join(args.outdir, "init_sgra_%s_%d_%d.npy" %
                              (args.tag, args.start_idx, T))
    if os.path.exists(init_cache):
        init = [np.asarray(a, dtype=np.float32) for a in np.load(init_cache)]
        print("loaded cached static RML init (%d frames)" % len(init))
    else:
        print("warm-start static RML (%d frames, closure data)..." % T)
        init = [np.asarray(static_rml_frame(o, args.npix, args.fov_uas, fl,
                                            prior_fwhm=args.prior_fwhm,
                                            maxit=200).imarr(), dtype=np.float32)
                for o, fl in zip(obs_list, flux_list)]
        np.save(init_cache, np.stack(init))
        print("static RML done (cached).")

    # 逐帧静态 A 的物理诊断：通量 + 质心
    print("\n[A] static per-frame diagnostics:")
    for i, im in enumerate(init):
        cen = np.unravel_index(np.argmax(im), im.shape)
        print("  frame %02d: flux_sum=%.3f Jy  peak_px=(%d,%d)" %
              (i, float(im.sum()), cen[1], cen[0]))

    flow_meta = {}
    imgs, flow = joint_flow_rml(
        obs_list, prior, init_imgs=init, lam_w=args.lam_w, lam_s=args.lam_s,
        lam_tv=args.lam_tv, lam_simple=args.lam_simple, n_outer=args.n_outer,
        n_levels=3, n_iter_flow=args.n_iter_flow, lr_flow=0.05, mask=None,
        verbose=True, data_terms=("amp", "cphase", "logcamp"),
        flow_model=args.flow_model, flow_meta=flow_meta)

    np.save(os.path.join(args.outdir, "recon_%s.npy" % args.tag), imgs)
    np.save(os.path.join(args.outdir, "flow_%s.npy" % args.tag), flow)
    vmag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    dpix = args.fov_uas / args.npix
    print("\n[flow magnitude] mean=%.3f px = %.3f uas, max=%.3f px"
          % (vmag.mean(), vmag.mean() * dpix, vmag.max()))
    if flow_meta.get("theta") is not None:
        th = flow_meta["theta"]
        if args.flow_model == "rotation":
            print("[analytic rotation] Omega = %.5f rad = %.4f deg/frame"
                  % (float(th[0]), float(np.degrees(th[0]))))
        elif args.flow_model == "translation":
            print("[analytic translation] (vx,vy)=(%.4f,%.4f) px/frame"
                  % (float(th[0]), float(th[1])))
    print("saved recon/flow -> %s" % args.outdir)


if __name__ == "__main__":
    main()
