"""A3：运动特征叠在静止发射上的相对运动恢复（回应 R2#2）。

真值 = **静止高斯环**（r0=21μas，σ_r=5μas，提供静止参照）+ **平移高斯热点**（FWHM16μas，
每帧平移 (3,1.5)px），用与真实 M87* 相同的**闭合量数据项**（amp+cphase+logcamp）重建，
检验「相对运动」（热点相对静止环移动）能否被联合 Flow-Warp（解析平移）恢复。

关键：热点质心位移相对**图像相位中心**（网格原点）度量；静止环提供固定参照，故热点
相对环的位移 = 绝对质心位移（环质心不动）。

用法（WSL，eht 环境）：
    python experiments/relative_motion.py --manifest data/processed/manifest.json --snapdir data/processed
"""
import argparse
import json
import os
import sys as _sys

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh  # noqa: E402

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)
import patch_ehtim  # noqa: E402
import torch  # noqa: E402

from src.flow.joint_opt import joint_flow_rml  # noqa: E402


def make_ring_plus_moving_hotspot(npix, fov_uas, r0, sigma_r, fwhm_uas, amp,
                                  dx_px, dy_px, T):
    pxs = fov_uas / npix
    y, x = np.mgrid[0:npix, 0:npix]
    xc = (x - (npix - 1) / 2.0) * pxs
    yc = (y - (npix - 1) / 2.0) * pxs
    r = np.hypot(xc, yc)
    ring = np.exp(-0.5 * ((r - r0) / sigma_r) ** 2)
    cx0 = cy0 = (npix - 1) / 2.0
    sigma_px = (fwhm_uas / (2.0 * np.sqrt(2.0 * np.log(2.0)))) / pxs
    frames = []
    for t in range(T):
        cx = cx0 + dx_px * t
        cy = cy0 + dy_px * t
        hot = amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / sigma_px ** 2)
        frames.append(np.maximum(ring + hot, 0.0))
    return np.asarray(frames)


def load_snapshot(uvfits):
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


def simulate_frame(truth_frame, template, pxs_uas, flux0, seed):
    frame = np.maximum(truth_frame, 0.0)
    total = frame.sum()
    frame = frame / (total if total > 0 else 1.0) * flux0
    psize = pxs_uas * eh.RADPERUAS
    img = eh.image.Image(frame, psize, template.ra, template.dec,
                         rf=template.rf, source="M87")
    return img.observe_same(template, ttype="direct", add_th_noise=True,
                            ampcal=True, phasecal=True, opacitycal=True,
                            sgrscat=False, seed=seed, verbose=False)


def static_rml_frame(obs, npix, fov_uas, flux0, maxit=150):
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, 21.0 * eh.RADPERUAS, 0.0,
                              10.0 * eh.RADPERUAS)
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux0,
        data_term={"amp": 1.0, "cphase": 1.0, "logcamp": 1.0},
        reg_term={"simple": 100.0, "tv2": 1.0}, maxit=maxit, stop=1e-8)
    return imager.make_image_I(niter=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--snapdir", required=True)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--flux0", type=float, default=1.0)
    ap.add_argument("--amp", type=float, default=0.8, help="热点峰值（相对环）")
    ap.add_argument("--dx_px", type=float, default=3.0)
    ap.add_argument("--dy_px", type=float, default=1.5)
    ap.add_argument("--n_outer", type=int, default=6)
    ap.add_argument("--outdir", default="outputs/relative_motion")
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"][:6]
    templates = [load_snapshot(os.path.join(args.snapdir, s["file"]))
                 for s in snaps]
    T = len(templates)
    pxs_uas = args.fov_uas / args.npix

    truths = make_ring_plus_moving_hotspot(args.npix, args.fov_uas, 21.0, 5.0,
                                           16.0, args.amp, args.dx_px,
                                           args.dy_px, T)
    obs_list = [simulate_frame(truths[t], templates[t], pxs_uas, args.flux0,
                               42 + t) for t in range(T)]

    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], args.npix, fov)
    prior = prior.add_ring_m1(args.flux0, 0.0, 21.0 * eh.RADPERUAS, 0.0,
                              10.0 * eh.RADPERUAS)
    init = [np.asarray(static_rml_frame(o, args.npix, args.fov_uas, args.flux0,
                                        maxit=150).imarr(), dtype=np.float32)
            for o in obs_list]

    # 热点质心（真值 vs 静态逐帧 A vs 联合 C）
    def centroid(im):
        w = np.maximum(im, 0.0)
        w = w / (w.sum() + 1e-30)
        yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
        return np.array([(w * xx).sum(), (w * yy).sum()])  # (cx, cy) px

    # 热点质心 = 减去环质心（环近似静止，用静止真值环质心=中心）
    center = (args.npix - 1) / 2.0
    truth_hot_cen = [(center + args.dx_px * t, center + args.dy_px * t)
                     for t in range(T)]
    print("[truth] hotspot centroid (x,y) px:")
    for t in range(T):
        print("  f%02d: (%.1f, %.1f)" % (t, truth_hot_cen[t][0], truth_hot_cen[t][1]))

    # 静态逐帧 A 的全图质心（环+热点混合，热点位移会被环稀释）
    cen_A = [centroid(im) for im in init]
    print("[A static] total centroid dx=%.2f px  dy=%.2f px (f0->f%d)"
          % (cen_A[-1][0] - cen_A[0][0], cen_A[-1][1] - cen_A[0][1], T - 1))

    flow_meta = {}
    imgs, flow = joint_flow_rml(
        obs_list, prior, init_imgs=init, lam_w=1.0, lam_s=0.01, lam_tv=0.01,
        lam_simple=100.0, n_outer=args.n_outer, n_levels=3, n_iter_flow=300,
        lr_flow=0.05, mask=None, verbose=False,
        data_terms=("amp", "cphase", "logcamp"),
        flow_model="translation", flow_meta=flow_meta)
    th = flow_meta["theta"]
    print("[C joint, analytic translation] recovered (vx,vy) = (%.3f, %.3f) px/frame"
          % (float(th[0]), float(th[1])))
    print("  truth = (%.1f, %.1f) px/frame" % (args.dx_px, args.dy_px))

    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "truth.npy"), truths)
    np.save(os.path.join(args.outdir, "recon.npy"), imgs)
    np.save(os.path.join(args.outdir, "flow.npy"), flow)
    print("saved -> %s" % args.outdir)


if __name__ == "__main__":
    main()
