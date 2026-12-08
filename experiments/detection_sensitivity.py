"""A1：检测灵敏度标定（回应 R2#1 / 主编核心关切）。

把「不同方位角对比度 asym、不同转速 dtheta」的旋转新月真值，注入**真实 M87* 6 快照
(u,v) 覆盖**（data/processed/snap_*.fits，每帧一张真实覆盖），走与真实 M87* 完全相同的
重建管线（环形先验 r0=21μas/σ=10μas + 闭合量数据项 + 解析旋转流场），量化「可检测的
最低转速」随对比度的变化。

目的：把真实 M87* 拟合出的 Ω=0.57°/帧 重新定位为「低于检测阈值的未检出」，并给出
该阈值（= 同样管线下，多快的旋转新月才能被恢复出显著非零 Ω）。

用法（WSL，eht 环境）：
    python experiments/detection_sensitivity.py \
        --manifest data/processed/manifest.json --snapdir data/processed \
        --asym 0.1 0.3 0.5 0.7 --dtheta 0 10 30 \
        --npix 64 --fov_uas 128 --outdir outputs/detection_sens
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

from src.sim.gen_truth import make_crescent  # noqa: E402
from src.flow.joint_opt import joint_flow_rml  # noqa: E402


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


def truth_to_image(frame, pxs_uas, flux0, template):
    """无量纲真值帧 -> ehtim Image（总通量=flux0，坐标对齐模板）。"""
    frame = np.maximum(np.asarray(frame, dtype=float), 0.0)
    total = frame.sum()
    if total <= 0:
        total = 1.0
    frame = frame / total * flux0
    psize = pxs_uas * eh.RADPERUAS
    return eh.image.Image(frame, psize, template.ra, template.dec,
                          rf=template.rf, source="M87")


def simulate_frame(truth_frame, template, pxs_uas, flux0, seed):
    """把单帧真值通过一张真实快照 (u,v) 覆盖做 direct FT + 热噪声采样。

    只保留热噪声（ampcal/phasecal/opacitycal=True = 数据已校准、无残留系统误差，
    即「干净」数据），隔离到「稀疏 (u,v) 覆盖 + 热噪声」这一真实瓶颈。
    """
    img = truth_to_image(truth_frame, pxs_uas, flux0, template)
    obs = img.observe_same(
        template, ttype="direct", add_th_noise=True,
        ampcal=True, phasecal=True, opacitycal=True,
        sgrscat=False, seed=seed, verbose=False)
    return obs


def static_rml_frame(obs, npix, fov_uas, flux0, prior_r0=21.0, prior_sigma=10.0,
                     amp_w=1.0, simple_w=100.0, tv2_w=10.0, maxit=120):
    """真实 M87* 同款静态 RML 热启动（闭合量 + 环形先验）。"""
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


def run_cell(templates, npix, fov_uas, r0, sigma_r, asym, dtheta, flux0,
             data_terms, outdir, tag, n_outer=8, n_iter_flow=300,
             prior_r0=21.0, prior_sigma=10.0, lam_simple=100.0, lam_w=1.0,
             lam_s=0.01, lam_tv=0.01, seed=42):
    """对 (asym, dtheta) 跑一整条「真值→仿真→重建」链路，返回诊断字典。"""
    T = len(templates)
    pxs_uas = fov_uas / npix

    # 1) 生成旋转新月真值（T 帧，每帧 dtheta 度）
    truths, _ = make_crescent(
        npix, fov_uas, r0, sigma_r, asym, 1, theta0=0.0, dtheta=dtheta, T=T)

    # 2) 每帧通过对应真实快照覆盖仿真（干净热噪声）
    obs_list = [simulate_frame(truths[t], templates[t], pxs_uas, flux0, seed + t)
                for t in range(T)]

    # 3) 先验（与真实 M87* 一致：环形 r0=21/σ=10）
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, prior_r0 * eh.RADPERUAS, 0.0,
                              prior_sigma * eh.RADPERUAS)

    # 4) 静态 RML 热启动（逐帧）
    init = [np.asarray(static_rml_frame(o, npix, fov_uas, flux0,
                                        prior_r0=prior_r0,
                                        prior_sigma=prior_sigma,
                                        maxit=120).imarr(), dtype=np.float32)
            for o in obs_list]

    # 5) 联合 Flow-Warp（解析旋转），返回流场参数 theta=[Ω]
    flow_meta = {}
    imgs, flow = joint_flow_rml(
        obs_list, prior, init_imgs=init, lam_w=lam_w, lam_s=lam_s,
        lam_tv=lam_tv, lam_simple=lam_simple, n_outer=n_outer,
        n_levels=3, n_iter_flow=n_iter_flow, lr_flow=0.05, mask=None,
        verbose=False, data_terms=data_terms, flow_model="rotation",
        flow_meta=flow_meta)

    omega_deg = float(np.degrees(flow_meta["theta"][0]))

    # 诊断：重建序列的逐帧质心方位角（判断新月方位是否被冻结）
    pxs = fov_uas / npix
    yy, xx = np.mgrid[0:npix, 0:npix]
    xc = (xx - (npix - 1) / 2.0) * pxs
    yc = (yy - (npix - 1) / 2.0) * pxs
    pa = []
    for f in imgs:
        w = np.maximum(f, 0.0)
        w = w / (w.sum() + 1e-30)
        pa.append(float(np.degrees(np.arctan2((w * yc).sum(), (w * xc).sum()))))
    pa = np.asarray(pa)
    pa_span = float(pa.max() - pa.min())

    result = dict(asym=asym, dtheta=dtheta, recovered_omega_deg=omega_deg,
                  pa_deg=pa.tolist(), pa_span_deg=pa_span)

    # 保存中间产物
    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, "truth_%s.npy" % tag), truths)
    np.save(os.path.join(outdir, "recon_%s.npy" % tag), imgs)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--snapdir", required=True)
    ap.add_argument("--asym", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7])
    ap.add_argument("--dtheta", type=float, nargs="+", default=[0.0, 10.0, 30.0])
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--r0", type=float, default=21.0, help="真值环半径 μas")
    ap.add_argument("--sigma_r", type=float, default=5.0, help="真值环宽度 μas")
    ap.add_argument("--flux0", type=float, default=1.0, help="合成源总通量 Jy")
    ap.add_argument("--prior_r0", type=float, default=21.0)
    ap.add_argument("--prior_sigma", type=float, default=10.0)
    ap.add_argument("--data_terms", default="closure",
                    choices=["closure", "vis"],
                    help="closure=amp+cphase+logcamp（与真实 M87* 一致）；vis=vis+amp")
    ap.add_argument("--n_outer", type=int, default=8)
    ap.add_argument("--n_iter_flow", type=int, default=300)
    ap.add_argument("--lam_simple", type=float, default=100.0)
    ap.add_argument("--outdir", default="outputs/detection_sens")
    args = ap.parse_args()

    data_terms = ("amp", "cphase", "logcamp") if args.data_terms == "closure" \
        else ("vis", "amp")

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]
    templates = [load_snapshot(os.path.join(args.snapdir, s["file"]))
                 for s in snaps]
    print("loaded %d real snapshot coverages: %s" %
          (len(templates), [s["n_vis"] for s in snaps]))

    os.makedirs(args.outdir, exist_ok=True)
    results = []
    for asym in args.asym:
        for dtheta in args.dtheta:
            tag = "a%.1f_d%.0f" % (asym, dtheta)
            print("=== asym=%.1f  dtheta=%.0f°/frame ===" % (asym, dtheta))
            r = run_cell(templates, args.npix, args.fov_uas, args.r0,
                         args.sigma_r, asym, dtheta, args.flux0, data_terms,
                         args.outdir, tag, n_outer=args.n_outer,
                         n_iter_flow=args.n_iter_flow,
                         prior_r0=args.prior_r0, prior_sigma=args.prior_sigma,
                         lam_simple=args.lam_simple)
            results.append(r)
            print("  recovered Omega = %+.4f°/frame   (injected %+.1f°)"
                  % (r["recovered_omega_deg"], dtheta))

    out = os.path.join(args.outdir, "results.json")
    with open(out, "w") as f:
        json.dump(dict(results=results, grid=dict(asym=args.asym,
                    dtheta=args.dtheta)), f, indent=2)
    print("\nsaved -> %s" % out)

    # 汇总表：可检测阈值（= 恢复 Ω 超过静止 dtheta=0 噪声底的首个转速）
    print("\n--- summary (recovered Omega deg/frame) ---")
    header = "asym\\dtheta " + "".join("%8.0f" % d for d in args.dtheta)
    print(header)
    for asym in args.asym:
        row = "  %.1f      " % asym
        for d in args.dtheta:
            r = next(x for x in results if x["asym"] == asym and x["dtheta"] == d)
            row += "%8.3f" % r["recovered_omega_deg"]
        print(row)


if __name__ == "__main__":
    main()
