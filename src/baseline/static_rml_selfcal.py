"""阶段3 静态 M87* 成像（含自校准），对标官方 EHT 2017 流程。

官方 fiducial 流程（FERMILAB/EHT 2017 pipeline）：
1. 初始幅度自校准：60uas FWHM、0.6Jy 高斯模型，校准 LMT/全站。
2. 4 轮「成像(闭合量) → 自校准」：先 phase 自校，后 amplitude+phase 自校。
3. 最终图像显示 ~42uas 环 + 南侧亮新月 + 阴影。

自校准吸收残余增益/相位误差（netcal 之后仍剩 ~2% 系统误差），使环结构浮现。
关键：成像数据项用闭合量（gain 不变），自校准只消增益误差、不吸收源结构（源远小于 FOV）。

用法（WSL，eht 环境）：
    python src/baseline/static_rml_selfcal.py \
        --uvfits data/raw/SR1_M87_2017_095_hi_hops_netcal_StokesI.uvfits \
        --outdir outputs/stage3 --tag static_selfcal
"""
import argparse
import os

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False
import ehtim as eh  # noqa: E402
import sys as _sys

_sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import patch_ehtim  # noqa: E402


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


def image_closure(obs, npix, fov_uas, flux, prior_r0=21.0, prior_sigma=10.0,
                  prior_fwhm=40.0, use_ring=True, maxit=300,
                  amp_w=0.2, simple_w=100.0, tv2_w=1.0, flux_w=1e4):
    """用闭合量成像（gain 不变数据项）。

    use_ring=True 时用环形先验 r0=prior_r0（官方 42μas 环），避免宽高斯先验把通量
    摊到弥漫晕（合成实验已证实环形先验是紧致环恢复的主控因素）。
    """
    fov = fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, npix, fov)
    if use_ring:
        prior = prior.add_ring_m1(flux, 0.0, prior_r0 * eh.RADPERUAS, 0.0,
                                  prior_sigma * eh.RADPERUAS)
    else:
        prior = prior.add_gauss(flux, (prior_fwhm, prior_fwhm, 0))
    reg_term = {"simple": simple_w, "tv2": tv2_w, "flux": flux_w}
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux,
        data_term={"amp": amp_w, "cphase": 1.0, "logcamp": 1.0},
        reg_term=reg_term, maxit=maxit, stop=1e-8)
    return imager.make_image_I(niter=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvfits", required=True)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--flux", type=float, default=0.6,
                    help="紧致通量 zbl（初始自校准模型总通量）")
    ap.add_argument("--prior_r0", type=float, default=21.0,
                    help="环形先验半径（μas，官方环 r=21μas）")
    ap.add_argument("--prior_sigma", type=float, default=10.0,
                    help="环形先验高斯厚度（μas）")
    ap.add_argument("--no_ring", action="store_true",
                    help="退化为旧高斯先验（FWHM 40μas）")
    ap.add_argument("--save_uvfits", action="store_true",
                    help="保存自校准后的 uvfits（供动态快照切分复用）")
    ap.add_argument("--n_phase", type=int, default=3, help="phase 自校轮数")
    ap.add_argument("--n_both", type=int, default=2, help="amp+phase 自校轮数")
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--outdir", default="outputs/stage3")
    ap.add_argument("--tag", default="static_selfcal")
    args = ap.parse_args()

    obs = load_fixed(args.uvfits)
    obs.add_scans()
    fov = args.fov_uas * eh.RADPERUAS

    # 1. 初始幅度自校准：60uas、0.6Jy 高斯模型（FERMILAB）
    # scan_solutions=True：每扫描一个增益解（~百量级），远快于逐时间（~700）。
    prior0 = eh.image.make_square(obs, args.npix, fov)
    prior0 = prior0.add_gauss(args.flux, (60.0, 60.0, 0))
    print("[selfcal] round 0: amplitude self-cal to 60uas/%.1fJy Gaussian..." % args.flux)
    obs_sc = eh.calibrating.self_cal.self_cal(
        obs, prior0, method='amp', pad_amp=0.05, ttype='direct', processes=-1,
        scan_solutions=True, msgtype='none')

    im = prior0

    # 2. phase 自校准 + 成像（迭代）
    for r in range(args.n_phase):
        print("[selfcal] round %d: imaging (closure)..." % (r + 1), flush=True)
        im = image_closure(obs_sc, args.npix, args.fov_uas, args.flux,
                           prior_r0=args.prior_r0, prior_sigma=args.prior_sigma,
                           use_ring=not args.no_ring, maxit=args.maxit)
        print("[selfcal] round %d: phase self-cal..." % (r + 1), flush=True)
        obs_sc = eh.calibrating.self_cal.self_cal(
            obs_sc, im, method='phase', ttype='direct', processes=-1,
            scan_solutions=True, msgtype='none')

    # 3. amp+phase 自校准 + 成像（迭代）
    for r in range(args.n_both):
        print("[selfcal] round %d: imaging (closure)..." % (args.n_phase + r + 1), flush=True)
        im = image_closure(obs_sc, args.npix, args.fov_uas, args.flux,
                           prior_r0=args.prior_r0, prior_sigma=args.prior_sigma,
                           use_ring=not args.no_ring, maxit=args.maxit)
        print("[selfcal] round %d: amp+phase self-cal..." % (args.n_phase + r + 1), flush=True)
        obs_sc = eh.calibrating.self_cal.self_cal(
            obs_sc, im, method='both', ttype='direct', processes=-1,
            scan_solutions=True, msgtype='none')

    # 最终成像
    print("[selfcal] final imaging (closure)...", flush=True)
    im = image_closure(obs_sc, args.npix, args.fov_uas, args.flux,
                       prior_r0=args.prior_r0, prior_sigma=args.prior_sigma,
                       use_ring=not args.no_ring, maxit=args.maxit)

    os.makedirs(args.outdir, exist_ok=True)
    im.save_fits(os.path.join(args.outdir, "%s.fits" % args.tag))
    print("saved -> %s/%s.fits" % (args.outdir, args.tag))
    print("chi2 (recomputed):", obs_sc.chisq(im))

    if args.save_uvfits:
        sc_path = os.path.join(args.outdir, "%s.uvfits" % args.tag)
        obs_sc.save_uvfits(sc_path)
        print("saved self-cal uvfits ->", sc_path)


if __name__ == "__main__":
    main()
