"""阶段1 对照 B/B2：ehtim 原生动态成像。

B  = R_dt 时序平滑（L2 帧间距离，metric='Dp', p=2）
B2 = R_flow 连续性方程光流（内置）

用法（WSL 内，eht 环境，先跑 src/data/split.py 生成快照）：
    python src/baseline/movie_rml.py \
        --manifest data/processed/manifest.json --snapdir data/processed \
        --npix 64 --fov_uas 200 --mode dt --alpha_dt 10 \
        --outdir outputs/movie_dt --tag dt
"""
import argparse
import json
import os

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh
import sys
import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
import patch_ehtim  # noqa: F401  修复 tlist 在等长快照上的 tuple 拆解 bug（闭合量必需）

from ehtim.imaging import dynamical_imaging as di


def load_fixed(uvfits):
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


def flux_est(obs):
    uvd = np.sqrt(obs.data["u"] ** 2 + obs.data["v"] ** 2)
    short = uvd < 0.5e9
    return float(np.nanmedian(np.abs(obs.data["vis"][short])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--snapdir", required=True)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=200.0)
    ap.add_argument("--mode", choices=["dt", "flow"], default="dt")
    ap.add_argument("--alpha_dt", type=float, default=10.0)
    ap.add_argument("--alpha_flow", type=float, default=1.0)
    ap.add_argument("--alpha_flow_tv", type=float, default=50.0)
    ap.add_argument("--prior_fwhm", type=float, default=50.0,
                    help="（兼容旧高斯先验；环形先验用 prior_r0/prior_sigma）")
    ap.add_argument("--prior_r0", type=float, default=21.0,
                    help="环形先验半径（μas，官方环 r=21μas）")
    ap.add_argument("--prior_sigma", type=float, default=10.0,
                    help="环形先验高斯厚度（μas）")
    ap.add_argument("--flux_override", type=float, default=None,
                    help="覆盖 flux_est 的总通量（自校后应为 ~0.6Jy）")
    ap.add_argument("--maxit", type=int, default=200)
    ap.add_argument("--outdir", default="outputs/movie")
    ap.add_argument("--tag", default="movie")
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
    print("loaded %d snapshots, flux0=%.3f Jy" % (len(obs_list), flux0))

    # 用第一帧几何建先验（环形先验，避免宽高斯把通量摊到弥漫晕）
    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], args.npix, fov)
    prior = prior.add_ring_m1(flux0, 0.0, args.prior_r0 * eh.RADPERUAS, 0.0,
                              args.prior_sigma * eh.RADPERUAS)

    # 初始帧列表：全部用先验（或可热启动为静态结果）
    init_ims = [prior.copy() for _ in obs_list]

    # 数据项：闭合量（与静态配方一致，对相位误差稳健）
    kwargs = dict(
        obs_input=obs_list, init_ims=init_ims, Prior=prior, flux_List=flux_list,
        d1="amp", d2="cphase", d3="logcamp",
        alpha_d1=1.0, alpha_d2=1.0, alpha_d3=1.0,
        entropy1="tv2", entropy2="simple", alpha_s1=1.0, alpha_s2=100.0,
        maxit=args.maxit, stop=1e-10, ttype="nfft", norm_reg=True,
        processes=-1, minimizer_method="L-BFGS-B",  # -1=不用 multiprocessing（WSL2 下 Pool 会死锁）
    )

    if args.mode == "dt":
        kwargs["R_dt"] = {"alpha": args.alpha_dt, "metric": "Dp", "p": 2.0,
                          "sigma_dt": 0.0}
        result = di.dynamical_imaging(**kwargs)
        frames = result
        flow = None
    else:  # flow
        # 注意：R_flow 只有 metric='D2' 可用（'SymKL'/'KL'/'Dp' 引用了未定义的
        # Rflow_SymKL 等，会 NameError，属 ehtim 1.3.2 bug）
        kwargs["R_flow"] = {"alpha": args.alpha_flow,
                            "metric": "D2", "alpha_flow_tv": args.alpha_flow_tv}
        # Flow_Init 必需（R_flow.alpha!=0 时），形状 (N_pixel, N_pixel, 2)：[...,0]=vx,[...,1]=vy
        kwargs["Flow_Init"] = np.zeros((args.npix, args.npix, 2), dtype=float)
        result = di.dynamical_imaging(**kwargs)
        frames = result["Frames"]
        flow = result["Flow"]

    os.makedirs(args.outdir, exist_ok=True)
    for i, im in enumerate(frames):
        im.save_fits(os.path.join(args.outdir, "%s_frame%02d.fits" % (args.tag, i)))
    print("saved %d frames -> %s" % (len(frames), args.outdir))

    # 每帧 χ²（vis 口径）
    for i, (im, o) in enumerate(zip(frames, obs_list)):
        try:
            print("frame %02d  chi2_vis=%.2f  flux=%.3f Jy" % (
                i, o.chisq(im), float(np.asarray(im.imarr()).sum())))
        except Exception as e:
            print("frame %02d chi2 unavailable: %s" % (i, e))

    if flow is not None:
        np.save(os.path.join(args.outdir, "%s_flow.npy" % args.tag), flow)
        print("saved flow array shape", flow.shape)


if __name__ == "__main__":
    main()
