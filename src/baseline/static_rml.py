"""阶段0 对照A：静态 RML 成像（全部 uv 合并成一张图）。

用法（WSL 内，eht 环境）：
    python src/baseline/static_rml.py --uvfits data/raw/SR1_M87_2017_095_hi_hops_netcal_StokesI.uvfits
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.utils import iers

# 禁 astropy IERS 联网下载，避免 save_fits 在无网/弱网环境卡 300s
iers.conf.auto_download = False

import ehtim as eh
import sys
import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
import patch_ehtim  # noqa: F401  修复 tlist 闭合量 bug（快照/子集数据必需）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvfits", required=True)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--maxit", type=int, default=500)
    ap.add_argument("--prior_fwhm", type=float, default=40.0)
    ap.add_argument("--flux", type=float, default=0.6,
                    help="总紧致通量（zbl）。官方 M87* 2017 核 ~0.6 Jy（不含喷流）")
    ap.add_argument("--simple_w", type=float, default=100.0)
    ap.add_argument("--tv_w", type=float, default=1.0)
    ap.add_argument("--tv2_w", type=float, default=1.0)
    ap.add_argument("--flux_w", type=float, default=1e4)
    ap.add_argument("--amp_w", type=float, default=0.2)
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--tag", default="static_A")
    args = ap.parse_args()

    obs = eh.obsdata.load_uvfits(args.uvfits)
    print("=== obs summary ===")
    print("n_vis:", len(obs.data))
    print("fields:", obs.data.dtype.names)

    # 该 Stokes I 转换后的 uvfits 头里缺 RA/Dec/rf/source，手动补 M87* 坐标
    from ehtim import imaging as _img
    if getattr(obs, "ra", None) is None:
        obs.ra = _img.RA_M87
    if getattr(obs, "dec", None) is None:
        obs.dec = _img.DEC_M87
    if getattr(obs, "rf", None) is None:
        obs.rf = _img.RF_DEFAULT
    if getattr(obs, "source", None) is None:
        obs.source = "M87"
    print("set source coords: ra=%.6f dec=%.6f rf=%.1f" % (obs.ra, obs.dec, obs.rf))

    obs.add_scans()  # 原地修改（返回 None），不要重新赋值

    fov = args.fov_uas * eh.RADPERUAS
    prior = eh.image.make_square(obs, args.npix, fov)  # 空方形图，仅定几何/元数据

    # 总紧致通量用官方 zbl=0.6 Jy（核，不含喷流）；短基线中位 ~1.12 Jy 会含扩展喷流。
    flux = args.flux
    fwhm_prior = args.prior_fwhm  # 高斯先验 FWHM（uas）；环直径追踪此值，40uas 是 fiducial 配方
    prior = prior.add_gauss(flux, (fwhm_prior, fwhm_prior, 0))
    print("flux(zbl) = %.3f Jy, prior fwhm = %.0f uas" % (flux, fwhm_prior))

    # M87* 2017 fiducial 配方（eht-imaging）：闭合量 amp+cphase+logcamp，正则 simple/tv/tv2/flux。
    # flux 权重 1e4 强约束总通量=0.6Jy；simple(MEM)=100 是环结构关键（降至 1 环消失）。
    # 注意：ehtim 1.3.2 的 'tv' 项梯度有 0/0 NaN bug（含 tv=0 也会触发），故仅在 tv_w>0 时加入，
    # 默认走 tv2（fiducial 配方里 tv2 已是主光滑项）。
    reg_term = {"simple": args.simple_w, "tv2": args.tv2_w, "flux": args.flux_w}
    if args.tv_w > 0:
        reg_term["tv"] = args.tv_w
    imager = eh.imager.Imager(
        obs, prior, prior_im=prior, flux=flux,
        data_term={"amp": args.amp_w, "cphase": 1.0, "logcamp": 1.0},
        reg_term=reg_term,
        maxit=args.maxit, stop=1e-8,
    )
    out = imager.make_image_I(niter=1)

    os.makedirs(args.outdir, exist_ok=True)

    # 保存 fits
    try:
        out.save_fits(os.path.join(args.outdir, f"{args.tag}.fits"))
        print("saved fits")
    except Exception as e:
        print("save_fits failed:", e)

    # 保存 PNG（无头环境用 Agg）
    fig, ax = plt.subplots(figsize=(6, 6))
    imarr = np.asarray(out.imarr(), dtype=float)  # 注意：imarr 是方法，imvec 才是属性
    im = ax.imshow(imarr, origin="lower", cmap="afmhot", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Brightness (Jy/pix)")
    ax.set_title(f"Static RML  npix={args.npix}  fov={args.fov_uas}uas")
    png = os.path.join(args.outdir, f"{args.tag}.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    print("saved png:", png)

    # 记录 chi2
    try:
        print("chi2_vis (recomputed):", obs.chisq(out))
    except Exception as e:
        print("chi2 recompute unavailable:", e)


if __name__ == "__main__":
    main()
