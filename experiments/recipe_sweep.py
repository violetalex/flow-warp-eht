"""阶段3 静态 M87* 配方扫描：找到能解析 42uas 环+阴影的 fiducial 配方。

已知（eht-imaging 文献）：fiducial = 64px/128uas FOV、prior FWHM=40uas、zbl=0.6Jy、
reg (simple/tv/tv2/flux)=(100,1,1,1e4)、data (amp/cphase/logcamp)=(0.2,1,1)。
但 ehtim 1.3.2 的 tv 项有 0/0 NaN bug（须用 tv2），且本数据短基线含喷流（~1.1Jy），
zbl=0.6 会触发 "flux < 80% max vis" 并推高 chi2_amp。故扫描 flux / prior_fwhm / tv2_w。

对每配方测量：环半径（径向峰值）、阴影对比度（环峰/中心）、亮侧 PA。
"""
import argparse
import os

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False
import ehtim as eh  # noqa: E402
import sys as _sys

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, os.path.join(_ROOT, "src"))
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


def measure(img, fov_uas):
    """返回 dict：ring_radius_uas, contrast, crescent_PA, flux_Jy。"""
    img = np.asarray(img, dtype=float)
    npix = img.shape[0]
    dpix = fov_uas / npix
    cy, cx = np.unravel_index(np.argmax(img), img.shape)  # 注意 row=y, col=x
    # 以峰值像素为参考，扫描径向剖面（从图像几何中心，因环应近中心）
    cc = npix / 2.0
    yy, xx = np.mgrid[0:npix, 0:npix]
    r = np.sqrt((xx - cc) ** 2 + (yy - cc) ** 2)
    bins = np.arange(0, npix / 2, 1.0)
    prof, _ = np.histogram(r, bins=bins, weights=img)
    cnt, _ = np.histogram(r, bins=bins)
    prof = prof / np.maximum(cnt, 1)
    rc = 0.5 * (bins[:-1] + bins[1:])
    rpk_px = rc[np.argmax(prof)]
    center = img[int(cc), int(cc)]
    ring_pk = prof.max()
    contrast = ring_pk / max(center, 1e-12)
    # 亮侧 PA：在环带 r in [rpk-3, rpk+3] px
    ang = np.arctan2(yy - cc, xx - cc)
    band = (r >= rpk_px - 3) & (r <= rpk_px + 3)
    if band.sum() < 10:
        band = (r >= max(0, rpk_px - 5)) & (r <= rpk_px + 5)
    ap, _ = np.histogram(ang[band], bins=np.linspace(-np.pi, np.pi, 37), weights=img[band])
    ac, _ = np.histogram(ang[band], bins=np.linspace(-np.pi, np.pi, 37))
    ap = ap / np.maximum(ac, 1)
    angc = np.linspace(-np.pi, np.pi, 36)
    pa = (90 - np.degrees(angc[np.argmax(ap)]) + 360) % 360
    return {"ring_radius_uas": rpk_px * dpix, "ring_diameter_uas": 2 * rpk_px * dpix,
            "contrast": contrast, "crescent_PA": pa, "flux_Jy": img.sum(),
            "peak_offset_uas": np.sqrt((cx - cc) ** 2 + (cy - cc) ** 2) * dpix}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvfits", required=True)
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=128.0)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--outdir", default="outputs/stage3")
    args = ap.parse_args()

    obs = load_fixed(args.uvfits)
    obs.add_scans()
    fov = args.fov_uas * eh.RADPERUAS

    recipes = [
        dict(name="flux1.12_fwhm40", flux=1.12, prior_fwhm=40.0, tv2_w=1.0, flux_w=1e4),
        dict(name="flux1.12_fwhm30", flux=1.12, prior_fwhm=30.0, tv2_w=1.0, flux_w=1e4),
        dict(name="flux1.12_fwhm50", flux=1.12, prior_fwhm=50.0, tv2_w=1.0, flux_w=1e4),
        dict(name="flux1.12_fwhm40_flux1e3", flux=1.12, prior_fwhm=40.0, tv2_w=1.0, flux_w=1e3),
        dict(name="flux1.12_fwhm40_tv2_5", flux=1.12, prior_fwhm=40.0, tv2_w=5.0, flux_w=1e4),
    ]

    results = []
    for rc in recipes:
        prior = eh.image.make_square(obs, args.npix, fov)
        prior = prior.add_gauss(rc["flux"], (rc["prior_fwhm"], rc["prior_fwhm"], 0))
        imager = eh.imager.Imager(
            obs, prior, prior_im=prior, flux=rc["flux"],
            data_term={"amp": 0.2, "cphase": 1.0, "logcamp": 1.0},
            reg_term={"simple": 100.0, "tv2": rc["tv2_w"], "flux": rc["flux_w"]},
            maxit=args.maxit, stop=1e-8)
        print("\n===== recipe %s =====" % rc["name"], flush=True)
        try:
            out = imager.make_image_I(niter=1)
            m = measure(np.asarray(out.imarr()), args.fov_uas)
            m["name"] = rc["name"]
            m.update(rc)
            results.append(m)
            print("  ring_diameter=%.1f uas  contrast=%.2f  crescent_PA=%.0f  flux=%.2f Jy" %
                  (m["ring_diameter_uas"], m["contrast"], m["crescent_PA"], m["flux_Jy"]))
        except Exception as e:
            print("  FAILED:", repr(e)[:200])
            results.append({"name": rc["name"], "error": str(e)[:200]})

    os.makedirs(args.outdir, exist_ok=True)
    import json
    with open(os.path.join(args.outdir, "recipe_sweep.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved -> %s/recipe_sweep.json" % args.outdir)


if __name__ == "__main__":
    main()
