"""阶段3 物理一致性诊断：测量静态/动态 M87* 图像物理量，与官方 EHT 2017 结果对比。

官方 EHT 2017 M87* 结果（ApJL 875, L1-L6, 2019）：
- 环直径：42 ± 3 μas（光子环外径）
- 亮新月（crescent）：南侧（PA ~ 180°，即图像下方亮）
- 阴影：环内暗区（中心比环暗 ~10×）
- 紧致通量：~0.6 Jy（核，不含喷流）

测量：
1. 总通量 Σ I（Jy）
2. 径向峰值 → 环半径/直径（μas），阴影对比度 = 环峰/中心
3. 亮新月方向 PA（N=0, E=+90）

用法（WSL，eht 环境）：
    python experiments/physical_check.py --fits outputs/stage3/static_selfcal.fits --fov_uas 128
"""
import argparse
import json
import os

import numpy as np


def load_imarr(fits):
    from astropy.io import fits as pf
    with pf.open(fits) as h:
        return np.asarray(h[0].data, dtype=float)


def measure(img, fov_uas):
    """返回物理量 dict。img: (H,W) Jy/pix。"""
    img = np.asarray(img, dtype=float)
    npix = img.shape[0]
    dpix = fov_uas / npix
    cc = (npix - 1) / 2.0  # 几何中心（FITS 中心）

    # 通量
    flux = float(img.sum())

    # 通量加权质心（发射区，阈值 30% 峰值，避免背景/喷流拉偏）
    thr = img.max() * 0.3
    m = img >= thr
    if m.sum() < 5:
        m = img >= img.max() * 0.1
    yy, xx = np.mgrid[0:npix, 0:npix]
    s = img[m].sum()
    cy = float((yy[m] * img[m]).sum() / s)
    cx = float((xx[m] * img[m]).sum() / s)

    # 径向剖面（以几何中心为心，因为环应近中心；rmax 限 FOV/2 内，排除角）
    r = np.sqrt((xx - cc) ** 2 + (yy - cc) ** 2)
    rmax = npix / 2.0
    bins = np.arange(0, rmax, 1.0)
    prof, _ = np.histogram(r, bins=bins, weights=img)
    cnt, _ = np.histogram(r, bins=bins)
    prof = prof / np.maximum(cnt, 1)
    rc = 0.5 * (bins[:-1] + bins[1:])
    rpk_px = rc[np.argmax(prof)]
    center = img[int(round(cc)), int(round(cc))]
    ring_pk = prof.max()
    contrast = ring_pk / max(center, 1e-12)

    # 阴影判断：中心是否比环明显暗
    has_shadow = center < ring_pk * 0.8

    # 亮新月方向（环带 r in [rpk-3, rpk+3] px 的方位角亮度加权）
    ang = np.arctan2(yy - cc, xx - cc)
    band = (r >= max(0.0, rpk_px - 3)) & (r <= rpk_px + 3)
    if band.sum() < 10:
        band = (r >= max(0.0, rpk_px - 5)) & (r <= rpk_px + 5)
    ap, _ = np.histogram(ang[band], bins=np.linspace(-np.pi, np.pi, 37), weights=img[band])
    ac, _ = np.histogram(ang[band], bins=np.linspace(-np.pi, np.pi, 37))
    ap = ap / np.maximum(ac, 1)
    angc = np.linspace(-np.pi, np.pi, 36)
    pa = (90 - np.degrees(angc[np.argmax(ap)]) + 360) % 360

    return {
        "flux_Jy": flux,
        "ring_radius_uas": rpk_px * dpix,
        "ring_diameter_uas": 2 * rpk_px * dpix,
        "contrast_ring_center": contrast,
        "has_shadow": bool(has_shadow),
        "crescent_PA_deg": pa,
        "centroid_offset_uas": [float((cx - cc) * dpix), float((cy - cc) * dpix)],
        "peak_value": float(ring_pk),
        "center_value": float(center),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--fov_uas", type=float, required=True)
    args = ap.parse_args()

    img = load_imarr(args.fits)
    res = measure(img, args.fov_uas)

    print("image %dx%d, fov=%.0f uas, %.3f uas/px" %
          (img.shape[0], img.shape[1], args.fov_uas, args.fov_uas / img.shape[0]))
    print("\n[official targets] ring diameter 42+-3 uas, crescent south (PA~180), "
          "shadow (center dark), compact flux ~0.6 Jy\n")
    print("[1] total flux       = %.3f Jy" % res["flux_Jy"])
    print("[2] ring diameter    = %.1f uas (official 42+-3 uas)" % res["ring_diameter_uas"])
    print("[3] shadow contrast  = %.2f (ring peak %.4f / center %.4f); has_shadow=%s" %
          (res["contrast_ring_center"], res["peak_value"], res["center_value"], res["has_shadow"]))
    print("[4] crescent PA      = %.0f deg (N=0,E=+90; official ~180 deg = south)" %
          res["crescent_PA_deg"])
    print("[5] centroid offset  = (%.1f, %.1f) uas" % tuple(res["centroid_offset_uas"]))

    out = os.path.splitext(args.fits)[0] + "_phys.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
