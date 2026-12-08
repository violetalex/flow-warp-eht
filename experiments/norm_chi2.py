"""阶段4 归一化 χ²（真实 M87*，闭合量口径）：四方法数据保真一致对比。

对 A/B/B2/C 的最终 6 帧，用同一闭合量数据项（amp/cphase/logcamp）算每帧
归一化 χ²（ehtim imager_utils.chisq，每数据点归一），再跨帧平均。
与静态 RESULTS_static.md 的 chi2_amp/cphase/logcamp 同口径。

用法（WSL，eht 环境）：
    python experiments/norm_chi2.py --outdir outputs/stage4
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

from ehtim.imaging import imager_utils as iu  # noqa: E402


def load_fixed(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    for attr, val in [("ra", eh.imaging.RA_M87), ("dec", eh.imaging.DEC_M87),
                      ("rf", eh.imaging.RF_DEFAULT), ("source", "M87")]:
        if getattr(obs, attr, None) is None:
            setattr(obs, attr, val)
    return obs


def load_frames_arr(paths):
    """用 ehtim 自带加载器还原 imvec（astropy 直接读会垂直翻转，χ² 会错）。"""
    arrs = []
    for p in paths:
        arrs.append(np.asarray(eh.image.load_fits(p).imarr(), dtype=float))
    return np.stack(arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed_sc/manifest.json")
    ap.add_argument("--snapdir", default="data/processed_sc")
    ap.add_argument("--outdir", default="outputs/stage4")
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)
    snaps = man["snaps"]
    obs_list = [load_fixed(os.path.join(args.snapdir, s["file"])) for s in snaps]
    for o in obs_list:
        o.add_scans()
    T = len(obs_list)

    # 先验（与动态成像一致：64²/128μas，环形先验 r0=21μas/σ=10μas，自校后通量 0.58Jy）。
    # 注意：chisqdata 只用 prior 的几何（psize/npix）建 FT 矩阵，先验值不影响 χ²。
    fov = 128.0 * eh.RADPERUAS
    prior = eh.image.make_square(obs_list[0], 64, fov)
    prior = prior.add_ring_m1(0.58, 0.0, 21.0 * eh.RADPERUAS, 0.0,
                              10.0 * eh.RADPERUAS)

    methods = {
        "A_static": ("npy", "outputs/stage3/init_static_C_real_ring_r21.0_s10.0.npy"),
        "B_Rdt": ("fits", "outputs/stage3/movie_dt_ring/dt_ring_frame%02d.fits"),
        "B2_Rflow": ("fits", "outputs/stage3/movie_flow_ring/flow_ring_frame%02d.fits"),
        "C_FlowWarp": ("fits", "outputs/stage3/C_real_ring_frame%02d.fits"),
        "C_FlowWarp_rot": ("fits", "outputs/stage3/C_real_ring_rot_frame%02d.fits"),
    }

    results = {}
    print("=== normalized closure chi2 (per data point, mean over %d frames) ===" % T)
    for name, (kind, path) in methods.items():
        if kind == "npy":
            frames = np.load(path)
        else:
            frames = load_frames_arr([path % i for i in range(T)])
        chi = {"amp": [], "cphase": [], "logcamp": []}
        for t in range(T):
            imvec = frames[t].ravel()
            for dt in ["amp", "cphase", "logcamp"]:
                data, sigma, A0 = iu.chisqdata(obs_list[t], prior, [], dt,
                                               pol='I', ttype='direct')
                chi[dt].append(float(iu.chisq(imvec, A0, data, sigma, dt,
                                              ttype='direct')))
        mean = {dt: float(np.mean(chi[dt])) for dt in chi}
        results[name] = mean
        print("%-12s  chi2_amp=%.2f  chi2_cphase=%.2f  chi2_logcamp=%.2f  (total=%.2f)" %
              (name, mean["amp"], mean["cphase"], mean["logcamp"],
               mean["amp"] + mean["cphase"] + mean["logcamp"]))

    out = os.path.join(args.outdir, "norm_chi2.json")
    os.makedirs(args.outdir, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
