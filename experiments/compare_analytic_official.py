"""解析流场正则 vs 自由流场 的真实 M87* 重建，与官方 EHT 2017 解对比。

官方 EHT 2017 M87*（ApJL 875, L1-L6, 2019）：
- 环直径 42±3 μas（光子环外径） -> 半径 ~21 μas
- 亮新月在南侧（PA ~180°，图像下方亮）
- 阴影：环内中心暗
- 紧致通量 ~0.6 Jy（核，不含喷流）

用法（WSL，eht 环境；跑完 run_C_real.py 后）：
    python experiments/compare_analytic_official.py \
        --free outputs/stage3/recon_C_real_ring.npy \
        --analytic outputs/stage3/recon_C_real_ring_rot.npy \
        --fov_uas 128
"""
import argparse
import os
import sys as _sys

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_sys.path.insert(0, _ROOT)

from experiments.physical_check import measure  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", required=True, help="自由流场 recon .npy（基线）")
    ap.add_argument("--analytic", required=True, help="解析旋转流场 recon .npy")
    ap.add_argument("--fov_uas", type=float, required=True)
    args = ap.parse_args()

    free = np.load(args.free)
    ana = np.load(args.analytic)
    T = free.shape[0]
    print("frames=%d, fov=%.0f uas\n" % (T, args.fov_uas))

    print("[official targets] ring diameter 42+-3 uas (radius ~21), "
          "crescent south PA~180, shadow (center dark), flux ~0.6 Jy\n")

    # 时间平均图像（M87* 2h 静止，平均提高 SNR）
    mf = measure(free.mean(axis=0), args.fov_uas)
    ma = measure(ana.mean(axis=0), args.fov_uas)

    def row(name, m):
        return ("%-18s flux=%5.3f Jy  diam=%5.1f uas  contrast=%5.2f  "
                "shadow=%s  PA=%3.0f deg  centroid=(%+.1f,%+.1f) uas" %
                (name, m["flux_Jy"], m["ring_diameter_uas"],
                 m["contrast_ring_center"], m["has_shadow"],
                 m["crescent_PA_deg"], m["centroid_offset_uas"][0],
                 m["centroid_offset_uas"][1]))

    print("时间平均图像：")
    print(row("free", mf))
    print(row("analytic_rot", ma))
    print()

    # 逐帧通量涨落（物理预期：2h 静止 -> 涨落 <1%）
    ff = free.sum(axis=(-2, -1))
    fa = ana.sum(axis=(-2, -1))
    print("逐帧通量 free   : %s (std/mean=%.4f)" %
          (" ".join("%.3f" % v for v in ff), ff.std() / ff.mean()))
    print("逐帧通量 analytic: %s (std/mean=%.4f)" %
          (" ".join("%.3f" % v for v in fa), fa.std() / fa.mean()))

    # 帧间 RMS（物理预期：~0）
    print("\n帧间 RMS free   = %.5f (mean), %.5f (max)" %
          (np.sqrt(((free[1:] - free[:-1]) ** 2).mean()),
           np.sqrt(((free[1:] - free[:-1]) ** 2).max())))
    print("帧间 RMS analytic= %.5f (mean), %.5f (max)" %
          (np.sqrt(((ana[1:] - ana[:-1]) ** 2).mean()),
           np.sqrt(((ana[1:] - ana[:-1]) ** 2).max())))


if __name__ == "__main__":
    main()
