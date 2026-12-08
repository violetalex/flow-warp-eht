"""方法 C（Flow-Warp）单独跑：加载已算好的静态 RML 锚点（recon_A.npy），做 Flow-Warp 精修。

用法（WSL 内，eht 环境；需先跑 stage2_ablation --methods A 产出 recon_A.npy）：
    python experiments/run_C_from_anchors.py \
        --anchors outputs/stage2/recon_A.npy \
        --truth data/synthetic/truth.npz \
        --lam_w 1.0 --lam_s 0.1 --outdir outputs/stage2
"""
import argparse
import os
import sys as _sys

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)

from src.flow.alt_opt import flow_warp_refine
from src.flow.warp import brightness_mask
from src.metrics.metrics import epe, rmse, ssim


def norm_unit_flux(arr):
    arr = np.asarray(arr, dtype=float)
    arr = np.maximum(arr, 0.0)
    s = arr.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return arr / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True, help="recon_A.npy（静态 RML 锚点）")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--lam_w", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.1)
    ap.add_argument("--n_outer", type=int, default=3)
    ap.add_argument("--n_inner_img", type=int, default=100)
    ap.add_argument("--n_inner_flow", type=int, default=100)
    ap.add_argument("--outdir", default="outputs/stage2")
    args = ap.parse_args()

    anchors = np.load(args.anchors)  # (T,H,W)，已归一化
    T = anchors.shape[0]

    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    truth_norm = norm_unit_flux(truth)

    # 掩码：数据派生（锚点），非真值
    mask = brightness_mask(anchors[0], thresh_frac=0.01)

    ref_imgs, ref_flow = flow_warp_refine(
        [anchors[t] for t in range(T)], lam_w=args.lam_w, lam_s=args.lam_s,
        n_outer=args.n_outer, n_inner_img=args.n_inner_img,
        n_inner_flow=args.n_inner_flow, lr_img=0.05, lr_flow=0.05,
        mask=mask, verbose=True)

    ref_imgs = norm_unit_flux(ref_imgs)
    met = {"rmse": rmse(ref_imgs, truth_norm),
           "ssim": ssim(ref_imgs, truth_norm),
           "epe": epe(ref_flow, flow_true)}
    print("method=C  " + "  ".join("%s=%.4f" % (k, v) for k, v in met.items()))

    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "recon_C.npy"), ref_imgs)
    np.save(os.path.join(args.outdir, "flow_C.npy"), ref_flow)
    print("saved recon_C.npy + flow_C.npy -> %s" % args.outdir)


if __name__ == "__main__":
    main()
