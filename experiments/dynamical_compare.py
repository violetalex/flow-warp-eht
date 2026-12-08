"""阶段3 动态成像对比 + 物理一致性（真实 M87* 数据）。

物理预期：M87* 在 2h 窗口内基本静止（吸积流/光子环时标 ~天-周），故：
- 各方法 6 帧应稳定（逐帧通量恒定、帧间差异小）。
- 流场幅度应 ≈0（不应出现虚假大位移）。
- 数据保真 χ²（闭合量）应合理。

对比 A=静态逐帧｜B=R_dt(L2)｜B2=R_flow(原生)｜C=Flow-Warp。

用法（WSL，eht 环境）：
    python experiments/dynamical_compare.py --outdir outputs/stage3
"""
import argparse
import glob
import json
import os

import numpy as np


def load_fits_arr(fits):
    from astropy.io import fits as pf
    with pf.open(fits) as h:
        return np.asarray(h[0].data, dtype=float)


def load_frames(pattern):
    files = sorted(glob.glob(pattern))
    return [load_fits_arr(f) for f in files]


def frame_stats(frames):
    """返回每帧通量 + 帧间 RMS + 帧间 SSIM(粗)。frames: list[(H,W)]。"""
    arr = np.stack(frames)
    flux = arr.sum(axis=(-2, -1))
    # 帧间差异（通量归一化后，对齐静态结构）
    fn = arr / arr.sum(axis=(-2, -1), keepdims=True)
    diff = np.sqrt(((fn[1:] - fn[:-1]) ** 2).mean(axis=(-2, -1)))
    return {
        "flux_per_frame": flux.tolist(),
        "flux_std_frac": float(flux.std() / flux.mean()),
        "frame_rms": float(diff.mean()),
        "frame_rms_max": float(diff.max()),
    }


def flow_mag(flow):
    """流场幅度（px）。flow:(T-1,H,W,2)。"""
    v = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return {"mean_px": float(v.mean()), "max_px": float(v.max()), "p99_px": float(np.percentile(v, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="outputs/stage3")
    ap.add_argument("--fov_uas", type=float, default=128.0)
    args = ap.parse_args()

    d = args.outdir
    dpix = args.fov_uas / 64.0  # 64px 动态成像

    results = {}

    # A: 静态逐帧（Flow-Warp 热启动缓存，环形先验）
    a_path = os.path.join(d, "init_static_C_real_ring_r21.0_s10.0.npy")
    if os.path.exists(a_path):
        A = list(np.load(a_path))
        results["A_static"] = frame_stats(A)

    # B: R_dt（环形先验）
    b_frames = load_frames(os.path.join(d, "movie_dt_ring", "dt_ring_frame*.fits"))
    if b_frames:
        results["B_Rdt"] = frame_stats(b_frames)

    # B2: R_flow（环形先验）
    b2_frames = load_frames(os.path.join(d, "movie_flow_ring", "flow_ring_frame*.fits"))
    if b2_frames:
        results["B2_Rflow"] = frame_stats(b2_frames)
        b2_flow = os.path.join(d, "movie_flow_ring", "flow_ring_flow.npy")
        if os.path.exists(b2_flow):
            results["B2_Rflow"]["flow"] = flow_mag(np.load(b2_flow))

    # C: Flow-Warp（环形先验）
    c_frames = load_frames(os.path.join(d, "C_real_ring_frame*.fits"))
    if c_frames:
        results["C_FlowWarp"] = frame_stats(c_frames)
        c_flow = os.path.join(d, "flow_C_real_ring.npy")
        if os.path.exists(c_flow):
            results["C_FlowWarp"]["flow"] = flow_mag(np.load(c_flow))

    print("=== dynamical physical consistency (M87* ~static over 2h) ===")
    print("(flow magnitude unit: pixel = %.2f uas)" % dpix)
    for k, v in results.items():
        print("\n%s:" % k)
        print("  flux per frame: %s" % np.round(v["flux_per_frame"], 3).tolist())
        print("  flux std/mean  = %.4f  (expect ~0, static)" % v["flux_std_frac"])
        print("  frame-to-frame RMS = %.4f (flux-normed)" % v["frame_rms"])
        if "flow" in v:
            f = v["flow"]
            print("  flow mean=%.3f px=%.2f uas  p99=%.3f px  max=%.3f px (expect ~0)" %
                  (f["mean_px"], f["mean_px"] * dpix, f["p99_px"], f["max_px"]))

    out = os.path.join(d, "dynamical_compare.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
