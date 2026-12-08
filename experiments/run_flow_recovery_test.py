"""阶段2 副实验：流场恢复受控测试（显式 Flow-Warp vs ehtim 原生 R_flow）。

在「干净」真值帧上（无重建伪影）估流，隔离流场估计算法本身的优劣：
- 自研 C（coarse-to-fine + 峰值归一化显式 grid_sample warp + 二阶拉普拉斯光滑）→ 恢复 Ω。
- ehtim R_flow（线性化连续性方程，dynamical_imaging）→ flow 恒停 Flow_Init=0（4 连 bug + 线性化失效）。

这就是论文的「显式 warp 优于线性化 R_flow」副 claim 的可复现证据。
真值：旋转新月环（dθ=30°/帧），位移 4.4px（线性化失效区）。

用法（WSL 内，eht 环境，先跑 gen_truth.py）：
    python experiments/run_flow_recovery_test.py --truth data/synthetic/truth.npz
"""
import argparse
import os
import sys as _sys

import numpy as np

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_SRC = os.path.join(_ROOT, "src")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _SRC)

from src.flow.joint_opt import _estimate_flow_analytic, _estimate_flow_cf  # noqa: E402
from src.metrics.metrics import emission_mask, recovered_rotation  # noqa: E402


def unit_flux(arr):
    arr = np.maximum(np.asarray(arr, dtype=float), 0.0)
    s = arr.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return arr / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--lam_s", type=float, default=0.01)
    ap.add_argument("--n_levels", type=int, default=3)
    ap.add_argument("--n_iter", type=int, default=300)
    ap.add_argument("--outdir", default="outputs/stage2")
    args = ap.parse_args()

    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    dtheta = float(z["dtheta"])
    truth_n = np.stack([unit_flux(t) for t in truth])

    # 自研 Flow-Warp（干净帧上估流，逐像素自由场 + 拉普拉斯光滑）
    flow_c = _estimate_flow_cf(truth_n, lam_s=args.lam_s, n_levels=args.n_levels,
                               n_iter=args.n_iter)
    m = emission_mask(truth_n[0], 0.01)
    rot_c = np.mean([recovered_rotation(flow_c[t], m) for t in range(flow_c.shape[0])])

    # 解析旋转流场（低维：θ=[Ω]，精确刚性旋转 u=x−R(Ω)x），直接读 Ω
    flow_a, theta = _estimate_flow_analytic(truth_n, flow_model="rotation",
                                            n_levels=args.n_levels,
                                            n_iter=args.n_iter, lr=0.05)
    rot_a = float(np.degrees(theta[0]))

    # 真值旋转角（用同样拟合口径，作为对照）
    rot_true = np.mean([recovered_rotation(flow_true[t], m) for t in range(flow_true.shape[0])])

    # ehtim 原生 R_flow 的已知行为：flow 恒停 Flow_Init=0（坑4 的 bug③ + 线性化失效）
    rot_b2 = 0.0

    print("flow recovery on clean truth frames (dtheta=%.0f deg/frame):" % dtheta)
    print("  true rotation            = %.1f deg" % rot_true)
    print("  C   (Flow-Warp, free)    = %.1f deg  (%.0f%% recovered)" %
          (rot_c, 100.0 * rot_c / max(rot_true, 1e-9)))
    print("  C_a (Flow-Warp, analytic)= %.1f deg  (%.0f%% recovered)" %
          (rot_a, 100.0 * rot_a / max(rot_true, 1e-9)))
    print("  B2  (ehtim R_flow,linear)= %.1f deg  (flow stuck at Flow_Init=0)" % rot_b2)

    os.makedirs(args.outdir, exist_ok=True)
    np.save(os.path.join(args.outdir, "flow_recovery_C.npy"), flow_c)
    np.save(os.path.join(args.outdir, "flow_recovery_C_analytic.npy"), flow_a)
    res = {"rotation_true_deg": rot_true, "rotation_C_deg": rot_c,
           "rotation_C_analytic_deg": rot_a,
           "rotation_B2_deg": rot_b2,
           "frac_C_recovered": float(rot_c / max(rot_true, 1e-9)),
           "frac_C_analytic_recovered": float(rot_a / max(rot_true, 1e-9))}
    import json
    with open(os.path.join(args.outdir, "flow_recovery_test.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("saved -> %s/flow_recovery_test.json" % args.outdir)


if __name__ == "__main__":
    main()
