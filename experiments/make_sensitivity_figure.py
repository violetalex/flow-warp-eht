"""生成检测灵敏度图（A1 结果，回应 R2#1/主编）。

读取 outputs/detection_sens/results.json，画「恢复 Ω vs 注入 dtheta」，按对比度 asym
着色；标注静止噪声底（dtheta=0）与真实 M87* 的 0.57°/帧。
用法（WSL，eht 环境）：
    python experiments/make_sensitivity_figure.py --results outputs/detection_sens/results.json --out outputs/stage4/fig6_detection_sensitivity.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/detection_sens/results.json")
    ap.add_argument("--out", default="outputs/stage4/fig6_detection_sensitivity.png")
    ap.add_argument("--m87_omega", type=float, default=0.57,
                    help="真实 M87* 拟合的 Ω（度/帧），标注为参照线")
    args = ap.parse_args()

    with open(args.results) as f:
        d = json.load(f)
    res = d["results"]
    asyms = sorted(set(r["asym"] for r in res))
    dthetas = sorted(set(r["dtheta"] for r in res))

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(len(asyms) - 1, 1)) for i in range(len(asyms))]

    # 静止噪声底（dtheta=0 的恢复 Ω）
    noise = [next(r["recovered_omega_deg"] for r in res
                  if r["asym"] == a and r["dtheta"] == 0.0) for a in asyms]
    noise_med = float(np.median(noise))
    ax.axhline(noise_med, ls="--", color="0.5", lw=1,
               label="stationary noise floor %.2f°/frame" % noise_med)

    for a, c in zip(asyms, colors):
        xs, ys = [], []
        for dt in dthetas:
            r = next(r for r in res if r["asym"] == a and r["dtheta"] == dt)
            xs.append(r["dtheta"])
            ys.append(r["recovered_omega_deg"])
        ax.plot(xs, ys, "o-", color=c, label="asym=%.1f" % a)

    ax.axhline(args.m87_omega, ls=":", color="red", lw=1.2,
               label="M87* fitted %.2f°/frame" % args.m87_omega)
    ax.set_xlabel("injected rotation rate (deg/frame)")
    ax.set_ylabel("recovered $\\Omega$ (deg/frame)")
    ax.set_title("Rotation detection sensitivity (ring prior, full joint)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print("saved ->", args.out)
    print("noise floor (median of dtheta=0) = %.3f deg/frame" % noise_med)
    for a in asyms:
        r30 = next(r for r in res if r["asym"] == a and r["dtheta"] == 30.0)
        print("  asym=%.1f  dtheta=30 -> recovered %.3f (%.1f%% of injected)"
              % (a, r30["recovered_omega_deg"],
                 100.0 * r30["recovered_omega_deg"] / 30.0))


if __name__ == "__main__":
    main()
