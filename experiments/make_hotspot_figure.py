"""平移热点实验图：真值/A(静态)/B(R_dt)/C(Flow-Warp) 并排 + 质心轨迹 + 流场。

结论（据实）：R_dt 时间 L2 平滑会把移动热点拉回中心（质心 x 位移近乎冻结），
Flow-Warp（joint）显式光流能恢复速度场；静态 RML(flat 先验)逐帧定位正确但无速度。

产出（outputs/stage2_hotspot/）：
  fig_hotspot_frames.png     真值/A/B/C-anchor/C-joint 并排（f0/f3/f7）
  fig_hotspot_trajectory.png 质心 x/y 偏移 vs 帧（truth/A/B/C-joint）
  fig_hotspot_flow.png       恢复流场（C-joint）vs 真值常数流

用法（WSL，eht 环境）：
    python experiments/make_hotspot_figure.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CMAP = "inferno"
FOV = 160.0
OUT = "outputs/stage2_hotspot"


def _norm(a):
    a = np.asarray(a, dtype=float)
    a = np.maximum(a, 0.0)
    s = a.sum(axis=(-2, -1), keepdims=True)
    s = np.where(s <= 0, 1.0, s)
    return a / s


def _imshow(ax, arr, title=None):
    arr = np.maximum(np.asarray(arr, dtype=float), 0)
    vmax = arr.max()
    vmin = max(arr[arr > 0].min() if (arr > 0).any() else 0, vmax * 1e-4)
    ax.imshow(arr, cmap=CMAP, origin="lower",
              norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax),
              extent=[-FOV / 2, FOV / 2, -FOV / 2, FOV / 2])
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def _centroid_offset(a):
    H, W = a.shape
    y, x = np.mgrid[0:H, 0:W]
    a = np.maximum(a, 0.0)
    s = a.sum()
    if s <= 0:
        return np.nan, np.nan
    cc = (W - 1) / 2
    return (a * x).sum() / s - cc, (a * y).sum() / s - cc


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load("data/synthetic_hotspot/truth.npz")
    truth = z["truth"]
    flow_true = z["flow_true"]
    T = truth.shape[0]
    dx_true, dy_true = float(z["dx_px"]), float(z["dy_px"])

    rows = [("truth", truth)]
    for label, fn in [("A static", "recon_A.npy"),
                      ("B R_dt", "recon_B.npy"),
                      ("C Flow-Warp(anchor)", "recon_C.npy"),
                      ("C Flow-Warp(joint)", "recon_C_joint.npy")]:
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            rows.append((label, np.load(p)))

    frames = [0, 3, 7]
    fig, axes = plt.subplots(len(rows), len(frames),
                             figsize=(len(frames) * 2.2, len(rows) * 2.2))
    for i, (label, arr) in enumerate(rows):
        arr_n = _norm(arr)
        for j, t in enumerate(frames):
            _imshow(axes[i, j], arr_n[t])
            if j == 0:
                axes[i, j].set_ylabel(label, fontsize=9)
    for j, t in enumerate(frames):
        axes[0, j].set_title("frame %d" % t, fontsize=9)
    fig.suptitle("Translating hotspot: R_dt smears, Flow-Warp tracks", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, "fig_hotspot_frames.png"), dpi=150)
    print("saved fig_hotspot_frames.png")

    # 质心轨迹
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, (ax, name) in enumerate(zip(axes, ["x (East)", "y (North)"])):
        ax.plot(range(T), [dx_true * t for t in range(T)], "k--",
                label="truth", linewidth=1.5)
        for label, arr in rows[1:]:
            arr_n = _norm(arr)
            offs = [_centroid_offset(arr_n[t])[k] for t in range(T)]
            ax.plot(range(T), offs, "o-", markersize=3, label=label)
        ax.set_xlabel("frame index")
        ax.set_ylabel("%s offset (px)" % name)
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.legend(fontsize=7)
    fig.suptitle("Centroid trajectory (R_dt freezes the moving spot)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT, "fig_hotspot_trajectory.png"), dpi=150)
    print("saved fig_hotspot_trajectory.png")

    # 流场：C-joint 恢复 vs 真值常数流
    fj = os.path.join(OUT, "flow_C_joint.npy")
    if os.path.exists(fj):
        flow = np.load(fj)  # (T-1, H, W, 2)
        H, W = truth.shape[1], truth.shape[2]
        t = min(3, flow.shape[0] - 1)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for ax, fl, tt in [(axes[0], flow_true[t], "truth flow"),
                           (axes[1], flow[t], "Flow-Warp(joint) flow")]:
            ax.imshow(np.asarray(truth[t], dtype=float), cmap="gray_r",
                      origin="lower", alpha=0.5,
                      extent=[-FOV / 2, FOV / 2, -FOV / 2, FOV / 2])
            yy, xx = np.mgrid[0:H:4, 0:W:4]
            xs = (xx - (W - 1) / 2) * FOV / W
            ys = (yy - (H - 1) / 2) * FOV / H
            fx = fl[::4, ::4, 0]
            fy = fl[::4, ::4, 1]
            ax.quiver(xs, ys, fx, fy, color="cyan", scale=40, width=0.004)
            ax.set_xlim(-FOV / 2, FOV / 2)
            ax.set_ylim(-FOV / 2, FOV / 2)
            ax.set_title(tt, fontsize=9)
        fig.suptitle("Recovered optical flow vs truth (frame %d)" % t)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(OUT, "fig_hotspot_flow.png"), dpi=150)
        print("saved fig_hotspot_flow.png")


if __name__ == "__main__":
    main()
