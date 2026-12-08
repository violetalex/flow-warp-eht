"""A2：有限位移 warp vs 线性化光流 对照（回应 R2#3 / R1#9），含小位移控制。

在**同一组干净真值帧**（无 VLBI 仿真、无重建伪影）上对比两种流场估计：
  (a) 线性化亮度守恒（Horn–Schunck 型）：I_t + ∇I·v = 0，刚性旋转 v=Ω(−y,x)，
      最小二乘解 Ω = −Σ I_t·(x I_y − y I_x) / Σ (x I_y − y I_x)²。
  (b) 本方法有限位移 warp：精确 grid_sample 反向 warp + 刚性旋转解析（复用
      joint_opt._estimate_flow_analytic）。
扫 dtheta ∈ {小(2°/5°，亚像素/近像素位移) → 大(15°/30°，>径向特征尺度)}：
预期小位移两者一致（有限 warp 退化到线性化），大位移线性化失效、有限 warp 仍恢复。

关键：这里 (a) 是**正确的**线性化实现，与 ehtim 原生 R_flow 的四个源码 bug 无关，
因此把「有限 warp 优于线性化」与「ehtim R_flow 有 bug」彻底解耦（回应 R1#9 的质疑）。

用法（WSL，eht 环境）：
    python experiments/linearized_comparison.py
"""
import os
import sys as _sys

import numpy as np
import torch

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, os.path.join(_ROOT, "src"))

from src.sim.gen_truth import make_crescent
from src.flow.joint_opt import _estimate_flow_analytic


def linearized_rotation_deg(frames):
    """线性化亮度守恒 + 刚性旋转解析的最小二乘解 Ω（度/帧）。

    v = Ω·(−y, x)（逆时针旋转，标准 x 右 y 上坐标），I_t = I_{t+1} − I_t 为帧间差分。
    返回对所有相邻帧对平均的 Ω（度）。
    """
    T, H, W = frames.shape
    gy, gx = np.gradient(frames, axis=(1, 2))  # 每帧梯度 (T,H,W)
    y, x = np.mgrid[0:H, 0:W]
    xc = x - (W - 1) / 2.0
    yc = y - (H - 1) / 2.0
    It = frames[1:] - frames[:-1]             # (T-1,H,W)
    Ix = gx[:-1]
    Iy = gy[:-1]
    denom = xc[None] * Iy - yc[None] * Ix     # ∂I/∂Ω
    num = It * denom
    om = -np.sum(num) / (np.sum(denom ** 2) + 1e-30)
    return float(np.degrees(om))


def finite_warp_rotation_deg(frames, n_levels=3, n_iter=900):
    """有限位移 warp + 刚性旋转解析（本方法），返回 Ω（度/帧）。"""
    _, theta = _estimate_flow_analytic(frames, flow_model="rotation",
                                       n_levels=n_levels, n_iter=n_iter, lr=0.05)
    return float(np.degrees(theta[0]))


def linearization_residual_ratio(frames, flow_true):
    """线性化残差 / 有限 warp 残差 之比（在真值流场上）。

    线性化: I_{t+1} ≈ I_t + ∇I·u_true（一阶 Taylor），残差 ~ O(|u|²·曲率)。
    有限 warp: I_{t+1} ≈ W(I_t, u_true)（grid_sample 精确采样），残差 ~0（真值流场构造）。
    比值 >>1 表示线性化误差占主导（即线性化在小位移假设之外失效）。
    """
    from src.flow.warp import warp_torch
    T, H, W = frames.shape
    gy, gx = np.gradient(frames, axis=(1, 2))
    It = frames[1:] - frames[:-1]
    # 线性化残差
    lin = 0.0
    fin = 0.0
    for t in range(T - 1):
        ux = flow_true[t, ..., 0]
        uy = flow_true[t, ..., 1]
        approx = frames[t] + gx[t] * ux + gy[t] * uy
        lin += float(((frames[t + 1] - approx) ** 2).sum())
        # 有限 warp（精确）
        I0 = torch.tensor(frames[t][None, None].astype(np.float32))
        u = torch.tensor(flow_true[t][None].astype(np.float32))
        pred = warp_torch(I0, u)
        fin += float(((torch.tensor(frames[t + 1][None, None].astype(np.float32)) - pred) ** 2).sum())
    return lin / (fin + 1e-30), lin, fin


def main():
    npix, fov = 64, 160.0
    r0, sigma_r, asym = 21.0, 5.0, 0.7
    print("clean rotating crescent: npix=%d fov=%duas r0=%d sigma_r=%d asym=%.1f"
          % (npix, int(fov), int(r0), int(sigma_r), asym))
    print("%8s %14s %14s %16s" % ("dtheta", "linearized", "finite-warp", "lin/fin resid"))
    for dtheta in [2.0, 5.0, 15.0, 30.0]:
        truths, flow_true = make_crescent(npix, fov, r0, sigma_r, asym, 1,
                                          theta0=0.0, dtheta=dtheta, T=8)
        om_lin = linearized_rotation_deg(truths)
        om_fin = finite_warp_rotation_deg(truths)
        ratio, _, _ = linearization_residual_ratio(truths, flow_true)
        pxs = fov / npix
        disp = r0 / pxs * np.deg2rad(dtheta)
        print("%7.0f° %13.3f° %13.3f° %14.1fx (disp %.1f px)"
              % (dtheta, om_lin, om_fin, ratio, disp))


if __name__ == "__main__":
    main()
