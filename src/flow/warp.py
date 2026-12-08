"""Flow-Warp 核心：显式 grid_sample 反向 warp + 掩码 + 一致性损失。

约定（全项目统一）：
- u(x) 是「反向 warp 位移」（像素单位）：I_{t+1}(x) ≈ I_t(x − u(x))。
  即要合成下一帧，从当前帧在 (x − u) 处采样。真值流场 gen_truth 也按此定义。
- 与 ehtim 原生 R_flow 的差异：ehtim 用连续性方程 ∂I/∂t = −∇·(I u)（线性化、
  小位移近似）；本模块用 grid_sample 精确（有限位移）warp，不线性化。
"""
import numpy as np
import torch
import torch.nn.functional as F


def warp_torch(img, flow):
    """反向 warp：out(x) = img(x − flow(x))。

    img : (B,1,H,W) float tensor
    flow: (B,H,W,2) float tensor，[...,0]=u_x, [...,1]=u_y（像素位移）
    返回 (B,1,H,W)，用 bilinear 采样 + zero 填充（出界处为 0）。
    """
    B, _, H, W = img.shape
    # 归一化像素坐标（grid_sample 用 [-1,1]，align_corners=True）
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=img.device),
        torch.arange(W, dtype=torch.float32, device=img.device),
        indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)  # (B,H,W,2)

    grid[..., 0] = 2.0 * grid[..., 0] / (W - 1) - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / (H - 1) - 1.0

    flow_norm = flow.clone()
    flow_norm[..., 0] = flow_norm[..., 0] * (2.0 / (W - 1))
    flow_norm[..., 1] = flow_norm[..., 1] * (2.0 / (H - 1))

    # 反向 warp：采样点 = x − u(x)
    grid = grid - flow_norm
    return F.grid_sample(img, grid, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def warp_numpy(img, flow):
    """numpy 便捷版（无 torch 时/小批量调试用），约定同 warp_torch。"""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    sx = xx - flow[..., 0]
    sy = yy - flow[..., 1]
    # 双线性插值（超出 [0,W-1]/[0,H-1] 处填 0）
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = sx - x0
    wy = sy - y0
    def get(x, y):
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        return np.where(ok, img[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)], 0.0)
    v00 = get(x0, y0)
    v01 = get(x0, y1)
    v10 = get(x1, y0)
    v11 = get(x1, y1)
    return (v00 * (1 - wx) * (1 - wy) + v10 * wx * (1 - wy)
            + v01 * (1 - wx) * wy + v11 * wx * wy)


def brightness_mask(img, thresh_frac=0.01):
    """流场只在有发射区有意义；返回亮度高于峰值*thresh_frac 的布尔掩码。

    img: (...,H,W) 或 (H,W)；返回同形状布尔数组。
    """
    img = np.asarray(img, dtype=float)
    peak = img.max(axis=(-2, -1), keepdims=True)
    peak = np.where(peak <= 0, 1.0, peak)
    return img > thresh_frac * peak


def warp_consistency_loss(imgs, flow, mask=None):
    """时序一致性损失 Σ_t || I_{t+1} − W(I_t, u_t) ||²。

    imgs: (T,1,H,W) float tensor（已 torch 化）
    flow: (T-1,H,W,2) float tensor
    mask: (H,W) bool tensor 可选，只在掩码内计算（流场有定义区）。
    """
    T = imgs.shape[0]
    loss = 0.0
    for t in range(T - 1):
        pred = warp_torch(imgs[t:t + 1], flow[t:t + 1])  # (1,1,H,W)
        diff = imgs[t + 1:t + 2] - pred
        if mask is not None:
            diff = diff * mask
        loss = loss + (diff ** 2).sum()
    return loss / (T - 1)
