"""Flow-Warp 交替优化（本方法核心 C）。

算法（proximal 交替，定位：不改变 VLBI 前向模型）：
- I 步（数据保真近端）：ehtim 逐帧静态 RML 得到 {I_t^data}（χ²+空间正则），
  再由 PyTorch 在「距锚点 ||I−I^data||² + λ_w·warp 一致性」上做梯度步，
  使图像在贴合数据的同时保持时序一致。
- u 步（流场）：固定 {I_t}，PyTorch 优化 u 使
  λ_w·Σ||I_{t+1}−W(I_t,u_t)||² + λ_s·TV(u) 最小。
ehtim 只负责 VLBI 前向模型（χ²）；PyTorch 只做 grid_sample warp 与流场优化。

用法：见 experiments/stage2_ablation.py（本模块是库，不单独跑）。
"""
import numpy as np
import torch

from .warp import warp_torch


def _tv_flow(flow):
    """流场平滑：Σ_t (|∇u_x|₁ + |∇u_y|₁)（像素差分）。flow:(T-1,H,W,2)。"""
    dx = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dy = flow[:, 1:, :, :] - flow[:, :-1, :, :]
    return dx.abs().sum() + dy.abs().sum()


def _to_tensor4d(arr):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]  # (T,H,W)->(T,1,H,W)
    return torch.tensor(arr)


def flow_warp_refine(anchor_imgs, lam_w=1.0, lam_s=0.1,
                     n_outer=3, n_inner_img=100, n_inner_flow=100,
                     lr_img=0.05, lr_flow=0.05, mask=None, verbose=True):
    """在静态 RML 锚点基础上做 Flow-Warp 时序精修。

    参数：
    anchor_imgs: list[T] of (H,W) numpy 数组（ehtim 静态 RML 输出，已归一化）
    mask       : (H,W) bool 数组可选，仅在掩码内算 warp/锚点损失（流场有定义区）
    返回 (imgs: (T,H,W) numpy, flow: (T-1,H,W,2) numpy)。
    """
    T = len(anchor_imgs)
    H, W = anchor_imgs[0].shape
    anchor = _to_tensor4d(np.stack(anchor_imgs, axis=0)).detach()  # (T,1,H,W)
    mask_t = None
    if mask is not None:
        mask_t = torch.tensor(np.asarray(mask, dtype=np.float32))[None, None, :, :]

    # 图像与流场变量
    I = anchor.clone().requires_grad_(True)
    u = torch.zeros(T - 1, H, W, 2, dtype=torch.float32, requires_grad=True)

    for outer in range(n_outer):
        # ---- u 步：固定 I，估计流场 ----
        opt_u = torch.optim.Adam([u], lr=lr_flow)
        for _ in range(n_inner_flow):
            opt_u.zero_grad()
            warp_loss = 0.0
            for t in range(T - 1):
                pred = warp_torch(I[t:t + 1], u[t:t + 1])
                diff = I[t + 1:t + 2] - pred
                if mask_t is not None:
                    diff = diff * mask_t
                warp_loss = warp_loss + (diff ** 2).sum()
            warp_loss = warp_loss / (T - 1)
            loss = lam_w * warp_loss + lam_s * _tv_flow(u)
            loss.backward()
            opt_u.step()

        # ---- I 步：固定 u，精修图像（锚点保真 + warp 一致）----
        I = I.detach().clone().requires_grad_(True)
        opt_I = torch.optim.Adam([I], lr=lr_img)
        for _ in range(n_inner_img):
            opt_I.zero_grad()
            anchor_loss = ((I - anchor) ** 2)
            if mask_t is not None:
                anchor_loss = anchor_loss * mask_t
            anchor_loss = anchor_loss.sum()
            warp_loss = 0.0
            for t in range(T - 1):
                pred = warp_torch(I[t:t + 1], u[t:t + 1])
                diff = I[t + 1:t + 2] - pred
                if mask_t is not None:
                    diff = diff * mask_t
                warp_loss = warp_loss + (diff ** 2).sum()
            warp_loss = warp_loss / (T - 1)
            loss = anchor_loss + lam_w * warp_loss
            loss.backward()
            opt_I.step()

        if verbose:
            with torch.no_grad():
                print("outer %d/%d  anchor=%.4e  warp=%.4e  tv=%.4e" %
                      (outer + 1, n_outer, anchor_loss.item(),
                       (lam_w * warp_loss).item(), lam_s * _tv_flow(u).item()))

    imgs = I.detach().numpy()[:, 0, :, :]
    flow = u.detach().numpy()
    return imgs, flow
