"""阶段2：合成真值序列生成 —— 旋转新月环（crescent）+ 可选热点 + 真值流场 u_true。

设计（与项目定位一致，且**流场全局可辨识**）：
- 静态分量：高斯环（半径 r0、宽度 sigma_r），带方位角亮度不对称（m=1 新月，
  亮度 ~ 1 + asym·cos(m(φ−θ))），随时间刚性旋转。
- 关键动机：若环完全轴对称，其自转在 warp 损失下**不可见**（对称环旋转=无变化），
  仅热点运动可辨识，导致流场估计退化（EPE≈mean|flow_true|）。改成新月环后，环上
  每一点的亮度随方位角唯一变化，刚性旋转处处可辨识，流场才有唯一解。
- 动态分量（可选）：环上一个高斯热点，随新月一同刚性旋转。
- 真值流场 u_true(x) = x − R(−dtheta)·x（反向 warp 位移，像素单位），
  使 grid_sample(I_t, pos−u)=I_{t+1} 精确成立；无发射区流场无定义（掩码处理）。

输出（--outdir，默认 data/synthetic/）：
- truth.npz            真值图像 (T, npix, npix) + 流场 + 元数据
- flow_true_{t}.npy    真值位移场 (T-1, npix, npix, 2)，[...,0]=vx,[...,1]=vy
- truth_{t}.npy        单帧真值
"""
import argparse
import os

import numpy as np


def make_crescent(npix, fov_uas, r0, sigma_r, asym, m, theta0, dtheta, T,
                  hotspot_amp=0.0, sigma_ang=15.0, bg=0.0):
    """返回 (truth: (T, npix, npix), flow_true: (T-1, npix, npix, 2))。

    像素坐标以中心为原点，x 向右、y 向上；角度从 x 轴逆时针。
    亮度 = 高斯环(r) · [1 + asym·cos(m·(φ−θ(t)))] + 可选高斯热点，非负。
    """
    pxs = fov_uas / npix
    y, x = np.mgrid[0:npix, 0:npix]
    xc = (x - (npix - 1) / 2.0) * pxs
    yc = (y - (npix - 1) / 2.0) * pxs
    r = np.hypot(xc, yc)
    ang = np.arctan2(yc, xc)

    ring = np.exp(-0.5 * ((r - r0) / sigma_r) ** 2)
    if bg > 0:
        ring = ring + bg

    truths = []
    for t in range(T):
        theta = np.deg2rad(theta0 + t * dtheta)
        # 方位角非对称（新月）：亮度随方位角唯一变化，使刚性旋转全局可辨识
        azim = 1.0 + asym * np.cos(m * (ang - theta))
        frame = ring * azim
        # 可选热点（贴在环上，随新月一同旋转）
        if hotspot_amp > 0:
            dang = (ang - theta + np.pi) % (2 * np.pi) - np.pi
            hot = hotspot_amp * np.exp(-0.5 * (dang * r0 / sigma_ang) ** 2)
            hot = hot * np.exp(-0.5 * ((r - r0) / sigma_r) ** 2)
            frame = frame + hot
        truths.append(np.maximum(frame, 0.0))

    truths = np.asarray(truths)

    # 真值流场：反向 warp 位移 u(x) = x - R(-dθ)x（像素单位），
    # 使 grid_sample(I_t, pos - u) = I_{t+1} 精确成立（与 warp.py 约定一致）。
    # 小角近似下 ≈ θ·(-y, x)，即逆时针切向，与新月旋转方向一致。
    dtheta_rad = np.deg2rad(dtheta)
    cosd, sind = np.cos(dtheta_rad), np.sin(dtheta_rad)
    # R(-dθ) x = (cos·x + sin·y, -sin·x + cos·y)
    xr = xc * cosd + yc * sind
    yr = -xc * sind + yc * cosd
    vx = (xc - xr) / pxs
    vy = (yc - yr) / pxs
    flow_true = np.stack([vx, vy], axis=-1)                 # (npix, npix, 2)
    flow_true = np.repeat(flow_true[None, ...], T - 1, axis=0)  # (T-1, npix, npix, 2)

    return truths, flow_true


def make_translating_hotspot(npix, fov_uas, fwhm_uas, amp, dx_px, dy_px, T, bg=0.0):
    """返回平移紧致热点真值 + 常数平移流场 (truth:(T,npix,npix), flow_true:(T-1,npix,npix,2))。

    用于「流场 vs L2 平滑」的受控对照：R_dt(L2) 会把运动热点抹成拖尾/冻结，
    显式 warp 用常数平移流场把热点保持紧致并正确移动。
    流场 u=(dx_px,dy_px) 常数（刚体平移），满足 grid_sample(I_t, pos-u)=I_{t+1}。
    """
    pxs = fov_uas / npix
    y, x = np.mgrid[0:npix, 0:npix]
    sigma_uas = fwhm_uas / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_px = sigma_uas / pxs
    cx0 = (npix - 1) / 2.0
    cy0 = (npix - 1) / 2.0

    truths = []
    for t in range(T):
        cx = cx0 + dx_px * t
        cy = cy0 + dy_px * t
        frame = amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / sigma_px ** 2)
        if bg > 0:
            frame = frame + bg
        truths.append(np.maximum(frame, 0.0))
    truths = np.asarray(truths)

    flow = np.zeros((npix, npix, 2))
    flow[..., 0] = dx_px
    flow[..., 1] = dy_px
    flow_true = np.repeat(flow[None, ...], T - 1, axis=0)
    return truths, flow_true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="crescent",
                    choices=["crescent", "hotspot"],
                    help="crescent=旋转新月环（默认）；hotspot=平移紧致热点（流场 vs L2 对照）")
    ap.add_argument("--npix", type=int, default=64)
    ap.add_argument("--fov_uas", type=float, default=160.0)
    ap.add_argument("--r0", type=float, default=21.0, help="环半径 uas（crescent）")
    ap.add_argument("--sigma_r", type=float, default=5.0, help="环宽度 uas（crescent）")
    ap.add_argument("--asym", type=float, default=0.7, help="环方位角非对称幅度（新月对比度）")
    ap.add_argument("--m", type=int, default=1, help="方位角模式（1=新月，2=二重）")
    ap.add_argument("--hotspot_amp", type=float, default=0.0,
                    help="额外热点峰值（0=关闭，仅新月）")
    ap.add_argument("--sigma_ang", type=float, default=15.0, help="热点角度宽度 deg")
    ap.add_argument("--theta0", type=float, default=0.0)
    ap.add_argument("--dtheta", type=float, default=30.0, help="每帧旋转角 deg")
    ap.add_argument("--fwhm", type=float, default=16.0, help="热点 FWHM uas（hotspot）")
    ap.add_argument("--amp", type=float, default=1.0, help="热点峰值（hotspot）")
    ap.add_argument("--dx_px", type=float, default=3.0, help="每帧 x 平移 px（hotspot）")
    ap.add_argument("--dy_px", type=float, default=1.5, help="每帧 y 平移 px（hotspot）")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--bg", type=float, default=0.0)
    ap.add_argument("--outdir", default="data/synthetic")
    args = ap.parse_args()

    if args.mode == "hotspot":
        truths, flow_true = make_translating_hotspot(
            args.npix, args.fov_uas, args.fwhm, args.amp, args.dx_px, args.dy_px,
            args.T, bg=args.bg)
        meta = dict(mode="hotspot", fwhm_uas=args.fwhm, dx_px=args.dx_px,
                    dy_px=args.dy_px)
    else:
        truths, flow_true = make_crescent(
            args.npix, args.fov_uas, args.r0, args.sigma_r, args.asym, args.m,
            args.theta0, args.dtheta, args.T, hotspot_amp=args.hotspot_amp,
            sigma_ang=args.sigma_ang, bg=args.bg)
        meta = dict(mode="crescent", r0=args.r0, sigma_r=args.sigma_r,
                    asym=args.asym, m=args.m, dtheta=args.dtheta)

    os.makedirs(args.outdir, exist_ok=True)
    np.savez(os.path.join(args.outdir, "truth.npz"), truth=truths, flow_true=flow_true,
             fov_uas=args.fov_uas, npix=args.npix, **meta)
    for t in range(args.T):
        np.save(os.path.join(args.outdir, "truth_%02d.npy" % t), truths[t])
    for t in range(args.T - 1):
        np.save(os.path.join(args.outdir, "flow_true_%02d.npy" % t), flow_true[t])

    print("saved %d truth frames + %d flow fields -> %s" %
          (args.T, args.T - 1, args.outdir))
    print("truth range [%.3f, %.3f], flow_true vx range [%.3f, %.3f] pix" %
          (truths.min(), truths.max(), flow_true[..., 0].min(), flow_true[..., 0].max()))
    # 自检：新月在 warp 损失下 flow_true 应显著优于 u=0（可辨识性诊断）
    print("identifiability check (warp on truth): u=0 %.3e  u=flow_true %.3e" %
          (_warp_diag(truths, flow_true)))


def _warp_diag(truths, flow_true):
    """诊断：warp 损失在 u=0 与 u=flow_true 下的值（u0 应 >> flow_true，才可辨识）。

    用 torch.nn.functional.grid_sample 内联实现，与 warp.py 的 warp_torch 约定一致
    （反向 warp、align_corners=True、zero 填充），避免脚本模式下相对导入失败。
    """
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return float("nan"), float("nan")
    T, H, W = truths.shape
    I = torch.tensor(truths[:, None].astype(np.float32))
    ft = torch.tensor(flow_true.astype(np.float32))
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32), indexing="ij")
    base = torch.stack([xx, yy], dim=-1)[None].repeat(T - 1, 1, 1, 1)
    base[..., 0] = 2.0 * base[..., 0] / (W - 1) - 1.0
    base[..., 1] = 2.0 * base[..., 1] / (H - 1) - 1.0

    def wl(u):
        fn = u.clone()
        fn[..., 0] = fn[..., 0] * (2.0 / (W - 1))
        fn[..., 1] = fn[..., 1] * (2.0 / (H - 1))
        g = base - fn
        L = 0.0
        for t in range(T - 1):
            pred = F.grid_sample(I[t:t + 1], g[t:t + 1], mode="bilinear",
                                 padding_mode="zeros", align_corners=True)
            L = L + ((I[t + 1:t + 2] - pred) ** 2).sum()
        return L / (T - 1)

    u0 = torch.zeros(T - 1, H, W, 2)
    return wl(u0).item(), wl(ft).item()


if __name__ == "__main__":
    main()
