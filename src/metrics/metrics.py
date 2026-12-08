"""阶段2 评估指标：RMSE / SSIM（图像）与 EPE（流场端点误差）。"""
import numpy as np


def rmse(a, b, mask=None):
    """逐元素 RMSE（可选掩码）。a,b 可为 (T,H,W) 或 (H,W)。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = (a - b) ** 2
    if mask is not None:
        diff = diff * np.broadcast_to(mask, diff.shape)
        n = mask.sum()
    else:
        n = diff.size
    return float(np.sqrt(diff.sum() / max(n, 1)))


def ssim(a, b, mask=None, data_range=None, win=7, eps=(0.01, 0.03)):
    """结构相似度（灰度图，逐帧平均）。用 uniform_filter 均值窗口实现（scipy）。

    a,b: (H,W) 单帧或 (T,H,W) 序列，先归一化到 [0,1]（data_range 给定则除以它）。
    返回 float（序列取均值）。
    """
    from scipy.ndimage import uniform_filter
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 2:
        a = a[None, ...]
        b = b[None, ...]
    dr = data_range if data_range is not None else max(a.max() - a.min(),
                                                        b.max() - b.min(), 1e-12)
    a = a / dr
    b = b / dr

    mu_a = uniform_filter(a, size=win, mode="nearest")
    mu_b = uniform_filter(b, size=win, mode="nearest")
    mu_aa = uniform_filter(a * a, size=win, mode="nearest")
    mu_bb = uniform_filter(b * b, size=win, mode="nearest")
    mu_ab = uniform_filter(a * b, size=win, mode="nearest")

    sig_a2 = mu_aa - mu_a ** 2
    sig_b2 = mu_bb - mu_b ** 2
    sig_ab = mu_ab - mu_a * mu_b

    c1, c2 = eps
    num = (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (sig_a2 + sig_b2 + c2)
    ssim_map = num / den

    if mask is not None:
        m = np.broadcast_to(mask, ssim_map.shape)
        return float(ssim_map[m].mean())
    return float(ssim_map.mean())


def epe(flow_est, flow_true, mask=None):
    """端点误差（End-Point Error）：||u_est − u_true||₂，像素单位。

    flow_est/flow_true: (...,H,W,2) 或 (H,W,2)；mask 可选 (H,W) bool。
    返回 float（空间平均）。
    """
    fe = np.asarray(flow_est, dtype=float)
    ft = np.asarray(flow_true, dtype=float)
    err = np.linalg.norm(fe - ft, axis=-1)  # (...,H,W)
    if mask is not None:
        m = np.broadcast_to(mask, err.shape)
        return float(err[m].mean())
    return float(err.mean())


def emission_mask(img, thresh_frac=0.01):
    """流场只在有发射区有意义；返回亮度高于峰值*thresh_frac 的布尔掩码 (...,H,W)。"""
    img = np.asarray(img, dtype=float)
    peak = img.max(axis=(-2, -1), keepdims=True)
    peak = np.where(peak <= 0, 1.0, peak)
    return img > thresh_frac * peak


def recovered_rotation(flow, mask=None, npix=None, fov_uas=None):
    """拟合刚体旋转角 Ω：u(x) = x − R(−Ω)x（反向 warp 位移），像素单位。

    flow: (H,W,2)；mask: (H,W) bool（发射区）。返回 Ω（度）。
    像素坐标以图像中心为原点（与 gen_truth 的 flow_true 约定一致）。
    """
    from scipy.optimize import minimize_scalar
    flow = np.asarray(flow, dtype=float)
    H, W = flow.shape[:2]
    y, x = np.mgrid[0:H, 0:W]
    xc = x - (W - 1) / 2.0
    yc = y - (H - 1) / 2.0
    if mask is None:
        m = np.ones((H, W), dtype=bool)
    else:
        m = np.broadcast_to(mask, (H, W)).astype(bool)
    ux = flow[..., 0][m]
    uy = flow[..., 1][m]
    X = xc[m]
    Y = yc[m]

    def obj(om):
        c, s = np.cos(om), np.sin(om)
        rx = X * (1 - c) - Y * s
        ry = X * s + Y * (1 - c)
        return np.sum((rx - ux) ** 2 + (ry - uy) ** 2)

    res = minimize_scalar(obj, bounds=(0.0, np.pi), method="bounded")
    return float(np.degrees(res.x))


def recovered_translation(flow, mask=None):
    """拟合常数平移 (dx,dy)：发射区流场均值（像素单位）。flow:(H,W,2)。"""
    flow = np.asarray(flow, dtype=float)
    if mask is None:
        m = np.ones(flow.shape[:2], dtype=bool)
    else:
        m = np.broadcast_to(mask, flow.shape[:2]).astype(bool)
    return float(flow[..., 0][m].mean()), float(flow[..., 1][m].mean())


def flow_report(est_flow, true_flow, img_for_mask=None, thresh_frac=0.01):
    """流场指标汇总：掩码 EPE（发射区）+ 恢复旋转角。

    est_flow/true_flow: (T-1,H,W,2)；img_for_mask: (H,W)（用于发射区掩码，如真值帧）。
    返回 dict{masked_epe, rotation_deg}（rotation_deg 为真值/估计各帧均值）。
    """
    est = np.asarray(est_flow, dtype=float)
    tru = np.asarray(true_flow, dtype=float)
    if img_for_mask is None:
        mask = None
    else:
        mask = emission_mask(np.asarray(img_for_mask, dtype=float), thresh_frac)
    me = epe(est, tru, mask=mask)
    # 恢复旋转角：对每帧（用每帧真值作掩码）拟合，取均值
    rots_est, rots_true = [], []
    for t in range(est.shape[0]):
        m = None if img_for_mask is None else emission_mask(
            np.asarray(img_for_mask, dtype=float), thresh_frac)
        rots_est.append(recovered_rotation(est[t], mask=m))
        rots_true.append(recovered_rotation(tru[t], mask=m))
    return {"masked_epe": me,
            "rotation_deg": float(np.mean(rots_est)),
            "rotation_true_deg": float(np.mean(rots_true))}


def report(est_imgs, truth_imgs, est_flow=None, true_flow=None, mask=None):
    """一次性汇总。est_imgs/truth_imgs: (T,H,W)；flow: (T-1,H,W,2)。"""
    out = {"rmse": rmse(est_imgs, truth_imgs, mask),
           "ssim": ssim(est_imgs, truth_imgs, mask)}
    if est_flow is not None and true_flow is not None:
        out["epe"] = epe(est_flow, true_flow, mask)
    return out
