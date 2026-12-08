"""Flow-Warp 流场物理一致性细化诊断（真实 M87*）。

关键问题：Flow-Warp 的 grid_sample warp 场在**无源背景**区域不受约束
（零通量区 warp 后仍是零，损失对 flow 无梯度），可能出现虚假大位移。
物理上应关心**源核区**（亮核）的流场，而非全图（含背景）的平均。

诊断：
1. 通量加权平均流场（源强处主导）
2. 核心区（>30% 峰值）流场
3. 背景区（最低 50% 亮度）流场
4. 大流(>1px)像素的亮度（确认其落在背景而非源上）

用法（WSL）：
    python experiments/flow_physics_check.py
"""
import numpy as np


def main():
    recon = np.load("outputs/stage3/recon_C_real.npy")   # (T,H,W) Jy/pix
    flow = np.load("outputs/stage3/flow_C_real.npy")     # (T-1,H,W,2) warp 场
    print("recon", recon.shape, "flow", flow.shape)
    T, H, W = recon.shape
    dpix = 2.0  # uas/px (128/64)

    I = recon
    vmag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)  # (T-1,H,W)

    # 1. 通量加权（用后一帧亮度做权重，源强处主导）
    Inext = I[1:]
    w = Inext / Inext.sum(axis=(-2, -1), keepdims=True)
    wmean = (vmag * w).sum() / w.sum()

    # 2. 核心区（每帧 >30% 峰值）
    pk = Inext.max(axis=(-2, -1), keepdims=True)
    core = Inext > 0.3 * pk
    c = vmag[core]

    # 3. 背景区（每帧最低 50% 亮度像素）
    flat = Inext.reshape(T - 1, -1)
    thr = np.percentile(flat, 50, axis=-1)
    bg = Inext < thr[:, None, None]
    b = vmag[bg]

    # 4. 大流（>1px = 2uas）像素落在哪
    big = vmag > 1.0
    nbig = int(big.sum())
    big_I = Inext[big]
    big_I_frac = float(big_I.sum() / Inext.sum()) if nbig else 0.0

    print("=== Flow-Warp flow physics (source vs background) ===")
    print("[1] flux-weighted mean flow = {:.4f} px = {:.3f} uas".format(wmean, wmean * dpix))
    print("[2] core (>30% peak) flow : mean {:.4f} px, p99 {:.4f} px, max {:.4f} px".format(
        c.mean(), np.percentile(c, 99), c.max()))
    print("[3] background (low 50%) flow: mean {:.4f} px, max {:.4f} px".format(b.mean(), b.max()))
    print("[4] pixels with |flow|>1px: {:d} ({:.2f}% of pixels); they carry {:.2e} of total flux".format(
        nbig, 100.0 * nbig / vmag.size, big_I_frac))
    print("    -> source peak {:.3f} Jy/pix; big-flow mean intensity {:.2e} Jy/pix".format(
        I.max(), big_I.mean() if nbig else 0.0))
    print("\ninterpretation: M87* static over 2h -> core flow should be ~0; "
          "any large flow confined to near-zero background is unconstrained and unphysical-irrelevant.")


if __name__ == "__main__":
    main()
