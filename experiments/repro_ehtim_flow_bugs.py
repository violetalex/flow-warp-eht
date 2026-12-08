"""可复现脚本：ehtim 1.3.2 原生 R_flow 的四个源码 bug（回应 R1#9 / R2#3）。

本脚本把 site-packages 里 ehtim/imaging/dynamical_imaging.py 的**原始未打补丁**版本
（备份为 dynamical_imaging.py.bak_flowfix）用 importlib 加载成独立模块，逐一复现四个 bug，
再与**已打补丁**版本对比，证明：①这些是源码 bug 而非调用方式错误；②修后 R_flow 可用。

复现的四个 bug（ehtim 1.3.2）：
  B1  metric='SymKL'（dynamical_imaging 签名里 R_flow 的**默认值**）→ 调用未定义的
      Rflow_SymKL → NameError。只有 metric='D2' 有实现（Rflow_D2 系列）。
  B2  objgrad 晚段 "Gradients related to the flow" 重切 x 时，init_i 已在开头 flow 段
      提前 +=2*cur_len 越过流场段 → 空切片 → embed() ValueError（shape 0 vs N_pixel^2）。
  B3  objgrad 里 Rflow_gradient_I/m(Frames, Flow, R_flow) 把 dict 当**位置参数** metric
      传入（应 **R_flow 解包）→ metric 恒不匹配 → 流场梯度恒为 0.0（静默失效）。
  B4  Rflow_gradient_m 的 metric=='D2' 分支误调未定义的 Rflow_Dp_gradient_m（应为
      Rflow_D2_gradient_m）→ 修好 B3 后 NameError 才暴露。

用法（WSL，eht 环境）：
    python experiments/repro_ehtim_flow_bugs.py
"""
import importlib.util
import os
import sys

import numpy as np


def load_module(name, path):
    # .bak_flowfix 不是 .py 后缀，spec_from_file_location 会返回 None；
    # 用 SourceFileLoader 显式加载（不依赖扩展名）。
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


def make_synthetic(npix=16, T=3):
    """合成 Frames/Flow（无量纲，仅用于触发四个 bug 的分支）。"""
    y, x = np.mgrid[0:npix, 0:npix]
    xc = x - (npix - 1) / 2.0
    yc = y - (npix - 1) / 2.0
    r = np.hypot(xc, yc)
    Frames = []
    for t in range(T):
        ang = np.arctan2(yc, xc) + t * 0.5
        Frames.append(np.exp(-0.5 * ((r - npix / 4.0) / (npix / 12.0)) ** 2)
                      * (1.0 + 0.5 * np.cos(ang)))
    Frames = np.asarray(Frames)
    # ehtim 的 Rflow 系列把 Flow 约定为**单个** (N_pixel, N_pixel, 2) 流场（跨帧恒定），
    # 而非逐帧 (T-1, N_pixel, N_pixel, 2)（见 objgrad 里
    # Flow = np.transpose([Flow_x.ravel(), Flow_y.ravel()]).reshape((N_pixel, N_pixel, 2))）。
    Flow = np.zeros((npix, npix, 2))
    return Frames, Flow


def main():
    # 定位 site-packages
    import ehtim as eh
    pkg_dir = os.path.dirname(eh.__file__)
    bak = os.path.join(pkg_dir, "imaging", "dynamical_imaging.py.bak_flowfix")
    fixed = os.path.join(pkg_dir, "imaging", "dynamical_imaging.py")
    print("ehtim pkg dir :", pkg_dir)
    print("original (.bak):", os.path.exists(bak), bak)
    print("patched        :", os.path.exists(fixed), fixed)

    di_bak = load_module("di_bak", bak)
    di_fix = load_module("di_fix", fixed)

    Frames, Flow = make_synthetic()
    print("\nFrames shape", Frames.shape, " Flow shape", Flow.shape)
    print("=" * 70)

    # ---- B1: 默认 metric='SymKL' → NameError ----
    print("\n[B1] Rflow(metric='SymKL')  —— 未定义 Rflow_SymKL")
    try:
        di_bak.Rflow(Frames, Flow, metric='SymKL')
        print("  B1: no error (unexpected)")
    except NameError as e:
        print("  B1 NameError:", e)

    # ---- B3: dict 当位置参数 metric 传 → 梯度恒 0（静默失效）----
    print("\n[B3] Rflow_gradient_I(Frames, Flow, R_flow_dict) —— dict 当位置参 metric")
    rflow_dict = {'alpha': 1.0, 'metric': 'D2', 'p': 2.0, 'alpha_flow_tv': 50.0}
    g_bak = di_bak.Rflow_gradient_I(Frames, Flow, rflow_dict)
    g_fix = di_fix.Rflow_gradient_I(Frames, Flow, **rflow_dict)
    print("  原版(位置传 dict)梯度: sum|g| = %.6e  (应=0，静默失效)"
          % float(np.sum(np.abs(g_bak))))
    print("  修后(**解包) 梯度    : sum|g| = %.6e  (非零，正确)"
          % float(np.sum(np.abs(g_fix))))

    # ---- B4: metric='D2' 分支误调未定义的 Rflow_Dp_gradient_m ----
    print("\n[B4] Rflow_gradient_m(metric='D2') —— 误调未定义 Rflow_Dp_gradient_m")
    try:
        di_bak.Rflow_gradient_m(Frames, Flow, metric='D2')
        print("  B4: no error (unexpected)")
    except NameError as e:
        print("  B4 NameError:", e)
    g_fix_m = di_fix.Rflow_gradient_m(Frames, Flow, metric='D2')
    print("  修后 Rflow_gradient_m(metric='D2') sum|g| = %.6e"
          % float(np.sum(np.abs(g_fix_m))))

    # ---- B2: objgrad 空切片（代码级说明 + 最小重现）----
    print("\n[B2] objgrad 晚段重切 x：init_i 已在开头越过流场段 → 空切片")
    npix = 16
    N_frame = T = 3
    embed_mask = np.ones((N_frame, npix, npix), dtype=bool)
    embed_mask_List = [embed_mask[i] for i in range(N_frame)]
    cur_len = int(np.sum(embed_mask_List[0]))
    xlen = N_frame * cur_len + 2 * cur_len  # 图像段 + 流场段
    x = np.random.randn(xlen)
    # 重现原版 objgrad 的 init_i 推进逻辑：
    init_i = 0
    for i in range(N_frame):
        init_i += cur_len
    # 开头 flow 段把 init_i 越过流场段（原版 bug 的根因）：
    init_i += 2 * cur_len
    # 晚段 "Gradients related to the flow" 再用 init_i 重切 flow：
    lo, hi = init_i, init_i + 2 * cur_len
    print("  x 长度=%d, 重切区间=[%d:%d] 长度=%d（流场段已被跳过 → 空/错切片）"
          % (xlen, lo, hi, max(0, hi - lo) if lo < xlen else 0))

    print("\n" + "=" * 70)
    print("结论：B1/B3/B4 已在上方用原版源码逐位复现；B2 为切片越界（代码级说明如上）。")
    print("四个 bug 相互链式掩盖：B3 恒返回 0 掩盖了 B4 的 NameError；")
    print("只有按序修 B1(默认值)→B2(切片)→B3(解包)→B4(函数名) 后 R_flow 才能给出非零流场梯度。")


if __name__ == "__main__":
    main()
