"""联合 χ² + Flow-Warp 优化（本方法核心 C 的正确实现）。

与 alt_opt.flow_warp_refine 的关键区别：
- flow_warp_refine 把图像「锚」到静态 RML 输出（||I−anchor||²），而静态 RML 逐帧
  独立重建的误差 > 运动信号，导致流场估计退化（EPE≈mean|flow_true|，学不到运动）。
- 本模块把 I 步的锚点损失替换为真实数据 χ²（ehtim 前向模型 A·I），即
    L = Σ_t χ²(I_t) + λ_w·Σ_t‖I_{t+1}−W(I_t,u_t)‖² + λ_TV·TV(I) + λ_s·光滑(u)
  联合优化 {I_t} 与 {u_t}。前向矩阵 A 用 ehtim 的 imager_utils.chisqdata/ftmatrix 构建。

流场估计（u 步）的关键经验（见 memory 坑7）：
- 流场 warp 项必须在**峰值归一化**图像上算（flux 单位 ~0.01 Jy/px 使梯度 ~1e-7，
  Adam 从 u=0 几乎不动）；峰值归一化后梯度 O(1)，才能推动流场。
- 光滑项用**二阶拉普拉斯 ||Δu||²**（仿射场=旋转+平移+缩放的 Δu=0），而不是一阶
  TV/||∇u||²（旋转场 ∇u 恒非零、处处被罚，会把 u 压向 0）。
- 大位移（dθ=30°→环上 4.4px）下线性化光学流失效、grid_sample 非凸，故用
  **coarse-to-fine 金字塔**（每层从小位移起步）避免局部极小。

用法：见 experiments/run_C_joint.py（本模块是库）。
"""
import numpy as np
import torch
import torch.nn.functional as F

from .warp import warp_torch


def _tv_img(img):
    """图像空间 TV：Σ_t (|∇_x I| + |∇_y I|)。img:(T,1,H,W)。"""
    dx = img[:, :, 1:, :] - img[:, :, :-1, :]
    dy = img[:, :, :, 1:] - img[:, :, :, :-1]
    return dx.abs().sum() + dy.abs().sum()


def _tv_flow(flow):
    """流场一阶 TV：Σ_t (|∇u_x|₁ + |∇u_y|₁)。flow:(T-1,H,W,2)。（仅诊断用）"""
    dx = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dy = flow[:, 1:, :, :] - flow[:, :-1, :, :]
    return dx.abs().sum() + dy.abs().sum()


def _lap2(u):
    """二阶拉普拉斯光滑：||Δu||²。仿射场（旋转/平移/缩放）Δu=0，不被罚。u:(B,H,W,2)。"""
    lap = (u[:, 1:-1, 2:, :] + u[:, 1:-1, :-2, :]
           + u[:, 2:, 1:-1, :] + u[:, :-2, 1:-1, :]
           - 4.0 * u[:, 1:-1, 1:-1, :])
    return (lap ** 2).sum()


def _warp_grid(img, flow):
    """反向 warp：out(x)=img(x−flow(x))（与 warp.warp_torch 同约定，align_corners=True）。"""
    B, _, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32, device=img.device),
                            torch.arange(W, dtype=torch.float32, device=img.device),
                            indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
    grid[..., 0] = 2.0 * grid[..., 0] / (W - 1) - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / (H - 1) - 1.0
    fn = flow.clone()
    fn[..., 0] = fn[..., 0] * (2.0 / (W - 1))
    fn[..., 1] = fn[..., 1] * (2.0 / (H - 1))
    return F.grid_sample(img, grid - fn, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


def warp_loss(I_img, u, mask_t=None, scale=1.0):
    """时序 warp 一致性 Σ_t‖I_{t+1}−W(I_t,u_t)‖²/(T-1)，在峰值归一化图像上算。

    scale：把 flux 单位图像归一到 O(1)（warp 梯度才会 O(1)）。
    """
    T = I_img.shape[0]
    In = I_img / scale
    loss = 0.0
    for t in range(T - 1):
        pred = _warp_grid(In[t:t + 1], u[t:t + 1])
        diff = In[t + 1:t + 2] - pred
        if mask_t is not None:
            diff = diff * mask_t
        loss = loss + (diff ** 2).sum()
    return loss / (T - 1)


def _estimate_flow_cf(I_np, lam_s=0.01, n_levels=3, n_iter=300, lr=0.05):
    """coarse-to-fine 流场估计（u 步）。I_np:(T,H,W) flux 单位，内部峰值归一化。

    每对相邻帧用金字塔：最粗层 u=0 起步，逐层上采样、Adam 拟合
    ‖I_{t+1}−W(I_t,u)‖² + lam_s·||Δu||²。返回 (T-1,H,W,2) numpy。
    """
    T, H, W = I_np.shape
    scale = float(np.max(I_np)) + 1e-12
    In = torch.tensor((I_np / scale)[:, None].astype(np.float32))  # (T,1,H,W)

    flows = []
    for t in range(T - 1):
        I0 = In[t:t + 1]
        I1 = In[t + 1:t + 2]
        # 金字塔（最粗层在前）
        p0, p1 = [I0], [I1]
        for _ in range(n_levels - 1):
            p0.append(F.interpolate(p0[-1], scale_factor=0.5, mode="area"))
            p1.append(F.interpolate(p1[-1], scale_factor=0.5, mode="area"))
        p0, p1 = p0[::-1], p1[::-1]

        u = None
        for lv in range(n_levels):
            h, w = p0[lv].shape[2:]
            if u is None:
                u = torch.zeros(1, h, w, 2)
            else:
                u = F.interpolate(u.permute(0, 3, 1, 2), size=(h, w),
                                  mode="bilinear", align_corners=True).permute(0, 2, 3, 1) * 2.0
            u = u.clone().requires_grad_(True)
            opt = torch.optim.Adam([u], lr=lr)
            for _ in range(n_iter):
                opt.zero_grad()
                loss = ((p1[lv] - _warp_grid(p0[lv], u)) ** 2).sum() + lam_s * _lap2(u)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([u], 1.0)
                opt.step()
            u = u.detach()
        flows.append(u.squeeze(0).numpy())
    return np.stack(flows)


def _estimate_flow_analytic(I_np, flow_model="rotation", n_levels=3, n_iter=900, lr=0.05):
    """解析流场估计（u 步的解析正则版本）。

    把流场硬参数化为低维**解析形式**（全局，所有帧对共享同一运动律），在峰值归一化
    warp 损失上 Adam 优化解析参数。相比自由逐像素流场 + 拉普拉斯光滑，参数从
    2·H·W·(T-1) 降到 1-6 个，流场估计良态、对稀疏重建伪影稳健——这是「解析流场做正则」
    的核心：用解析解的结构把病态的逐像素流场估计变成低维良态问题。

    用 coarse-to-fine 金字塔规避大位移（dθ=30°→环上 4.4px）下 grid_sample 非凸的局部
    极小：最粗层位移小、从 θ=0 起步即可落入全局盆，逐层上采样精修。

    坐标约定（与 _warp_grid 一致）：x=列(东,向右)、y=行(南,向下)、中心 (cx,cy)。
    warp 约定 out(x)=img(x−flow)，故 flow=+dx 表向东、+dy 表向南。

    flow_model（参数 θ）：
      rotation    θ=(Ω,)      u = x − R(Ω)·x（精确刚性旋转，Ω: rad/帧）
      translation θ=(vx,vy)   u=(vx, vy)          常数平移 px/帧
      rot_trans   θ=(Ω,vx,vy) u = x − R(Ω)·x + (vx,vy)
      affine      θ=(a,b,c,d,e,f)  u=(a·xr+b·yr+c, d·xr+e·yr+f)

    返回 (flow:(T-1,H,W,2) numpy, theta:(n_params,) numpy)。
    """
    T, H, W = I_np.shape
    scale = float(np.max(I_np)) + 1e-12
    In = torch.tensor((I_np / scale)[:, None].astype(np.float32))

    n_params = {"rotation": 1, "translation": 2, "rot_trans": 3, "affine": 6}[flow_model]
    # 平移类分量（随分辨率 ×2 缩放）的索引；旋转/线性系数分辨率无关
    trans_idx = {"rotation": (), "translation": (0, 1), "rot_trans": (1, 2),
                 "affine": (2, 5)}[flow_model]

    def make_flow_at(theta, h, w):
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                torch.arange(w, dtype=torch.float32), indexing="ij")
        xr = xx - cx
        yr = yy - cy
        if flow_model == "rotation":
            # 精确刚性旋转 u = x − R(Ω)·x，R=[[cosΩ,sinΩ],[−sinΩ,cosΩ]]（含径向
            # 收缩 (1−cosΩ) 项；大角 dθ=30° 下不能用小角切向近似）。
            c = torch.cos(theta[0])
            s = torch.sin(theta[0])
            ux = xr * (1.0 - c) - yr * s
            uy = xr * s + yr * (1.0 - c)
        elif flow_model == "translation":
            ux = torch.zeros(h, w) + theta[0]
            uy = torch.zeros(h, w) + theta[1]
        elif flow_model == "rot_trans":
            c = torch.cos(theta[0])
            s = torch.sin(theta[0])
            ux = xr * (1.0 - c) - yr * s + theta[1]
            uy = xr * s + yr * (1.0 - c) + theta[2]
        elif flow_model == "affine":
            ux = theta[0] * xr + theta[1] * yr + theta[2]
            uy = theta[3] * xr + theta[4] * yr + theta[5]
        else:
            raise ValueError("unknown flow_model: %s" % flow_model)
        return torch.stack([ux, uy], dim=-1).unsqueeze(0)  # (1,h,w,2)

    # 金字塔（最粗在前）
    pyr = [In]
    for _ in range(n_levels - 1):
        pyr.append(F.interpolate(pyr[-1], scale_factor=0.5, mode="area"))
    pyr = pyr[::-1]

    theta = torch.zeros(n_params, dtype=torch.float32)
    it_per_level = max(n_iter // n_levels, 1)
    for lv in range(n_levels):
        h, w = pyr[lv].shape[2:]
        theta = theta.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=lr)
        for _ in range(it_per_level):
            opt.zero_grad()
            u = make_flow_at(theta, h, w)
            loss = 0.0
            for t in range(T - 1):
                loss = loss + ((pyr[lv][t + 1:t + 2] - _warp_grid(pyr[lv][t:t + 1], u)) ** 2).sum()
            loss = loss / (T - 1)
            loss.backward()
            opt.step()
        theta = theta.detach()
        # 上采样平移类分量（下一层分辨率 ×2）
        if lv < n_levels - 1:
            for i in trans_idx:
                theta[i] = theta[i] * 2.0

    u = make_flow_at(theta, H, W).detach().repeat(T - 1, 1, 1, 1)
    return u.numpy(), theta.numpy()


def extract_data(obs_list, prior):
    """用 ehtim 的 chisqdata 提取每帧 (vis, σ_vis, amp, σ_amp) 与共享 FT 矩阵 A。"""
    from ehtim.imaging import imager_utils as iu

    vis_l, sigv_l, amp_l, siga_l = [], [], [], []
    A = None
    for obs in obs_list:
        vis, sigv, A0 = iu.chisqdata(obs, prior, [], 'vis', pol='I', ttype='direct')
        amp, siga, _ = iu.chisqdata(obs, prior, [], 'amp', pol='I', ttype='direct')
        vis_l.append(np.asarray(vis, dtype=np.complex64))
        sigv_l.append(np.asarray(sigv, dtype=np.float32))
        amp_l.append(np.asarray(amp, dtype=np.float32))
        siga_l.append(np.asarray(siga, dtype=np.float32))
        A = A0
    A = torch.tensor(np.asarray(A, dtype=np.complex64))
    vis = torch.tensor(np.stack(vis_l))
    sigv = torch.tensor(np.stack(sigv_l))
    amp = torch.tensor(np.stack(amp_l))
    siga = torch.tensor(np.stack(siga_l))
    return A, vis, sigv, amp, siga


def chi2(I_img, A, vis, sigv, amp, siga):
    """数据保真 χ²（与 ehtim chisq_vis/chisq_amp 同归一化）。"""
    T = I_img.shape[0]
    N_pix = A.shape[1]
    N_vis = vis.shape[1]
    I_vec = I_img.reshape(T, N_pix).to(torch.complex64)
    V = A @ I_vec.T
    Vt = V.T
    chi2_vis = (torch.abs(Vt - vis) ** 2 / (sigv ** 2)).sum() / (2.0 * N_vis)
    chi2_amp = ((torch.abs(Vt) - amp) ** 2 / (siga ** 2)).sum() / N_vis
    return chi2_vis + chi2_amp


def joint_flow_rml(obs_list, prior, init_imgs=None, lam_w=1.0, lam_s=0.01,
                   lam_tv=0.01, lam_simple=100.0, n_outer=8, n_levels=3,
                   n_iter_flow=300, lr_flow=0.05, mask=None, verbose=True,
                   data_terms=("vis", "amp"), flow_model="free", flow_meta=None):
    """联合 χ² + Flow-Warp 优化。

    关键设计：
    - I 步：scipy L-BFGS-B（ehtim 同款，带 positivity 边界），χ² 与梯度复用 ehtim
      imager_utils.chisq/chisqgrad；warp 项在峰值归一化图像上算（torch autograd）。
    - u 步：coarse-to-fine 金字塔 + 峰值归一化 warp + 二阶拉普拉斯光滑（见模块 docstring）。

    参数：
    obs_list  : list[T] ehtim Obsdata（每帧一张）
    prior     : ehtim Image（先验，提供 psize/xdim/ydim 与初始帧）
    init_imgs : 可选 list[T] (H,W) numpy（flux 单位）作热启动
    lam_w     : warp 一致性权重（峰值归一化尺度，O(1) 与 χ² 可比）
    lam_s     : 流场二阶拉普拉斯光滑权重
    lam_tv    : 图像 TV（平方）权重
    n_outer   : 交替优化轮数
    mask      : (H,W) bool 可选，warp 项掩码；默认 None=全图
    data_terms: 数据保真项。合成干净数据用 ("vis","amp")；真实数据相位含大气误差，
                须用闭合量 ("amp","cphase","logcamp")（对相位/增益误差稳健）。
    返回 (imgs:(T,H,W) numpy flux 单位, flow:(T-1,H,W,2) numpy)。
    """
    from scipy.optimize import minimize
    from ehtim.imaging import imager_utils as iu

    T = len(obs_list)
    H = prior.ydim
    W = prior.xdim

    # MEM（simple 熵）先验：归一化 prior（sum=1），与 ehtim Imager 的 nprior 一致。
    # 关键：静态热启动 RML 用了 simple=100，联合优化必须保留同等 MEM 正则，否则稀疏
    # 数据下会退化成噪声过拟合（先前 C 成噪声团即此因）。
    nprior = np.asarray(prior.imvec, dtype=np.float64)
    nprior = nprior / nprior.sum()
    # MEM 的 flux 归一化必须是**固定常数**（ehtim 约定）：regularizergrad 把 flux 当
    # 常数（忽略 d(1/flux)/dI），若用 I_np[t].sum() 动态 flux 会使返回梯度与目标值不一致，
    # 破坏 L-BFGS-B 线搜索。固定为 prior 总通量（= 数据 pin 住的 flux0）。
    mem_flux = float(np.asarray(prior.imvec, dtype=np.float64).sum())
    # 环形先验在中心/四角有近零值，且重建 imvec 会被 L-BFGS-B 推到 0 边界；ssimple 是
    # I*log(I/prior)，I=0 -> 0*log(0)=NaN（prior=0 -> inf）。加一个比像素通量小 ~8 数量级
    # 的 floor 让 log 有定义，避免联合优化目标恒为 NaN（真实 M87* 环形先验踩到过：mem=nan）。
    mem_floor = 1e-12 * mem_flux
    nprior_safe = np.maximum(nprior, mem_floor / mem_flux)

    # 前向模型数据（每帧、每数据项独立提取；cphase/logcamp 的 A 是 3/4 个 FT 矩阵的 tuple）
    datas = []
    for obs in obs_list:
        frame = {}
        for dt in data_terms:
            data, sigma, A0 = iu.chisqdata(obs, prior, [], dt, pol='I', ttype='direct')
            frame[dt] = (A0, data, sigma)
        datas.append(frame)

    # 初始图像（flux 单位，非负）
    if init_imgs is None:
        base = np.asarray(prior.imarr(), dtype=np.float64)
        I = np.repeat(base[None, :, :], T, axis=0)
    else:
        I = np.stack([np.asarray(im, dtype=np.float64) for im in init_imgs])
    I = np.maximum(I, 0.0)

    # warp 峰值归一化尺度（固定，线性，避免随迭代漂移）
    warp_scale = float(I.max()) + 1e-12

    u = torch.zeros(T - 1, H, W, 2, dtype=torch.float32)
    mask_t = None
    if mask is not None:
        mask_t = torch.tensor(np.asarray(mask, dtype=np.float32))[None, None, :, :]

    def chi2_val(I_np):
        tot = 0.0
        for t in range(T):
            imvec = I_np[t].ravel()
            for dt in data_terms:
                A0, data, sigma = datas[t][dt]
                tot += iu.chisq(imvec, A0, data, sigma, dt, ttype='direct')
        return tot

    def chi2_grad(I_np):
        g = np.zeros_like(I_np)
        for t in range(T):
            imvec = I_np[t].ravel()
            for dt in data_terms:
                A0, data, sigma = datas[t][dt]
                g[t] += iu.chisqgrad(imvec, A0, data, sigma, dt, ttype='direct').reshape(H, W)
        return g

    def tv2_val(I_np):
        dx = I_np[:, :, 1:] - I_np[:, :, :-1]
        dy = I_np[:, 1:, :] - I_np[:, :-1, :]
        return float((dx ** 2).sum() + (dy ** 2).sum())

    def tv2_grad(I_np):
        g = np.zeros_like(I_np)
        dx = I_np[:, :, 1:] - I_np[:, :, :-1]
        dy = I_np[:, 1:, :] - I_np[:, :-1, :]
        g[:, :, :-1] += -2.0 * dx
        g[:, :, 1:] += 2.0 * dx
        g[:, :-1, :] += -2.0 * dy
        g[:, 1:, :] += 2.0 * dy
        return g

    def mem_val(I_np):
        """MEM（simple 熵）正则值：Σ_t -ssimple，与 ehtim Imager reg_term simple 同约定。"""
        tot = 0.0
        for t in range(T):
            imvec = np.maximum(I_np[t].ravel(), mem_floor)
            tot += iu.regularizer(imvec, nprior_safe, None, mem_flux,
                                  W, H, prior.psize, 'simple', norm_reg=True)
        return tot

    def mem_grad(I_np):
        g = np.zeros_like(I_np)
        for t in range(T):
            imvec = np.maximum(I_np[t].ravel(), mem_floor)
            g[t] += iu.regularizergrad(imvec, nprior_safe, None, mem_flux,
                                       W, H, prior.psize, 'simple',
                                       norm_reg=True).reshape(H, W)
        return g

    def warp_val_grad(I_np, u_detached):
        """返回 (warp_val, warp_grad_numpy)，峰值归一化 warp 对 I 求导。"""
        I_t = torch.tensor(I_np[:, None, :, :].astype(np.float32), requires_grad=True)
        loss = warp_loss(I_t, u_detached, mask_t, scale=warp_scale)
        loss.backward()
        return float(loss.item()), I_t.grad.numpy()[:, 0, :, :].astype(np.float64)

    # ---- I 步完整目标/梯度（scipy L-BFGS-B）----
    def obj_and_jac(x):
        I_np = x.reshape(T, H, W)
        c = chi2_val(I_np) + lam_simple * mem_val(I_np) + lam_tv * tv2_val(I_np)
        g = chi2_grad(I_np) + lam_simple * mem_grad(I_np) + lam_tv * tv2_grad(I_np)
        wv, wg = warp_val_grad(I_np, u)
        c = c + lam_w * wv
        g = g + lam_w * wg
        return c, g.ravel()

    # ---- 暖机：纯 χ²+TV（无 warp），把 I 从热启动贴合到数据 ----
    res = minimize(obj_and_jac, I.ravel(), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, None)] * (T * H * W),
                   options={'maxiter': 200, 'maxfun': 4000, 'ftol': 1e-12})
    I = res.x.reshape(T, H, W)
    if verbose:
        print("  warm chi2=%.4e  mem=%.4e  tv2=%.4e" %
              (chi2_val(I), lam_simple * mem_val(I), lam_tv * tv2_val(I)))

    # ---- 交替优化 ----
    theta = None
    for outer in range(n_outer):
        # u 步：free=coarse-to-fine 自由流场 + 拉普拉斯光滑；否则解析流场（低维参数）。
        # 解析流场把病态的逐像素估计变成良态低维问题（见 _estimate_flow_analytic）。
        if flow_model == "free":
            # 注意：不能用全分辨率 Adam 从当前 u 精修——它会滑向 aperture 退化的伪局部极小
            # （rot→0）。每次外层都用金字塔重估，稳健地追踪刚体旋转。
            u_np = _estimate_flow_cf(I, lam_s=lam_s, n_levels=n_levels,
                                     n_iter=n_iter_flow, lr=lr_flow)
        else:
            u_np, theta = _estimate_flow_analytic(
                I, flow_model=flow_model, n_levels=n_levels,
                n_iter=n_iter_flow, lr=lr_flow)
        u = torch.tensor(u_np, dtype=torch.float32)

        # I 步：固定 u，L-BFGS-B 拟合 χ²+warp
        res = minimize(obj_and_jac, I.ravel(), jac=True, method='L-BFGS-B',
                       bounds=[(0.0, None)] * (T * H * W),
                       options={'maxiter': 100, 'maxfun': 2000, 'ftol': 1e-12})
        I = res.x.reshape(T, H, W)

        if verbose:
            wv, _ = warp_val_grad(I, u)
            extra = ("  theta=%s" % np.array2string(theta, precision=4)
                     if theta is not None else "")
            print("outer %d/%d  chi2=%.4e  mem=%.4e  lam_w*warp=%.4e  tv2=%.4e  lap2=%.4e%s" %
                  (outer + 1, n_outer, chi2_val(I), lam_simple * mem_val(I),
                   lam_w * wv, lam_tv * tv2_val(I),
                   lam_s * _lap2(u.unsqueeze(0)).item(), extra))

    imgs = I
    flow = u.numpy()
    if flow_meta is not None:
        flow_meta["theta"] = theta
        flow_meta["flow_model"] = flow_model
    return imgs, flow
