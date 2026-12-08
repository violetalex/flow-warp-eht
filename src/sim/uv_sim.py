"""阶段2：把合成真值序列通过真实 (u,v) 覆盖做 VLBI 前向仿真，产出合成 uvfits。

思路（与项目定位一致，不改变前向模型）：
- 真值帧由 src/sim/gen_truth.py 生成（静态环 + 旋转热点 + 真值流场）。
- 用真实 M87* 快照（--template）的 (u,v) 几何作为前向模型的采样点，
  对每一帧真值做 direct FT 采样 + 热噪声，得到合成 Obsdata。
- 只保留热噪声（关闭增益/相位/D 项系统误差），把重建挑战隔离成
  「稀疏 (u,v) 覆盖 + 热噪声」，闭合量(cphase/logcamp) 仍对相位误差稳健。

用法（WSL 内，eht 环境，先跑 gen_truth.py）：
    python src/sim/uv_sim.py \
        --truth data/synthetic/truth.npz \
        --template data/processed/snap_007.fits \
        --flux0 1.0 --seed 42 \
        --outdir data/synthetic/uvfits
"""
import argparse
import json
import os

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import ehtim as eh
import sys
import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
import patch_ehtim  # noqa: F401  （切出的合成快照各组可能等长，闭合量需要）


def load_template(uvfits):
    obs = eh.obsdata.load_uvfits(uvfits)
    from ehtim import imaging as _img
    if getattr(obs, "ra", None) is None:
        obs.ra = _img.RA_M87
    if getattr(obs, "dec", None) is None:
        obs.dec = _img.DEC_M87
    if getattr(obs, "rf", None) is None:
        obs.rf = _img.RF_DEFAULT
    if getattr(obs, "source", None) is None:
        obs.source = "M87"
    return obs


def truth_to_image(frame, pxs_uas, flux0, ra, dec, rf):
    """无量纲真值帧 -> ehtim Image（总通量归一化到 flux0 Jy，坐标对齐模板）。"""
    frame = np.asarray(frame, dtype=float)
    frame = np.maximum(frame, 0.0)
    total = frame.sum()
    if total <= 0:
        frame = np.full_like(frame, 1e-12)
        total = frame.sum()
    frame = frame / total * flux0  # 每个像素亮度 Jy/pixel，总通量=flux0
    psize = pxs_uas * eh.RADPERUAS
    # 注意：Image 第 5 个位置参是 pa（不是 rf）；rf 必须用关键字传，否则被当位置角
    return eh.image.Image(frame, psize, ra, dec, rf=rf, source="M87")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="gen_truth.py 输出的 truth.npz")
    ap.add_argument("--template", required=True, help="真实快照 uvfits，作 (u,v) 模板")
    ap.add_argument("--flux0", type=float, default=1.0, help="合成源总通量 Jy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_vis", type=int, default=0,
                    help="从模板 (u,v) 随机抽 n_vis 条（0=用全部）；控制计算量")
    ap.add_argument("--outdir", default="data/synthetic/uvfits")
    args = ap.parse_args()

    z = np.load(args.truth)
    truth = z["truth"]
    flow_true = z["flow_true"]
    npix = int(z["npix"])
    fov_uas = float(z["fov_uas"])
    T = truth.shape[0]
    pxs_uas = fov_uas / npix

    template = load_template(args.template)
    print("template: %d vis, (u,v) coverage loaded" % len(template.data))
    if args.n_vis > 0 and args.n_vis < len(template.data):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(template.data), args.n_vis, replace=False)
        template.data = template.data[idx]
        print("subsampled template to %d vis" % args.n_vis)

    os.makedirs(args.outdir, exist_ok=True)
    manifest = []
    for t in range(T):
        img = truth_to_image(truth[t], pxs_uas, args.flux0,
                             template.ra, template.dec, template.rf)
        # direct FT 精确采样 + 热噪声；关闭系统误差项，隔离到「稀疏覆盖+热噪声」。
        # 注意 ehtim 语义是反的：ampcal/phasecal/opacitycal=True 表示「数据已校准，
        # 无残留增益/相位/大气误差」；=False 反而会 ADD 增益/相位/大气误差。
        # 因此要得到干净数据必须用 True（即默认值），而非 False。
        obs = img.observe_same(
            template, ttype="direct", add_th_noise=True,
            ampcal=True, phasecal=True, opacitycal=True,
            sgrscat=False, seed=args.seed + t, verbose=False)
        fname = "synth_%03d.fits" % t
        path = os.path.join(args.outdir, fname)
        obs.save_uvfits(path)
        manifest.append({"index": t, "file": fname,
                         "t_start": float(t), "t_end": float(t + 1),
                         "t_mid": float(t) + 0.5, "n_vis": int(len(obs.data))})
        print("frame %02d: n_vis=%d  flux0=%.3f Jy -> %s" %
              (t, len(obs.data), args.flux0, fname))

    mpath = os.path.join(args.outdir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump({"npix": npix, "fov_uas": fov_uas, "flux0": args.flux0,
                   "template": args.template, "n_snaps": T, "snaps": manifest}, f,
                  indent=2)
    print("saved %d synthetic snapshots + manifest -> %s" % (T, args.outdir))


if __name__ == "__main__":
    main()
