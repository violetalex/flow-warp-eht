"""阶段0：把整段 uvfits 按时间窗切成快照序列 {obs_t}。

时间字段实测为 GMT(GMST) 小时，跨度约 7.4 h；5 min = 0.08333 h。
用法（WSL 内，eht 环境）：
    python src/data/split.py \
        --uvfits data/raw/SR1_M87_2017_095_hi_hops_netcal_StokesI.uvfits \
        --window_min 5 --t_start 2.0 --t_end 4.0 --outdir data/processed
"""
import argparse
import json
import os

import numpy as np
from astropy.utils import iers

# 禁 astropy IERS 联网下载：无网/弱网环境下 save_uvfits 的 Time() 会卡 300s，
# 用内置 IERS-B 表即可（本项目不需要地球自转参数的高精度外推）。
iers.conf.auto_download = False

import ehtim as eh


def load_fixed(uvfits):
    """载入并补齐 M87* 坐标（该 Stokes I uvfits 头里缺 RA/Dec/rf/source）。"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvfits", required=True)
    ap.add_argument("--window_min", type=float, default=5.0)
    ap.add_argument("--t_start", type=float, default=None)
    ap.add_argument("--t_end", type=float, default=None)
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--tag", default="snap")
    ap.add_argument("--min_vis", type=int, default=3,
                    help="少于该可见度数目的快照直接丢弃")
    args = ap.parse_args()

    obs = load_fixed(args.uvfits)
    t = obs.data["time"].astype(float)
    t0, t1 = float(t.min()), float(t.max())
    print("time span: %.3f .. %.3f (%.2f h), n_vis=%d" % (t0, t1, t1 - t0, len(t)))

    lo = t0 if args.t_start is None else args.t_start
    hi = t1 if args.t_end is None else args.t_end
    print("selected window: %.3f .. %.3f" % (lo, hi))

    w = args.window_min / 60.0  # 小时
    edges = np.arange(lo, hi + 1e-12, w)
    os.makedirs(args.outdir, exist_ok=True)

    manifest = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        sel = (t >= a) & (t < b)
        n = int(sel.sum())
        if n < args.min_vis:
            continue
        sub = obs.copy()
        sub.data = obs.data[sel]
        fname = "%s_%03d.fits" % (args.tag, k)
        path = os.path.join(args.outdir, fname)
        sub.save_uvfits(path)
        tmid = float(sub.data["time"].mean())
        manifest.append({
            "index": k, "file": fname,
            "t_start": float(a), "t_end": float(b), "t_mid": tmid,
            "n_vis": n,
        })
        print("snap %03d: t=%.3f..%.3f  n_vis=%d -> %s" % (k, a, b, n, fname))

    mpath = os.path.join(args.outdir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump({"window_min": args.window_min,
                   "t_start": lo, "t_end": hi, "n_snaps": len(manifest),
                   "snaps": manifest}, f, indent=2)
    print("saved %d snapshots, manifest -> %s" % (len(manifest), mpath))


if __name__ == "__main__":
    main()
