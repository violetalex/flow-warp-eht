"""ehtim 1.3.2 补丁：修复 Obsdata.tlist 在「等长时间组」下的结构化数组被拆成 tuple 的 bug。

根因：tlist 末尾 `return np.array(datalist, dtype=object)`，当 datalist 里
各时间组形状相同（快照数据每时间 5 站 → 恒 20 条）时，numpy 会把它广播成
2D object 数组，把每个 structured scalar 拆成 tuple；随后 bispectra 里
`tdata[0]['time']` 就抛 "tuple indices must be integers or slices, not str"。
全段数据各组大小不一（ragged）时不会触发，所以只在 5min 快照上炸。

用法：在 import ehtim 之后、任何成像调用之前 `import patch_ehtim` 即可。
"""
import itertools as it

import numpy as np
import ehtim as eh


def _tlist_fixed(self, conj=False, t_gather=0., scan_gather=False):
    if conj:
        data = self.data_conj()
    else:
        data = self.data

    datalist = []
    if t_gather <= 0.0 and not scan_gather:
        # 只把同一时间的测量分组
        for _key, group in it.groupby(data, lambda x: x["time"]):
            datalist.append(np.array([o for o in group]))
    elif t_gather > 0.0 and not scan_gather:
        for _key, group in it.groupby(data, lambda x: int(x["time"] / (t_gather / 3600.0))):
            datalist.append(np.array([o for o in group]))
    else:
        # 按 scan 分组（沿用原逻辑）
        if ((self.scans is None) or
                np.any([scan is None for scan in self.scans]) or
                len(self.scans) == 0):
            self.add_scans()
        for _key, group in it.groupby(
                data, lambda x: np.searchsorted(self.scans[:, 0], x["time"])):
            datalist.append(np.array([o for o in group]))

    # 关键修复：逐元素赋值构建 1D object 数组，避免 np.array(..., dtype=object)
    # 在等长组下广播成 2D 并把 structured scalar 拆成 tuple。
    out = np.empty(len(datalist), dtype=object)
    for i, arr in enumerate(datalist):
        out[i] = arr
    return out


def apply():
    if not hasattr(eh.obsdata.Obsdata, "_tlist_patched"):
        eh.obsdata.Obsdata._tlist_patched = True
        eh.obsdata.Obsdata.tlist = _tlist_fixed


apply()
