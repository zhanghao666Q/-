"""复算每个观测的 MMD²、校验配对和 NFE，输出同等预算下的统计量。"""
import experiment as ex
import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(out):
    train = json.loads((out/"training.json").read_text())
    cfg = json.loads((out/"evaluation.json").read_text())
    ns, seeds = cfg["nfe"], train["seeds"]
    rows = read_csv(out/"metrics.csv")
    lookup = {(int(r["seed"]), r["method"], int(r["NFE"])): r for r in rows}
    check(len(lookup) == len(rows) == 2*len(ns)*len(seeds), "重复或缺失观测")
    summary = read_csv(out/"summary.csv")
    check(len(summary)==len(ns)*2, "汇总行数不符")
    saved = np.load(out/"samples.npz")
    counts = []
    loss_stats = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 87654])
        z = rng.standard_normal((cfg["samples"], 2)).astype("f")
        ref = ex.moons(rng, len(z))
        rr = ex.kernel(ref, ref)

        def score(x):
            return max(ex.kernel(x, x) + rr - 2*ex.kernel(x, ref), 0.)

        base = score(ex.moons(rng, len(z)))
        if seed == seeds[0]:
            np.testing.assert_array_equal(saved["ref"],ref)
            np.testing.assert_array_equal(saved["z"],z)
        for m in ex.METHODS:
            with np.load(out/f"{m}_{seed}.npz") as f:
                p = [f[f"arr_{i}"] for i in range(8)]
                loss = f["loss"]
            check(len(loss)==train["steps"] and np.isfinite(loss).all(), "训练记录异常")
            window = min(1000, len(loss))
            loss_stats.append([seed,m,len(loss),window,loss[:window].mean(),loss[-window:].mean()])
            counts.append(sum(w.size for w in p))
            for n in ns:
                row = lookup[seed,m,n]
                times = [float(row[f"ms_{i}"]) for i in range(cfg["repeats"])]
                check(min(times)>0 and np.isfinite(times).all(), "无效计时")
                np.testing.assert_allclose(np.median(times),float(row["ms"]))
                # 在计时之外统计真实前向调用次数。
                with patch.object(ex, "forward", wraps=ex.forward) as fn:
                    x = ex.sample(p,m,z,n)
                    check(fn.call_count==n, "实际 NFE 不符")
                err = score(x)
                observed = [float(row[k]) for k in ("MMD2","MMD","ref_MMD2","outside")]
                np.testing.assert_allclose(observed,
                    [err, np.sqrt(err), base, (abs(x)>3).any(1).mean()],atol=1e-7)
                if seed==seeds[0]:
                    np.testing.assert_allclose(saved[f"{m}_{n}"],x,atol=1e-6)
                    path = saved[f"path_{m}_{n}"]
                    check(len(path)==n+1, "轨迹长度异常")
                    np.testing.assert_array_equal(path[0],z[:48])
                    np.testing.assert_allclose(path[-1],x[:48],atol=2e-4,rtol=1e-4)
        print("Verified seed",seed,flush=True)
    saved.close()
    check(set(counts)=={34050}, "参数数量异常")

    def values(m,n,key):
        return np.array([float(lookup[s,m,n][key]) for s in seeds])

    for m in ex.METHODS:
        for n in ns:
            row, = [r for r in summary if r["method"]==m and int(r["NFE"])==n]
            for key in ("MMD2","ms"):
                v = values(m,n,key)
                np.testing.assert_allclose(v.mean(),float(row[key+"_mean"]))
                if len(v)>1:
                    np.testing.assert_allclose(v.std(ddof=1),float(row[key+"_sd"]))
    with (out/"loss_windows.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","method","updates","window","first_mse","last_mse"])
        w.writerows(loss_stats)
    with (out/"comparison.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["NFE","FM_minus_DDIM_MMD2","FM_lower_count","seed_count",
                    "DDIM_speedup","FM_speedup","DDIM_error_delta","FM_error_delta"])
        for n in ns:
            diff = values("FM",n,"MMD2")-values("DDIM",n,"MMD2")
            ratios = [values(m,max(ns),"ms").mean()/values(m,n,"ms").mean()
                      for m in ex.METHODS]
            changes = [values(m,n,"MMD2").mean()-values(m,max(ns),"MMD2").mean()
                       for m in ex.METHODS]
            w.writerow([n,diff.mean(),int((diff<0).sum()),len(seeds),*ratios,*changes])
    print(f"PASS: {len(rows)} observations, {len(counts)} networks, "
          f"{sum(r[2] for r in loss_stats)} updates")


if __name__=="__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
