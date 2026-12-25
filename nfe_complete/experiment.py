"""双月数据：共享初始化和随机批次，训练 DDPM 与条件流匹配。"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist

METHODS = ("DDIM", "FM")
T = 1000
# 第 0 项为干净样本，后续为线性 beta 调度。
abar = np.r_[1., np.cumprod(1 - np.linspace(.0001, .02, T))]
A, B = np.sqrt(abar).astype("f"), np.sqrt(1 - abar).astype("f")


def moons(rng, n):
    angle = rng.uniform(0, np.pi, (n, 1))
    arc = np.c_[np.cos(angle) - .5, np.sin(angle) - .25]
    x = arc * rng.choice([-1, 1], (n, 1)) + rng.normal(0, .06, (n, 2))
    return (x / [.868, .498]).astype("f")


def initialize(rng):
    dims = [5, 128, 128, 128, 2]
    params = []
    for i, j in zip(dims, dims[1:]):
        params.extend([(rng.standard_normal((i, j))*np.sqrt(2/i)).astype("f"),
                       np.zeros(j, "f")])
    return params


def forward(p, x, t):
    # 三层 SiLU，输出层为线性映射
    h = [np.c_[x, t, np.sin(np.pi*t), np.cos(np.pi*t)]]
    cache = []
    for j in (0, 2, 4):
        u = h[-1] @ p[j] + p[j+1]
        s = expit(u)
        cache.append((u, s))
        h.append(u*s)
    return h[-1] @ p[6] + p[7], h, cache


def backward(p, h, cache, residual):
    d = 2 * residual / residual.size
    grads = [None]*8
    for j in (6, 4, 2, 0):
        grads[j], grads[j+1] = h[j//2].T @ d, d.sum(0)
        if j:
            u, s = cache[j//2-1]
            d = (d @ p[j].T) * (s + u*s*(1-s))
    return grads


def train(seed, method, cfg, out):
    # 每种方法重建同一个随机流，保证初始化、数据和噪声配对。
    rng = np.random.default_rng(seed)
    p = initialize(rng)
    m, v = [0]*8, [0]*8
    losses = []
    for k in range(1, cfg.steps+1):
        x = moons(rng, cfg.batch)
        z = rng.standard_normal(x.shape).astype("f")
        idx = rng.integers(1, T+1, (cfg.batch, 1))
        t = idx.astype("f") / T
        if method == "DDIM":
            # DDPM 简化目标，训练阶段不运行 DDIM
            state, target = A[idx]*x + B[idx]*z, z
        else:
            t = 1-t
            state, target = (1-t)*z + t*x, x-z
        y, h, cache = forward(p, state, t)
        losses.append(np.mean((y-target)**2))
        for i, g in enumerate(backward(p, h, cache, y-target)):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            p[i] -= cfg.lr*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
        if k % 1000 == 0 or k == cfg.steps:
            print(seed, method, k, np.mean(losses[-100:]), flush=True)
    if not np.isfinite(losses).all():
        raise ArithmeticError("Non-finite training loss")
    np.savez(out/f"{method}_{seed}.npz", *p, loss=losses)


def sample(p, method, z, n, trace=False):
    """恰好 n 次网络调用。两种方法都从 z 出发。"""
    if not 1 <= n <= T or method not in METHODS:
        raise ValueError((method, n))
    x = z
    path = [z]
    for i in range(n):
        if method == "DDIM":
            j, prev = round(T*(n-i)/n), round(T*(n-i-1)/n)
            t = j/T
        else:
            t = i/n
        pred = forward(p, x, np.full((len(z), 1), t, "f"))[0]
        if method == "DDIM":
            clean = (x-B[j]*pred)/A[j]
            x = A[prev]*clean + B[prev]*pred  # eta=0
        else:
            x = x + pred/n  # Euler
        if trace:
            path.append(x)
    return np.stack(path) if trace else x


def kernel(x, y):
    # 分块计算全部点对，避免一次分配多个 N×N 矩阵
    total = 0.
    for i in range(0, len(x), 512):
        d = cdist(x[i:i+512], y, "sqeuclidean")
        for s in (.2, .5, 1., 2.):
            total += np.exp(-d/(2*s*s)).sum()
    return total / (4*len(x)*len(y))


def evaluate(cfg, out):
    rows = []
    for seed in cfg.seeds:
        rng = np.random.default_rng([seed, 87654])
        z = rng.standard_normal((cfg.samples, 2)).astype("f")
        ref = moons(rng, cfg.samples)
        rr = kernel(ref, ref)

        def score(x):
            return max(kernel(x, x) + rr - 2*kernel(x, ref), 0.)

        baseline = score(moons(rng, cfg.samples))
        data = dict(z=z, ref=ref)
        models = {}
        for method in METHODS:
            with np.load(out/f"{method}_{seed}.npz") as file:
                models[method] = [file[f"arr_{i}"] for i in range(8)]
        for n in cfg.nfe:
            timings = {m: [] for m in METHODS}
            for m in METHODS:
                sample(models[m], m, z, n)
            for repeat in range(cfg.repeats):
                for m in METHODS[::(-1)**(repeat+seed)]:
                    start = time.perf_counter()
                    x = sample(models[m], m, z, n)
                    elapsed = (time.perf_counter()-start)*1000
                    timings[m].append(elapsed)
                    data[f"{m}_{n}"] = x
            for m in METHODS:
                x = data[f"{m}_{n}"]
                if not np.isfinite(x).all():
                    raise ArithmeticError((m, n))
                err = score(x)
                rows.append([seed, m, n, err, np.sqrt(err), np.median(timings[m]),
                             baseline, np.mean((abs(x)>3).any(1)), *timings[m]])
                if seed == cfg.seeds[0]:
                    data[f"path_{m}_{n}"] = sample(models[m], m, z[:48], n, True)
        if seed == cfg.seeds[0]:
            np.savez(out/"samples.npz", **data)
    with (out/"metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","method","NFE","MMD2","MMD","ms","ref_MMD2","outside",
                         *[f"ms_{i}" for i in range(cfg.repeats)]])
        writer.writerows(rows)
    with (out/"summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","NFE","MMD2_mean","MMD2_sd","ms_mean","ms_sd"])
        for m in METHODS:
            for n in cfg.nfe:
                vals = np.array([[r[3], r[5]] for r in rows if r[1:3]==[m,n]])
                w.writerow([m,n,*[v for col in vals.T for v in
                                  (col.mean(), col.std(ddof=1) if len(col)>1 else "")]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train","eval","all"], default="all")
    parser.add_argument("--out", default="results")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--nfe", nargs="+", type=int, default=[1,2,4,8,16,32,64,100])
    cfg = parser.parse_args()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.nfe = sorted(set(cfg.nfe))
    if min(cfg.samples,cfg.repeats,min(cfg.nfe)) < 1 or max(cfg.nfe)>T:
        parser.error("Invalid sample count, repeats or NFE")
    settings = out/"training.json"
    if cfg.mode != "eval":
        if min(cfg.steps,cfg.batch,cfg.lr)<=0 or len(set(cfg.seeds))!=len(cfg.seeds) or min(cfg.seeds)<0:
            parser.error("Check training settings")
        if settings.exists():
            parser.error("Training already exists. Use --mode eval or a new --out directory.")
        for seed in cfg.seeds:
            for m in METHODS:
                train(seed, m, cfg, out)
        settings.write_text(json.dumps(vars(cfg), indent=2))
    if cfg.mode != "train":
        cfg.seeds = json.loads(settings.read_text())["seeds"]
        evaluate(cfg, out)
        (out/"evaluation.json").write_text(json.dumps(dict(nfe=cfg.nfe, samples=cfg.samples,
                                                           repeats=cfg.repeats), indent=2))
        from plots import plot
        plot(out)


if __name__ == "__main__":
    main()
