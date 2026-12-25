"""补充同一条采样过程的中间分布及各个种子的误差曲线。"""
import experiment as ex
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plots import COLORS


def extra(out):
    seeds = json.loads((out/"training.json").read_text())["seeds"]
    ns = json.loads((out/"evaluation.json").read_text())["nfe"]
    n = 32 if 32 in ns else max(ns)
    indices = np.unique(np.rint(np.linspace(0,n,5)).astype(int))
    fig,axes = plt.subplots(2,len(indices),figsize=(2.65*len(indices),5.6))
    with np.load(out/"samples.npz") as f:
        z = f["z"][:1024]
    for i,m in enumerate(ex.METHODS):
        with np.load(out/f"{m}_{seeds[0]}.npz") as f:
            p = [f[f"arr_{j}"] for j in range(8)]
        states = ex.sample(p,m,z,n,True)
        for ax,k in zip(axes[i],indices):
            ax.scatter(*states[k].T,s=3,c=COLORS[m],alpha=.5,lw=0)
            ax.set(aspect="equal",xlim=(-3,3),ylim=(-3,3),title=f"{m}   {k}/{n}")
            ax.set_xticks([-2,0,2])
            ax.set_yticks([-2,0,2])
    fig.suptitle(f"Intermediate states on one fixed grid  |  seed {seeds[0]}")
    fig.tight_layout()
    fig.savefig(out/"evolution.png",dpi=200)
    plt.close(fig)

    with (out/"metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,2,sharey=True,figsize=(10,4))
    for ax,m in zip(axes,ex.METHODS):
        for seed in seeds:
            series = [float(r["MMD2"]) for r in rows
                      if int(r["seed"])==seed and r["method"]==m]
            ax.plot(ns,series,".-",label=f"Seed {seed}",alpha=.8)
        ax.set_yscale("symlog",linthresh=.0001)
        ax.set_xscale("log",base=2)
        ax.set_xticks(ns,ns,fontsize=8)
        ax.set(title=m,xlabel="NFE")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MMD squared")
    fig.tight_layout()
    fig.savefig(out/"by_seed.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    extra(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
