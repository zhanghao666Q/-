"""从已有 CSV 与 NPZ 重绘，无需重新训练。"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"DDIM":"#17699a", "FM":"#ce511e"}


def plot(out):
    seeds = json.loads((out/"training.json").read_text())["seeds"]
    nfe = json.loads((out/"evaluation.json").read_text())["nfe"]
    with (out/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (out/"metrics.csv").open() as f:
        baseline = np.mean([float(r["ref_MMD2"]) for r in csv.DictReader(f)])
    data = np.load(out/"samples.npz")

    def save(name):
        plt.tight_layout()
        plt.savefig(out/(name+".png"), dpi=200)
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in zip(axes, ["MMD2","ms"], ["MMD squared","Batch latency (ms)"]):
        for m, color in COLORS.items():
            subset = [r for r in rows if r["method"]==m]
            y = [float(r[key+"_mean"]) for r in subset]
            sd = [float(r[key+"_sd"] or 0) for r in subset]
            ax.errorbar(nfe,y,yerr=sd,fmt="o-",label=m,color=color,capsize=3)
        if key=="MMD2":
            ax.axhline(baseline, ls=":", color="gray", label="Real vs real")
            ax.set_yscale("symlog", linthresh=.001)
            high = max(float(r["MMD2_mean"])+float(r["MMD2_sd"] or 0) for r in rows)
            ax.set_ylim(0, max(high,baseline,.001)*1.55)
        ax.set_xscale("log", base=2)
        ax.set_xticks(nfe, nfe, fontsize=8)
        ax.set(xlabel="NFE", title=title)
        ax.grid(alpha=.2)
        ax.legend()
    save("cost_quality")

    fig, axes = plt.subplots(1,2,figsize=(10,3.6))
    for ax,m in zip(axes,COLORS):
        for seed in seeds:
            with np.load(out/f"{m}_{seed}.npz") as f:
                loss = f["loss"]
            window = min(100, max(1,len(loss)//10))
            ax.plot(np.arange(window,len(loss)+1),np.convolve(loss,np.ones(window)/window,"valid"),
                    label=str(seed),lw=.9)
        ax.set(title="DDPM noise" if m=="DDIM" else "Flow velocity",
               xlabel="Update",ylabel=f"MSE ({window}-step mean)")
        ax.legend(title="Seed",fontsize=7)
    save("loss")

    for start in range(0,len(nfe),4):
        ns = nfe[start:start+4]
        for paths in (False, True):
            fig, axes = plt.subplots(2,len(ns)+1,figsize=(2.65*(len(ns)+1),5.5))
            for i,(m,color) in enumerate(COLORS.items()):
                for ax,n in zip(axes[i],[0]+ns):
                    if n==0:
                        ax.scatter(*data[["z","ref"][i]].T,s=2,color="#506370",alpha=.5)
                        title = ["Initial noise","Real data"][i]
                    elif paths:
                        a = data[f"path_{m}_{n}"]
                        ax.scatter(*data["ref"].T,s=2,color="#ccd5db",alpha=.5)
                        ax.plot(*a.transpose(2,0,1),lw=.65,color=color)
                        ax.scatter(*a[0].T,s=12,facecolor="white",edgecolor=color)
                        ax.scatter(*a[-1].T,s=12,color=color)
                        title = f"{m} / {n} NFE"
                    else:
                        a = data[f"{m}_{n}"]
                        ax.scatter(*a.T,s=2,color=color,alpha=.5)
                        outside = (abs(a)>3).any(1).mean()
                        title = f"{m} / {n} NFE | out {outside:.1%}"
                    ax.set(xlim=(-3,3),ylim=(-3,3),aspect="equal")
                    ax.set_title(title,fontsize=9)
            save(("trajectories" if paths else "samples")+f"_{start//4+1}")
    data.close()


if __name__=="__main__":
    plot(Path(sys.argv[1] if len(sys.argv)>1 else "results"))

