"""Publication figures generated only from saved numeric results."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm

DPI = 240
FIGS = (
    "01_count_models.png", "02_bmi_histogram.png", "03_bmi_qq.png",
    "04_phq_duration.png", "05_phq_midpoint.png", "06_phq_pmf.png",
)
NAVY = "#18577b"
TEAL = "#127b71"
OCHRE = "#a64823"


def canvas():
    fig=Figure(figsize=(9.2,4.15),dpi=DPI,layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.19)
    return fig,ax


def save(fig, path: Path) -> None:
    fig.savefig(path,dpi=DPI,facecolor="white")


def make_figures(folder: Path, result: dict) -> None:
    main=result["sampling"]
    b=result["bmi"]
    n=result["phq_moments"]["sample_n"]
    model=main["model"]
    k=[r["k"] for r in model]
    fig,ax=canvas()
    ax.bar(k,[r["observed_frequency"] for r in model],color="#b7d6e5",width=.8,label="Observed groups")
    ax.plot(k,[r["binomial_expected_groups"] for r in model],"o-",color=NAVY,lw=1.65,ms=3.5,label="Binomial expected")
    ax.plot(k,[r["hypergeom_expected_groups"] for r in model],"x--",color=OCHRE,lw=1.3,ms=5,label="Hypergeometric expected")
    ax.set(xlabel="People with PHQ-9 ≥ 10 per group of 20",ylabel="Number of groups",
           title=f"Event counts | {main['parameters']['groups']} groups, seed {main['parameters']['seeds'][0]}")
    ax.set_xticks(k[::2])
    ax.set_xlim(-.55,k[-1]+.55)
    ax.legend(frameon=False)
    save(fig,folder/FIGS[0])

    stats=b["summary"]
    edges=[r["left"] for r in b["bins"]]+[b["bins"][-1]["right"]]
    fig,ax=canvas()
    ax.stairs([r["density"] for r in b["bins"]],edges,fill=True,color="#b7d6e5",label="Empirical density")
    grid=np.linspace(edges[0],edges[-1],600)
    ax.plot(grid,norm.pdf(grid,stats["mean"],stats["sd_n"]),color=OCHRE,lw=2,label="Normal, empirical mean and SD")
    ax.set(xlabel="BMI (kg/m²)",ylabel="Density (per kg/m²)",
           title=f"Adult BMXBMI | n = {stats['n']:,} unweighted observations")
    ax.legend(frameon=False)
    save(fig,folder/FIGS[1])

    fig,ax=canvas()
    theoretical=[r["bmi_theoretical"] for r in b["qq"]]
    observed=[r["bmi_observed"] for r in b["qq"]]
    both=[min(theoretical+observed),max(theoretical+observed)]
    ax.plot(both,both,"--",color=OCHRE,lw=1.45,label="Identity y = x")
    ax.scatter(theoretical,observed,s=7,alpha=.59,color=NAVY,linewidths=0,label="Observed quantiles")
    ax.set(xlabel="Fitted normal quantile (kg/m²)",ylabel="Observed quantile (kg/m²)",
           title=f"Normal Q–Q for adult BMI | n = {stats['n']:,}, positions (rank − 0.5) / n")
    ax.legend(frameon=False)
    save(fig,folder/FIGS[2])

    fig_labels=(("duration_abs","Absolute change in clock-based sleep duration (hours)"),
                ("midpoint_abs","Absolute shortest circular midpoint shift (hours)"))
    max_hour=max(r["hours"] for r in result["scatter_points"])
    count_max=max(r["count"] for r in result["scatter_points"])
    scale=LinearSegmentedColormap.from_list("overlap",["#5b9faa","#256083","#37155a"])
    for image,(pair,label) in zip(FIGS[3:5],fig_labels):
        coords=[r for r in result["scatter_points"] if r["pair"]==pair]
        fig,ax=canvas()
        layer=ax.scatter([r["hours"] for r in coords],[r["phq9"] for r in coords],
                         s=[8+5*math.log1p(r["count"]) for r in coords],
                         c=[math.log10(r["count"]) for r in coords],vmin=0,vmax=math.log10(count_max),
                         cmap=scale,alpha=.85, linewidths=0)
        cb=fig.colorbar(layer,ax=ax,pad=.02)
        ticks=[q for q in [1,3,10,30,100,300,1000] if q<=count_max]
        cb.set_ticks([math.log10(t) for t in ticks], labels=[str(t) for t in ticks])
        cb.set_label("People at same coordinate")
        ax.set(xlabel=label,ylabel="PHQ-9 score",title=f"Sleep difference and PHQ-9 | n = {n:,}",
               ylim=(-1,28),xlim=(-.2,max_hour+.4))
        ax.set_yticks([0,5,10,15,20,25,27])
        save(fig,folder/image)

    fig,ax=canvas()
    pmf=result["phq_pmf"]
    ax.bar([r["score"] for r in pmf],[r["probability"] for r in pmf],color=NAVY,width=.82)
    ax.set(xlabel="PHQ-9 score",ylabel="Empirical probability",title=f"PHQ-9 empirical PMF | n = {n:,}")
    ax.set_xticks(range(0,28,3))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,folder/FIGS[5])
