"""Work B estimands, finite-population benchmark and plot data."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.stats import binom, hypergeom, norm

from .inputs import require

SEEDS = (20261120, 20261121, 20261122)
GROUP_N = 20
TOL = 1e-10


def moments(values: np.ndarray) -> dict:
    require(values.ndim == 1 and values.size and np.isfinite(values).all(), "Invalid moment input")
    n = int(values.size)
    mean = float(values.mean())
    residual = values - mean
    ss = float(np.dot(residual, residual))
    m2 = ss / n
    return {"n": n, "mean": mean, "variance_n": m2, "variance_n_minus_1": ss / (n-1) if n > 1 else None,
            "sd_n": math.sqrt(m2), "sd_n_minus_1": math.sqrt(ss/(n-1)) if n > 1 else None,
            "central_skewness": float(np.mean(residual**3))/m2**1.5 if m2 else None}


def partition(people: list, group_n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray([p.seqn for p in people], dtype=np.int64)
    require(group_n > 0 and len(ids) and len(ids) % group_n == 0, "Cannot make equal groups without dropping people")
    require(np.unique(ids).size == ids.size, "Duplicate person in partition")
    flags = np.asarray([p.a for p in people], dtype=np.int8)
    order = np.argsort(ids)
    draw = np.random.Generator(np.random.PCG64(seed)).permutation(ids.size)
    keys = order[draw].reshape(-1, group_n)
    return ids[keys], flags[keys], flags[keys].sum(axis=1)


def count_models(N: int, M: int, n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    require(1 < N and 0 <= M <= N and 1 <= n <= N, "Invalid count-model population")
    k = np.arange(n + 1)
    p = M / N
    b, h = binom.pmf(k, n, p), hypergeom.pmf(k, N, M, n)
    mean, var = n*p, n*p*(1-p)
    fpc = (N-n)/(N-1)
    for masses, target in ((b, var), (h, var*fpc)):
        require(np.all(masses >= 0) and abs(float(masses.sum())-1) <= 1e-12, "PMF mass check")
        require(abs(float(k @ masses)-mean) <= TOL
                and abs(float((k-mean)**2 @ masses)-target) <= TOL, "PMF model moments")
    return b, h, dict(N=N, M=M, group_n=n, p=p, theoretical_mean=mean, binomial_variance=var,
                      hypergeom_variance=var*fpc, finite_population_correction=fpc,
                      model_total_variation=float(0.5 * np.abs(b-h).sum()))


def count_results(people: list) -> dict:
    groups = len(people) // GROUP_N
    success = sum(p.a for p in people)
    b, h, benchmark = count_models(len(people), success, GROUP_N)
    summaries, memberships, observed_groups, frequencies = [], [], [], []
    for seed in SEEDS:
        ids, flags, counts = partition(people, GROUP_N, seed)
        require(ids.shape == (groups, GROUP_N) and int(counts.sum()) == success
                and int(counts.min()) >= 0 and int(counts.max()) <= GROUP_N, "Partition integrity")
        for group, (members, a, n_a) in enumerate(zip(ids, flags, counts), 1):
            observed_groups.append(dict(seed=seed, group=group, n=GROUP_N, event_count=int(n_a)))
            memberships.extend(dict(seed=seed, group=group, position=pos, SEQN=int(person_id), A=int(flag))
                               for pos, (person_id, flag) in enumerate(zip(members, a), 1))
        hist = np.bincount(counts, minlength=GROUP_N+1)
        empirical = hist / groups
        stats = moments(counts.astype(float))
        summaries.append(dict(seed=seed, kind="main" if seed == SEEDS[0] else "sensitivity",
                              groups=groups, n_per_group=GROUP_N, unique_people=ids.size, success_sum=success,
                              observed_mean=stats["mean"], observed_variance_n=stats["variance_n"],
                              observed_variance_n_minus_1=stats["variance_n_minus_1"],
                              tvd_observed_binomial=float(0.5*np.abs(empirical-b).sum()),
                              tvd_observed_hypergeom=float(0.5*np.abs(empirical-h).sum())))
        frequencies.extend(dict(seed=seed,k=k, observed_frequency=int(num), observed_pmf=float(empirical[k]))
                           for k,num in enumerate(hist))
    primary = frequencies[:GROUP_N+1]
    model = [dict(**row, binomial_pmf=float(b[k]), hypergeom_pmf=float(h[k]),
                  binomial_expected_groups=float(groups*b[k]), hypergeom_expected_groups=float(groups*h[k]),
                  observed_minus_binomial=float(row["observed_pmf"]-b[k]),
                  observed_minus_hypergeom=float(row["observed_pmf"]-h[k]))
             for k,row in enumerate(primary)]
    return dict(model=model, summary=summaries, memberships=memberships, counts=observed_groups,
                frequencies=frequencies, parameters=dict(**benchmark,seeds=list(SEEDS), groups=groups,
                                                        bit_generator="PCG64", random_input_order="ascending SEQN"))


def tukey(values: np.ndarray) -> tuple[float, float, float, float, float]:
    q1, median, q3 = map(float, np.quantile(values, [0.25, .5, .75], method="linear"))
    iqr = q3 - q1
    return q1, median, q3, q1 - 1.5*iqr, q3 + 1.5*iqr


def histogram(values: np.ndarray) -> tuple[list[dict], str]:
    if values.min() == values.max():
        edges = np.asarray([values[0]-.5, values[0]+.5])
        method = "constant: one bin centered on the observation, width 1"
    else:
        q1, _, q3, _, _ = tukey(values)
        method = "fd" if q3 > q1 else "sturges"
        edges = np.histogram_bin_edges(values, bins=method)
    counts, _ = np.histogram(values, bins=edges)
    return [dict(bin_index=i, left=float(left), right=float(right), count=int(v),
                 density=float(v/(values.size*(right-left))))
            for i, (left, right, v) in enumerate(zip(edges[:-1], edges[1:], counts), 1)], method


def qq_data(values: np.ndarray, mean: float, sd: float) -> list[dict]:
    ranks = np.arange(1, len(values)+1)
    p = (ranks-.5)/len(values)
    z = norm.ppf(p)
    theoretical = mean+sd*z
    return [dict(rank=int(i), plotting_position=float(f), z_theoretical=float(q), bmi_theoretical=float(t),
                 bmi_observed=float(x))
            for i,f,q,t,x in zip(ranks,p,z,theoretical,np.sort(values))]


def bmi_results(entries: list[tuple[int, float, float]]) -> dict:
    values = np.array([v for _,v,_ in entries], dtype=float)
    weights = np.array([w for _,_,w in entries], dtype=float)
    require(np.all(values > 0) and np.isfinite(weights).all() and np.all(weights>0), "Invalid BMI analysis observations")
    summary = moments(values)
    n, mean, sd = summary["n"], summary["mean"], summary["sd_n"]
    q1, median, q3, lower, upper = tukey(values)
    outliers = [dict(SEQN=i, BMXBMI=x, side="low" if x<lower else "high")
                for i,x,_ in entries if x<lower or x>upper]
    side_counts = Counter(r["side"] for r in outliers)
    bins, method = histogram(values)
    require(sum(b["count"] for b in bins) == n and abs(sum(b["density"]*(b["right"]-b["left"]) for b in bins)-1) < TOL,
            "BMI histogram area/conservation")
    qq = qq_data(values,mean,sd)
    comparison = []
    for p in (.01,.05,.50,.95,.99):
        obs, model = float(np.quantile(values,p,method="linear")), float(mean+sd*norm.ppf(p))
        comparison.append(dict(p=p, empirical_quantile=obs, fitted_normal_quantile=model, empirical_minus_normal=obs-model))
    wm = float(np.average(values,weights=weights))
    return dict(bins=bins, qq=qq, outliers=outliers, tails=comparison, summary=dict(
        **summary, variable="BMXBMI", scope="sample_auxiliary_bmi_adult", unit="kg/m^2",
        min=float(values.min()), max=float(values.max()), q1=q1, median=median, q3=q3, iqr=q3-q1,
        lower_fence=lower, upper_fence=upper, low_outliers=side_counts["low"], high_outliers=side_counts["high"],
        outlier_n=len(outliers), outlier_rate=len(outliers)/n, quantile_method="linear (type 7)",
        skewness_formula="central m3 / m2**1.5", histogram_bin_method=method, bin_count=len(bins),
        normal_overlay_perspective="unweighted", normal_overlay_sd="sqrt(variance_n)", qq_plotting_position="(rank-0.5)/n",
        weighted_descriptive=dict(variable="WTMEC2YR", n=n, weight_sum=float(weights.sum()), mean=wm,
                                  variance=float(np.average((values-wm)**2,weights=weights)),
                                  variance_denominator="sum(WTMEC2YR)")))


def phq_results(scores: np.ndarray) -> tuple[list[dict], dict]:
    require(scores.ndim==1 and len(scores) and np.isfinite(scores).all()
            and np.all((0<=scores)&(scores<=27)) and np.all(scores==scores.astype(int)), "Invalid PHQ-9 score")
    counts = np.bincount(scores.astype(int), minlength=28)
    n = len(scores)
    pmf = [dict(score=k, count=int(c), sample_n=n, probability=int(c)/n) for k,c in enumerate(counts)]
    mean = math.fsum(r["score"]*r["probability"] for r in pmf)
    second = math.fsum(r["score"]**2*r["probability"] for r in pmf)
    variance = math.fsum((r["score"]-mean)**2*r["probability"] for r in pmf)
    direct = moments(scores.astype(float))
    require(abs(math.fsum(r["probability"] for r in pmf)-1)<=1e-12 and
            max(abs(mean-direct["mean"]), abs(variance-direct["variance_n"]),
                abs(variance-(second-mean**2)))<=TOL, "Inconsistent PHQ PMF moments")
    return pmf, dict(sample_n=n, variable="PHQ-9", unit="score", variance_unit="score^2",
                     support_min=0, support_max=27, mean_pmf=mean, mean_rows=direct["mean"],
                     second_moment_pmf=second, variance_pmf_n=variance, variance_rows_n=direct["variance_n"],
                     variance_second_moment_n=second-mean**2, sample_variance_n_minus_1=direct["variance_n_minus_1"],
                     sum_scores=int(scores.sum()), identity_absolute_error=abs(variance-(second-mean**2)))


def covariance(x: np.ndarray, y: np.ndarray) -> dict:
    require(x.ndim == 1 and y.ndim == 1 and x.size == y.size and x.size
            and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid covariance inputs")
    n = int(x.size)
    mx, my = float(x.mean()), float(y.mean())
    central = float(np.dot(x-mx, y-my))
    cross = float(np.mean(x*y))
    native = float(np.cov(x,y,ddof=0)[0,1])
    empirical = central/n
    require(max(abs(empirical-(cross-mx*my)),abs(empirical-native))<=TOL, "Covariance identities disagree")
    return dict(n=n, mean_sleep_h=mx, mean_phq9=my, exy=cross, centered_sum=central,
                empirical_covariance_n=empirical, sample_covariance_n_minus_1=central/(n-1) if n>1 else None,
                covariance_crossproduct_n=cross-mx*my, covariance_numpy_n=native)


def sleep_results(people: list, scores: np.ndarray, id_hash: str) -> tuple[list[dict],list[dict],list[dict]]:
    summaries,crosschecks,points = [],[],[]
    for name, values in (("duration_abs", [abs(p.duration_signed) for p in people]),
                         ("midpoint_abs", [p.midpoint for p in people])):
        x = np.asarray(values)
        c = covariance(x,scores)
        summaries.append(dict(pair=name, sample_n=c["n"], missing_pairs=0, cohort_seqn_sha256=id_hash,
                              sleep_unit="hour", phq9_unit="score", covariance_unit="score * hour",
                              empirical_denominator=c["n"], sample_denominator=c["n"]-1,
                              **{k:c[k] for k in ("mean_sleep_h","mean_phq9","empirical_covariance_n",
                                                "sample_covariance_n_minus_1")}))
        crosschecks.append(dict(pair=name, **c, absolute_error_crossproduct=abs(c["empirical_covariance_n"]-c["covariance_crossproduct_n"]),
                                absolute_error_numpy=abs(c["empirical_covariance_n"]-c["covariance_numpy_n"])))
        freq = Counter(zip(values,scores.tolist()))
        require(sum(freq.values())==len(people), "Scatter frequency mismatch")
        points.extend(dict(pair=name,hours=x_,phq9=int(y_),count=count)
                      for (x_,y_),count in sorted(freq.items()))
    return summaries,crosschecks,points
