"""Independent Work B audit: raw XPT, exact combinatorics and rational sums.

Uses the accepted Work A raw-domain reconstruction for PHQ and clock units.
Does not import any Work B estimators, chart functions or fixture expectations.
"""
from __future__ import annotations

import bisect
import math
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from .oracle import raw_domain, xpt_records
from .work_b_inputs import A_DIR, csv_rows, read_json


def audit(root: Path, report: Path) -> dict:
    checked = Counter()

    def eq(got, want, label):
        if got != want:
            raise ValueError(f"Independent audit {label}: {got!r} != {want!r}")
        checked[label] += 1

    def close(got, want, label, tolerance=1e-10):
        if not math.isclose(float(got),float(want),rel_tol=0,abs_tol=tolerance):
            raise ValueError(f"Independent audit {label}: {got!r} != {want!r}")
        checked[label] += 1

    raw,sizes=xpt_records(root)
    domain,flow=raw_domain(raw)
    ids=sorted(domain)
    n=len(ids)
    phq={i:domain[i][0] for i in ids}
    cases={i for i in ids if phq[i]>=10}
    M=len(cases)
    audit_sample=read_json(report/"SAMPLE_AND_INPUT_AUDIT.json")
    eq((n,M), (audit_sample["n_main"],audit_sample["A_phq9_ge10"]), "raw_main_counts")
    a_rows=csv_rows(root/A_DIR/"derived_events.csv.gz")
    eq({int(r["SEQN"]) for r in a_rows},set(ids),"work_a_ids")
    for r in a_rows:
        i=int(r["SEQN"])
        eq((int(r["phq9"]),r["A"]),(phq[i],str(i in cases)),"raw_phq_to_work_a")
        close(r["duration_diff_clock_h"],Fraction(domain[i][2],60),"raw_signed_duration")
        close(r["midpoint_diff_abs_h"],Fraction(domain[i][1],120),"raw_midpoint")

    params=read_json(report/"binomial_parameters.json")
    seeds=[20261120,20261121,20261122]
    gsize=20
    ngroups=n//gsize
    eq(params["seeds"],seeds,"seed_contract")
    eq(params["group_n"],gsize,"group_size")
    eq(params["groups"],ngroups,"group_number")
    eq((params["N"],params["M"]),(n,M),"count_model_parameters")
    memberships=csv_rows(report/"partition_memberships.csv.gz")
    model=csv_rows(report/"binomial_model.csv")
    frequencies=csv_rows(report/"binomial_partition_frequencies.csv")
    main_counts=csv_rows(report/"binomial_counts.csv")
    eq(len(memberships),n*len(seeds),"total_memberships_length")
    eq(len(frequencies),(gsize+1)*len(seeds),"per_seed_frequencies_length")
    eq(len(main_counts),ngroups,"main_group_rows")
    p=Fraction(M,n)
    support=range(gsize+1)
    bin_p=[math.comb(gsize,k)*p**k*(1-p)**(gsize-k) for k in support]
    hyp_p=[Fraction(math.comb(M,k)*math.comb(n-M,gsize-k),math.comb(n,gsize)) for k in support]
    eq((sum(bin_p),sum(hyp_p)),(1,1),"exact_model_mass")
    mu=gsize*p
    v=gsize*p*(1-p)
    fpc=Fraction(n-gsize,n-1)
    for key,expected in dict(p=p,theoretical_mean=mu,binomial_variance=v,hypergeom_variance=v*fpc,
                             finite_population_correction=fpc,
                             model_total_variation=sum(abs(a-b) for a,b in zip(bin_p,hyp_p))/2).items():
        close(params[key],expected,"model_parameters")
    for masses, target in ((bin_p,v),(hyp_p,v*fpc)):
        eq(sum(k*pr for k,pr in enumerate(masses)),mu,"exact_model_mean")
        eq(sum((k-mu)**2*pr for k,pr in enumerate(masses)),target,"exact_model_variance")
    comparisons=csv_rows(report/"binomial_partition_sensitivity.csv")
    eq([int(r["seed"]) for r in comparisons],seeds,"seed_comparison_rows")
    for seed_i,seed in enumerate(seeds):
        from_seed=[r for r in memberships if int(r["seed"])==seed]
        eq(len(from_seed),n,"partition_size")
        eq(sorted(int(r["SEQN"]) for r in from_seed),ids,"partition_exact_no_duplicates")
        seq=ids.copy()
        np.random.Generator(np.random.PCG64(seed)).shuffle(seq)
        eq([int(r["SEQN"]) for r in from_seed],seq,"partition_deterministic_order")
        counts=Counter()
        for ix,(r,i) in enumerate(zip(from_seed,seq)):
            group,j=divmod(ix,gsize)
            eq((int(r["group"]),int(r["position"]),int(r["A"])),(group+1,j+1,int(i in cases)),
               "partition_flags_and_positions")
            counts[group+1]+=int(i in cases)
        eq(sum(counts.values()),M,"partition_total_a")
        hist=Counter(counts.values())
        fs=[r for r in frequencies if int(r["seed"])==seed]
        eq([int(r["k"]) for r in fs],list(support),"frequency_support")
        for r in fs:
            k=int(r["k"])
            eq(int(r["observed_frequency"]),hist[k],"observed_count_frequency")
            close(r["observed_pmf"],Fraction(hist[k],ngroups),"observed_pmf")
        comp=comparisons[seed_i]
        eq(tuple(int(comp[k]) for k in ("groups","n_per_group","unique_people","success_sum")),
           (ngroups,gsize,n,M),"sensitivity_cohort")
        close(comp["observed_mean"],Fraction(M,ngroups),"group_count_mean")
        close(comp["observed_variance_n"],statistics.pvariance(list(counts.values())),"group_count_variance")
        close(comp["observed_variance_n_minus_1"],statistics.variance(list(counts.values())),"group_sample_variance")
        for key,masses in (("tvd_observed_binomial",bin_p),("tvd_observed_hypergeom",hyp_p)):
            truth=sum(abs(Fraction(hist[k],ngroups)-masses[k]) for k in support)/2
            close(comp[key],truth,"descriptive_total_variation")
        if seed_i == 0:
            eq([(int(r["group"]),int(r["event_count"]),int(r["n"]),int(r["seed"])) for r in main_counts],
               [(g,counts[g],gsize,seed) for g in range(1,ngroups+1)],"main_counts_exact")
            eq([int(r["k"]) for r in model],list(support),"model_support")
            for r in model:
                k=int(r["k"])
                eq(int(r["observed_frequency"]),hist[k],"model_plot_frequency")
                close(r["observed_pmf"],Fraction(hist[k],ngroups),"model_observed_pmf")
                for key,mass in (("binomial",bin_p[k]),("hypergeom",hyp_p[k])):
                    close(r[key+"_pmf"],mass,"exact_combinatorial_pmf",1e-12)
                    close(r[key+"_expected_groups"],ngroups*mass,"expected_groups")
                    close(r["observed_minus_"+key],Fraction(hist[k],ngroups)-mass,"probability_difference")

    demo={int(i):v for i,v in raw["DEMO"].items()}
    bmx={int(i):v for i,v in raw["BMX"].items()}
    valid_bmi = {}
    for i,rec in demo.items():
        row=bmx.get(i,{})
        val=row.get("BMXBMI",math.nan)
        if (18<=rec["RIDAGEYR"]<=80 and rec["WTMEC2YR"]>0 and math.isfinite(rec["WTMEC2YR"])
                and rec["SDMVSTRA"]>0 and rec["SDMVSTRA"].is_integer() and rec["SDMVPSU"] in (1,2)
                and val>0 and math.isfinite(val)):
            rounded=Fraction(str(round(val,1)))
            close(val,rounded,"raw_bmi_precision")
            valid_bmi[i]=(rounded,Fraction(str(rec["WTMEC2YR"])))

                                                                                   
    prepared=csv_rows(root/Path(audit_sample["source"]))
    marked={int(float(r["SEQN"])):r for r in prepared if r["sample_auxiliary_bmi_adult"]=="True"}
    eq(set(marked),set(valid_bmi),"raw_bmi_cohort")
    eq(len(marked),audit_sample["n_bmi"],"bmi_cohort_count")
    eq(len(set(marked)&set(ids)),audit_sample["n_main_bmi_overlap"],"bmi_overlap")
    for i,(v,w) in valid_bmi.items():
        close(marked[i]["BMXBMI"],v,"raw_bmi_value")
        close(marked[i]["WTMEC2YR"],w,"raw_bmi_weight",1e-8)
    values=sorted(v for v,_ in valid_bmi.values())
    m=len(values)
    center=sum(values)/m
    variance=sum((v-center)**2 for v in values)/m

    def quantile(p):
        index=Fraction(p)*(m-1)
        low=math.floor(index)
        return values[low]+(index-low)*(values[min(low+1,m-1)]-values[low])

    q1,median,q3=(quantile(f) for f in ("0.25","0.50","0.75"))
    iqr=q3-q1
    lower,upper=q1-Fraction(3,2)*iqr,q3+Fraction(3,2)*iqr
    summary=read_json(report/"bmi_descriptives.json")
    observed_outliers={i:("low" if v<lower else "high",v)
                       for i,(v,_) in valid_bmi.items() if v<lower or v>upper}
    counts_bmi=Counter(side for side,_ in observed_outliers.values())
    truth=dict(n=m,min=values[0],max=values[-1],mean=center,median=median,q1=q1,q3=q3,iqr=iqr,
               variance_n=variance,variance_n_minus_1=variance*m/(m-1),sd_n=math.sqrt(variance),
               sd_n_minus_1=math.sqrt(variance*m/(m-1)),lower_fence=lower,upper_fence=upper,
               low_outliers=counts_bmi["low"],high_outliers=counts_bmi["high"],
               outlier_n=len(observed_outliers),outlier_rate=Fraction(len(observed_outliers),m),
               central_skewness=float(sum((v-center)**3 for v in values)/m)/float(variance)**1.5)
    for key,val in truth.items():
        close(summary[key],val,"bmi_statistics_and_fences")
    outliers=csv_rows(report/"bmi_outliers.csv")
    eq(len(outliers),len(observed_outliers),"bmi_outlier_length")
    eq({int(r["SEQN"]):(r["side"],Fraction(r["BMXBMI"])) for r in outliers},observed_outliers,
       "bmi_outlier_membership")
    weight=sum(w for _,w in valid_bmi.values())
    weighted=sum(w*v for v,w in valid_bmi.values())/weight
    close(summary["weighted_descriptive"]["mean"],weighted,"bmi_weighted_mean")
    close(summary["weighted_descriptive"]["variance"],sum(w*(v-weighted)**2 for v,w in valid_bmi.values())/weight,
          "bmi_weighted_variance")
    close(summary["weighted_descriptive"]["weight_sum"],weight,"bmi_weight_sum",1e-6)
    normal=statistics.NormalDist(float(center),math.sqrt(variance))
    qq=csv_rows(report/"bmi_qq_data.csv")
    eq(len(qq),m,"bmi_qq_length")
    for ind,(r,v) in enumerate(zip(qq,values),1):
        fraction=Fraction(2*ind-1,2*m)
        eq(int(r["rank"]),ind,"qq_rank")
        close(r["plotting_position"],fraction,"qq_position")
        close(r["z_theoretical"],statistics.NormalDist().inv_cdf(float(fraction)),"qq_standard_quantile")
        close(r["bmi_theoretical"],normal.inv_cdf(float(fraction)),"qq_fitted_quantile")
        close(r["bmi_observed"],v,"qq_sorted_values")
    tails=csv_rows(report/"bmi_normal_tail_comparison.csv")
    eq([float(r["p"]) for r in tails],[.01,.05,.50,.95,.99],"tail_grid")
    for r in tails:
        e=quantile(r["p"])
        t=normal.inv_cdf(float(r["p"]))
        close(r["empirical_quantile"],e,"tail_empirical")
        close(r["fitted_normal_quantile"],t,"tail_model")
        close(r["empirical_minus_normal"],float(e)-t,"tail_deviation")
    bins=csv_rows(report/"bmi_distribution.csv")
    edges=[float(bins[0]["left"])]+[float(r["right"]) for r in bins]
    eq(len(bins),math.ceil(float(values[-1]-values[0])/(2*float(iqr)/m**(1/3))),"fd_bin_rule")
    truth_bins=Counter(min(bisect.bisect_right(edges,float(v))-1,len(edges)-2) for v in values)
    for j,r in enumerate(bins):
        eq(float(r["left"]),edges[j],"bin_adjacency")
        eq(int(r["count"]),truth_bins[j],"bin_counts_parity")
        close(r["density"],truth_bins[j]/(m*(edges[j+1]-edges[j])),"bin_density")
    close(sum(float(r["density"])*(float(r["right"])-float(r["left"])) for r in bins),1,"histogram_area")

    scores=Counter(phq.values())
    pmf=csv_rows(report/"phq9_pmf.csv")
    eq([int(r["score"]) for r in pmf],list(range(28)),"phq_support")
    for r in pmf:
        k=int(r["score"])
        eq((int(r["count"]),int(r["sample_n"])),(scores[k],n),"raw_phq_freq")
        close(r["probability"],Fraction(scores[k],n),"raw_phq_pmf",1e-12)
    row=csv_rows(report/"empirical_moments.csv")[0]
    q_mean=Fraction(sum(phq.values()),n)
    e2=Fraction(sum(y*y for y in phq.values()),n)
    v=e2-q_mean**2
    for key,val in dict(mean_pmf=q_mean,mean_rows=q_mean,second_moment_pmf=e2,
                        variance_pmf_n=v,variance_rows_n=v,variance_second_moment_n=v,
                        sample_variance_n_minus_1=v*n/(n-1)).items():
        close(row[key],val,"phq_raw_exact_moments")

    cov=csv_rows(report/"covariance_summary.csv")
    cross=csv_rows(report/"covariance_crosschecks.csv")
    point_rows=csv_rows(report/"sleep_scatter_points.csv")
    eq([r["pair"] for r in cov],["duration_abs","midpoint_abs"],"cov_pair_inventory")
    eq([r["pair"] for r in cross],[r["pair"] for r in cov],"cov_crosscheck_inventory")
                                                                              
                                                                                 
    prepared_by_id={int(float(r["SEQN"])):r for r in prepared}
    max_cov_error=0
    for row,diag in zip(cov,cross):
        is_duration=row["pair"]=="duration_abs"
        x={i:Fraction(abs(domain[i][2]),60) if is_duration else Fraction(domain[i][1],120) for i in ids}
        mx=sum(x.values())/n
        exy=sum(x[i]*phq[i] for i in ids)/n
        c=exy-mx*q_mean
        eq(int(row["sample_n"]),n,"cov_n")
        eq(row["cohort_seqn_sha256"],audit_sample["sorted_main_seqn_sha256"],"cov_member_hash")
        for key,target in dict(mean_sleep_h=mx,mean_phq9=q_mean,empirical_covariance_n=c,
                               sample_covariance_n_minus_1=c*n/(n-1)).items():
            close(row[key],target,"covariance_raw_comparison")
            close(diag[key],target,"covariance_crosscheck_comparison")
        close(diag["exy"],exy,"covariance_raw_exy")
        close(diag["covariance_numpy_n"],c,"covariance_numpy_native")
        close(diag["covariance_crossproduct_n"],c,"covariance_identity")
        max_cov_error=max(max_cov_error,abs(float(row["empirical_covariance_n"])-float(c)))
        freq=Counter()
        for i in ids:
            r=prepared_by_id[i]
            hours=abs(float(r["duration_diff_clock_h"])) if is_duration else float(r["midpoint_diff_abs_h"])
            close(hours,x[i],"scatter_xpt_pair_is_exact")
            freq[(hours,phq[i])]+=1
        actual=[r for r in point_rows if r["pair"]==row["pair"]]
        eq(len(actual),len(freq),"scatter_unique_points")
        eq({(float(r["hours"]),int(r["phq9"])):int(r["count"]) for r in actual},dict(freq),"scatter_plot_input_parity")

    return dict(status="PASS",method="raw XPT domain and clocks; Fraction combinations and moments; "
                "statistics.NormalDist quantiles; bisect histogram and independently tallied point coordinates",
                comparisons_passed=sum(checked.values()), checks=dict(sorted(checked.items())), xpt_shapes=sizes,
                main_raw_matches=n,bmi_raw_matches=m,successes=M,raw_preparation_flow=flow,
                max_covariance_difference=max_cov_error)
