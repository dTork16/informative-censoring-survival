"""
Runs the three studies and writes results and figures.

    python experiment.py

Study 1  How far wrong each estimator is, over repeated cohorts.
Study 2  How much tracing is needed to recover an honest mortality figure.
Study 3  How the error depends on how many deaths the programme ascertains.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import simulate_cohort, true_mortality, mortality_among_lost
from estimators import (naive_km, ltfu_assumed_alive, ltfu_assumed_dead,
                        ipcw, oracle_ipcw, double_sampling)

N = 3000
REPS = 200
TRACE_FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
ASCERTAINMENT = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

OUT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(OUT, "results")
FIGURES = os.path.join(OUT, "figures")


def _summary(df, truth_col="truth"):
    rows = []
    for col in df.columns:
        if col == truth_col:
            continue
        err = df[col] - df[truth_col]
        rows.append(dict(estimator=col,
                         mean_estimate=df[col].mean(),
                         bias=err.mean(),
                         rel_bias_pct=100 * err.mean() / df[truth_col].mean(),
                         emp_se=df[col].std(ddof=1),
                         rmse=np.sqrt((err ** 2).mean())))
    return pd.DataFrame(rows)


def study1_estimator_comparison():
    print("Study 1: estimator comparison over %d cohorts" % REPS)
    rng = np.random.default_rng(2024)
    rec, descr = [], []
    for r in range(REPS):
        coh = simulate_cohort(n=N, seed=1000 + r)
        rec.append(dict(
            truth=true_mortality(coh),
            naive_km=naive_km(coh),
            ltfu_alive=ltfu_assumed_alive(coh),
            ltfu_dead=ltfu_assumed_dead(coh),
            ipcw_observed=ipcw(coh),
            ipcw_oracle=oracle_ipcw(coh),
            traced_25pct=double_sampling(coh, 0.25, rng),
        ))
        descr.append(dict(ltfu_rate=coh["lost"].mean(),
                          mort_among_lost=mortality_among_lost(coh)))
    df = pd.DataFrame(rec)
    cohort_desc = pd.DataFrame(descr)

    summ = _summary(df)
    df.to_csv(os.path.join(RESULTS, "study1_replicates.csv"), index=False)
    summ.to_csv(os.path.join(RESULTS, "study1_summary.csv"), index=False)

    print("  cohort: LTFU %.1f%%, mortality among lost %.1f%%, truth %.2f%%"
          % (100 * cohort_desc.ltfu_rate.mean(),
             100 * cohort_desc.mort_among_lost.mean(),
             100 * df.truth.mean()))
    print(summ.to_string(index=False,
                         float_format=lambda v: "%8.4f" % v))
    return df, summ, cohort_desc


def study2_tracing_budget():
    """Same cohorts, varying the share of lost patients traced."""
    print("\nStudy 2: tracing budget over %d cohorts" % REPS)
    rng = np.random.default_rng(99)
    rows = []
    for r in range(REPS):
        coh = simulate_cohort(n=N, seed=1000 + r)
        t = true_mortality(coh)
        base = dict(rep=r, truth=t, naive=naive_km(coh))
        for f in TRACE_FRACTIONS:
            est = double_sampling(coh, f, rng)
            rows.append(dict(base, fraction=f, estimate=est,
                             n_traced=int(round(f * coh["lost"].sum()))))
    df = pd.DataFrame(rows)
    df["error"] = df.estimate - df.truth

    curve = (df.groupby("fraction")
               .apply(lambda g: pd.Series(dict(
                   bias=g.error.mean(),
                   rmse=np.sqrt((g.error ** 2).mean()),
                   emp_se=g.estimate.std(ddof=1),
                   mean_traced=g.n_traced.mean())), include_groups=False)
               .reset_index())
    naive_rmse = np.sqrt(((df[df.fraction == TRACE_FRACTIONS[0]].naive
                           - df[df.fraction == TRACE_FRACTIONS[0]].truth) ** 2).mean())
    curve["rmse_vs_naive"] = curve.rmse / naive_rmse

    df.to_csv(os.path.join(RESULTS, "study2_replicates.csv"), index=False)
    curve.to_csv(os.path.join(RESULTS, "study2_curve.csv"), index=False)
    print("  naive RMSE %.4f" % naive_rmse)
    print(curve.to_string(index=False, float_format=lambda v: "%8.4f" % v))
    return df, curve, naive_rmse


def study3_ascertainment():
    """How the bias depends on how many deaths the programme records."""
    print("\nStudy 3: death ascertainment sweep")
    reps = 60
    rng = np.random.default_rng(5)
    rows = []
    for pa in ASCERTAINMENT:
        for r in range(reps):
            coh = simulate_cohort(n=N, p_ascertain=pa, seed=7000 + r)
            t = true_mortality(coh)
            rows.append(dict(p_ascertain=pa, truth=t,
                             naive_km=naive_km(coh),
                             ipcw_observed=ipcw(coh),
                             traced_25pct=double_sampling(coh, 0.25, rng),
                             ltfu_rate=coh["lost"].mean(),
                             mort_among_lost=mortality_among_lost(coh)))
    df = pd.DataFrame(rows)
    g = (df.groupby("p_ascertain")
           .agg(truth=("truth", "mean"),
                naive_km=("naive_km", "mean"),
                ipcw_observed=("ipcw_observed", "mean"),
                traced_25pct=("traced_25pct", "mean"),
                ltfu_rate=("ltfu_rate", "mean"),
                mort_among_lost=("mort_among_lost", "mean"))
           .reset_index())
    g["naive_rel_bias_pct"] = 100 * (g.naive_km - g.truth) / g.truth
    g["ipcw_rel_bias_pct"] = 100 * (g.ipcw_observed - g.truth) / g.truth
    g["traced_rel_bias_pct"] = 100 * (g.traced_25pct - g.truth) / g.truth

    df.to_csv(os.path.join(RESULTS, "study3_replicates.csv"), index=False)
    g.to_csv(os.path.join(RESULTS, "study3_summary.csv"), index=False)
    print(g.to_string(index=False, float_format=lambda v: "%8.4f" % v))
    return df, g


def make_figures(s1, s2curve, s3, naive_rmse):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: where each estimator lands
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    order = ["ltfu_alive", "naive_km", "ipcw_observed", "ipcw_oracle",
             "traced_25pct", "ltfu_dead"]
    labels = ["LTFU assumed\nalive", "Naive\nKaplan-Meier",
              "IPCW on recorded\ncovariates", "IPCW including\nthe hidden factor",
              "Tracing 25%\nof the lost", "LTFU assumed\ndead"]
    data = [100 * s1[c].values for c in order]
    try:
        bp = ax.boxplot(data, tick_labels=labels, showfliers=False,
                        widths=0.55, patch_artist=True)
    except TypeError:          # matplotlib < 3.9
        bp = ax.boxplot(data, labels=labels, showfliers=False,
                        widths=0.55, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfd8e3"); patch.set_edgecolor("#44546a")
    for med in bp["medians"]:
        med.set_color("#1f3c58"); med.set_linewidth(1.6)
    truth = 100 * s1.truth.mean()
    ax.axhline(truth, color="#b03a2e", lw=1.6, ls="--",
               label="true mortality %.1f%%" % truth)
    ax.set_ylabel("estimated 12 month mortality (%)")
    ax.set_title("Only tracing recovers the truth", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig1_estimators.png"))
    plt.close(fig)

    # Figure 2: tracing budget
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    a1.axhline(0, color="#999", lw=0.8)
    mcse = 100 * s2curve.emp_se / np.sqrt(REPS)
    a1.errorbar(100 * s2curve.fraction, 100 * s2curve.bias, yerr=2 * mcse,
                fmt="o", color="#1f3c58", ms=4, capsize=3, lw=1.2)
    a1.set_xlabel("share of lost patients traced (%)")
    a1.set_ylabel("bias in percentage points")
    a1.set_title("Bias, with 2 Monte Carlo standard errors", loc="left",
                 fontsize=10)
    a1.set_ylim(-0.35, 0.35)

    a2.plot(100 * s2curve.fraction, 100 * s2curve.rmse, "o-",
            color="#1f3c58", ms=4, label="tracing")
    a2.axhline(100 * naive_rmse, color="#b03a2e", ls="--", lw=1.5,
               label="naive Kaplan-Meier")
    a2.set_xlabel("share of lost patients traced (%)")
    a2.set_ylabel("RMSE in percentage points")
    a2.set_title("Total error", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig2_tracing_budget.png"))
    plt.close(fig)

    # Figure 3: ascertainment sensitivity
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(0, color="#999", lw=0.8)
    ax.plot(100 * s3.p_ascertain, s3.naive_rel_bias_pct, "o-",
            color="#b03a2e", ms=4, label="naive Kaplan-Meier")
    ax.plot(100 * s3.p_ascertain, s3.ipcw_rel_bias_pct, "s-",
            color="#c98a2e", ms=4, label="IPCW on recorded covariates")
    ax.plot(100 * s3.p_ascertain, s3.traced_rel_bias_pct, "^-",
            color="#1f3c58", ms=4, label="tracing 25% of the lost")
    ax.set_xlabel("share of deaths the programme ascertains (%)")
    ax.set_ylabel("relative bias (%)")
    ax.set_title("Weighting tracks ascertainment, it does not fix it",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig3_ascertainment.png"))
    plt.close(fig)
    print("\nfigures written to figures/")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    s1, _, _ = study1_estimator_comparison()
    _, curve, naive_rmse = study2_tracing_budget()
    _, s3 = study3_ascertainment()
    make_figures(s1, curve, s3, naive_rmse)


if __name__ == "__main__":
    main()
