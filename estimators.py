"""
Five estimators of 12 month cumulative mortality from the same cohort.

Only the first four are available to a real programme that does no tracing.
The fifth requires going out and finding people, which costs money, and the
point of the experiment is to work out how much of that is needed.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from simulate import person_month_frame, group_cumprod_lagged


def _design(X, month, months):
    """Design matrix for the censoring model: the recorded baseline
    covariates plus month as a categorical term, so the baseline dropout
    hazard is left unrestricted."""
    cols = [X] + [(month == m).astype(float).reshape(-1, 1)
                  for m in range(1, months)]
    return np.column_stack(cols)


def naive_km(coh):
    """
    Kaplan-Meier with loss to follow-up treated as non-informative censoring.

    This is the estimator in routine use. It assumes a patient who stops
    attending in month 4 has the same subsequent death risk as a patient who
    is still attending in month 4.
    """
    months = coh["months"]
    surv = 1.0
    for m in range(1, months + 1):
        at_risk = np.sum(coh["obs_month"] >= m)
        if at_risk == 0:
            break
        deaths = np.sum((coh["obs_month"] == m) & (coh["obs_status"] == 1))
        surv *= (1.0 - deaths / at_risk)
    return 1.0 - surv


def ltfu_assumed_alive(coh):
    """Count only the deaths the clinic saw. The implicit assumption behind a
    raw 'deaths divided by patients enrolled' figure."""
    return np.mean(coh["obs_status"] == 1)


def ltfu_assumed_dead(coh):
    """Treat everyone lost as dead. The pessimistic bound, reported alongside
    the optimistic one in sensitivity analyses."""
    return np.mean((coh["obs_status"] == 1) | coh["lost"])


def ipcw(coh, clip=20.0):
    """
    Inverse probability of censoring weighting using recorded covariates.

    A model for the monthly dropout hazard is fitted on baseline CD4, WHO
    stage and month, and each person-month still under observation is
    up-weighted by the inverse of its probability of having remained
    uncensored. This is the standard correction and it is valid when dropout
    is independent of death given the covariates in the model.

    It is included here precisely because that condition fails in this
    simulation by construction, and the question is how much of the bias it
    removes anyway.
    """
    months = coh["months"]
    pid, month, Xrow, dropped, died = person_month_frame(coh)

    X = _design(Xrow, month, months)
    model = LogisticRegression(max_iter=2000, C=1e6)
    model.fit(X, dropped)
    h_c = model.predict_proba(X)[:, 1]

    # Cumulative probability of remaining uncensored, per person-month.
    lengths = coh["obs_month"].astype(int)
    prev = group_cumprod_lagged(pid, 1.0 - h_c, lengths)
    weight = np.clip(1.0 / np.maximum(prev, 1e-8), 0.0, clip)

    surv = 1.0
    for m in range(1, months + 1):
        sel = month == m
        if not np.any(sel):
            break
        w_at_risk = weight[sel].sum()
        if w_at_risk <= 0:
            break
        w_deaths = weight[sel][died[sel] == 1].sum()
        surv *= (1.0 - w_deaths / w_at_risk)
    return 1.0 - surv


def double_sampling(coh, fraction, rng):
    """
    Trace a random sample of the patients who were lost, establish their true
    12 month status, and reweight them to stand for all of the lost.

    `fraction` is the share of lost patients traced. Tracing is assumed to
    succeed, which is generous; see the limitations section of the README.
    """
    lost_idx = np.flatnonzero(coh["lost"])
    n_lost = lost_idx.size
    n = coh["n"]
    deaths_seen = int(np.sum(coh["obs_status"] == 1))

    if n_lost == 0:
        return deaths_seen / n

    n_trace = int(round(fraction * n_lost))
    if n_trace < 1:
        return np.nan

    traced = rng.choice(lost_idx, size=n_trace, replace=False)
    dead_among_traced = coh["died_true"][traced].mean()
    return (deaths_seen + n_lost * dead_among_traced) / n


def oracle_ipcw(coh, clip=20.0):
    """
    IPCW with the unobserved frailty added to the censoring model.

    Not available in practice. It is here as a diagnostic: if this one is
    close to the truth and the ordinary IPCW is not, the residual bias is
    attributable to the missing covariate rather than to the weighting
    machinery.
    """
    months = coh["months"]
    pid, month, Xrow, dropped, died = person_month_frame(coh)
    X = np.column_stack([_design(Xrow, month, months), coh["frailty"][pid]])
    model = LogisticRegression(max_iter=2000, C=1e6)
    model.fit(X, dropped)
    h_c = model.predict_proba(X)[:, 1]

    lengths = coh["obs_month"].astype(int)
    prev = group_cumprod_lagged(pid, 1.0 - h_c, lengths)
    weight = np.clip(1.0 / np.maximum(prev, 1e-8), 0.0, clip)

    surv = 1.0
    for m in range(1, months + 1):
        sel = month == m
        if not np.any(sel):
            break
        w_at_risk = weight[sel].sum()
        if w_at_risk <= 0:
            break
        w_deaths = weight[sel][died[sel] == 1].sum()
        surv *= (1.0 - w_deaths / w_at_risk)
    return 1.0 - surv
