"""
A plasmode simulation of an ART cohort with informative loss to follow-up.

Plasmode means the covariates and their effects are taken from real data and
only the thing under study is imposed. Here that split is:

  Real, from ACTG 320 (see realdata.py)
    the baseline records of 1,151 patients, resampled with replacement, so
    the joint distribution of CD4 count, age, Karnofsky score, prior
    zidovudine exposure, sex, injection drug use and treatment arm is the
    real one
    the effect of each of those on the monthly hazard of death, fitted to the
    trial's real outcomes

  Imposed
    an overall shift to the death intercept, so that twelve month mortality
    matches sub-Saharan treatment programmes rather than a North American
    trial population
    an unobserved frailty entering both hazards
    the two mechanisms that turn a death into a censored observation

The imposed parts are imposed because they have to be. A real dataset cannot
tell you what happened to the patients it lost, which is the entire quantity
of interest, so that part is constructed and everything else is borrowed.

Two mechanisms turn a death into a censored observation, and both are real
phenomena.

The first is death ascertainment. A patient who dies at home, and whose death
is never reported back to the clinic, does not appear in the register as a
death. They appear as somebody who stopped coming. In programmes without
vital registration linkage this is the dominant route by which mortality goes
missing, and it is informative censoring in its purest form, because the
censoring event is the death.

The second is a shared unobserved frailty that raises both the monthly hazard
of death and the monthly hazard of disengaging while still alive. A patient
who is sicker, poorer, or further from the clinic is both more likely to die
and more likely to stop attending, and no column records it.
"""
import numpy as np

from realdata import fit_mortality_model, FEATURES

MONTHS = 12

# Effects of the recorded covariates on disengagement. Unlike the mortality
# coefficients these are not estimated from anything, because the trial data
# contains no disengagement to estimate them from. They are set so that
# sicker and more marginalised patients are likelier to drop out, which is
# the direction every retention study reports.
DROPOUT_COEFS = {"cd4s": -0.35, "ages": -0.10, "karnofs": -0.25,
                 "sex": 0.00, "ivdrug": 0.35, "pzdvs": 0.00, "tx": 0.00}

_FIT_CACHE = {}


def _fit():
    if "fit" not in _FIT_CACHE:
        _FIT_CACHE["fit"] = fit_mortality_model()
    return _FIT_CACHE["fit"]


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_cohort(n=3000,
                    frailty_death=1.15,
                    frailty_drop=1.15,
                    mortality_shift=-0.25,
                    base_drop=-5.30,
                    p_ascertain=0.60,
                    dropout_coefs=None,
                    months=MONTHS,
                    seed=0):
    """
    Generate one ART cohort from real patient records.

    p_ascertain is the probability that a death occurring while the patient is
    still enrolled gets reported to the clinic. frailty_drop controls how much
    disengagement is driven by the same unrecorded characteristic that drives
    death. Setting p_ascertain to 1, frailty_drop to 0 and dropout_coefs to
    zeros makes censoring completely uninformative, which is the condition
    under which the standard estimators must be unbiased.

    Returns a dict. X holds the real covariate rows actually drawn, in the
    column order given by FEATURES. frailty is returned only so the
    experiment can run the oracle diagnostic; no practical estimator reads it.
    """
    rng = np.random.default_rng(seed)
    coefs, intercept, pool = _fit()
    dropout_coefs = DROPOUT_COEFS if dropout_coefs is None else dropout_coefs

    take = rng.integers(0, len(pool), size=n)
    X = pool.to_numpy()[take]

    beta_death = np.array([coefs[f] for f in FEATURES])
    beta_drop = np.array([dropout_coefs[f] for f in FEATURES])

    frailty = rng.normal(size=n)
    lp_death = intercept + mortality_shift + X @ beta_death + frailty_death * frailty
    lp_drop = base_drop + X @ beta_drop + frailty_drop * frailty

    h_death = _expit(lp_death)
    h_drop = _expit(lp_drop)

    death_month = np.zeros(n, dtype=int)
    drop_month = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    attending = np.ones(n, dtype=bool)

    for m in range(1, months + 1):
        drops = alive & attending & (rng.random(n) < h_drop)
        drop_month[drops] = m
        attending &= ~drops

        # Death is generated for everyone still alive, attending or not. This
        # is the counterfactual history the clinic never sees.
        dies = alive & (rng.random(n) < h_death)
        death_month[dies] = m
        alive &= ~dies

    died_true = death_month > 0

    # A death can only be reported by the clinic if the patient was still
    # enrolled when it happened.
    ascertained = died_true & attending & (rng.random(n) < p_ascertain)

    obs_month = np.full(n, months, dtype=int)
    obs_status = np.zeros(n, dtype=int)
    obs_month[ascertained] = death_month[ascertained]
    obs_status[ascertained] = 1

    disengaged = drop_month > 0
    unascertained_death = died_true & ~ascertained & ~disengaged
    lost = disengaged | unascertained_death
    obs_month[disengaged] = drop_month[disengaged]
    obs_month[unascertained_death] = death_month[unascertained_death]
    obs_status[lost] = 0

    return dict(X=X, features=list(FEATURES), frailty=frailty,
                death_month=death_month, drop_month=drop_month,
                obs_month=obs_month, obs_status=obs_status,
                lost=lost, lost_is_death=lost & died_true,
                died_true=died_true, months=months, n=n)


def true_mortality(coh):
    """Cumulative 12 month mortality, known only because this is a simulation."""
    return coh["died_true"].mean()


def mortality_among_lost(coh):
    """Share of the lost who were in fact dead by month 12. Tracing studies
    pooled across sub-Saharan programmes put this near 46%."""
    if coh["lost"].sum() == 0:
        return float("nan")
    return coh["died_true"][coh["lost"]].mean()


def person_month_frame(coh):
    """
    Expand to one row per person-month at risk, the shape the censoring model
    needs. Returns (pid, month, X_rows, dropped, died).
    """
    lengths = coh["obs_month"].astype(int)
    pid = np.repeat(np.arange(coh["n"]), lengths)
    offsets = np.cumsum(lengths) - lengths
    month = np.arange(lengths.sum()) - np.repeat(offsets, lengths) + 1

    last_row = month == coh["obs_month"][pid]
    died = (last_row & (coh["obs_status"][pid] == 1)).astype(int)
    dropped = (last_row & coh["lost"][pid]).astype(int)
    return pid, month, coh["X"][pid], dropped, died


def group_cumprod_lagged(pid, values, lengths):
    """
    For rows sorted by patient then month, the product of `values` over all
    earlier rows of the same patient, and 1.0 for a patient's first row.
    """
    log_v = np.log(np.clip(values, 1e-12, 1.0))
    cum = np.cumsum(log_v)
    offsets = np.cumsum(lengths) - lengths
    before_group = np.repeat(cum[offsets] - log_v[offsets], lengths)
    return np.exp((cum - before_group) - log_v)
