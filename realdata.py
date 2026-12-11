"""
The real data the simulation is built on.

ACTG 320 was a randomised trial of three-drug versus two-drug antiretroviral
therapy, run by the AIDS Clinical Trials Group and reported by Hammer and
colleagues in the New England Journal of Medicine in 1997. It enrolled 1,151
patients with CD4 counts of 200 cells per cubic millimetre or less and
followed them for up to 364 days.

Two things are taken from it and nothing else is invented in their place:

  1. The covariate rows. Every simulated patient is a real patient's baseline
     record, drawn with replacement from the 1,151. That carries the real
     joint distribution of CD4 count, age, Karnofsky score, prior zidovudine
     exposure, sex and injection drug use, including whatever correlations
     exist between them.

  2. The effect of those covariates on dying. A discrete-time hazard model is
     fitted to the real outcomes and its coefficients are used to generate
     deaths. They are not chosen to make a point.

The fitted treatment coefficient reproduces the trial's own headline result,
a hazard ratio near 0.5 for the three-drug arm, which is a reasonable sign
that the fit is picking up the real structure rather than noise.

The dataset ships inside scikit-survival. A copy is cached to
data/actg320.csv on first use so that the repository is self-contained and
the numbers stay reproducible if the upstream package changes.
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "actg320.csv")

HORIZON = 12
DAYS_PER_MONTH = 30.44

# Centring and scaling constants, fixed here so that a coefficient means the
# same thing in the fitted model and in the simulation.
CD4_CENTRE, CD4_SCALE = 86.46, 70.0
AGE_CENTRE, AGE_SCALE = 38.65, 10.0
KARNOF_CENTRE, KARNOF_SCALE = 90.0, 10.0
PZDV_CENTRE, PZDV_SCALE = 30.0, 30.0

FEATURES = ["cd4s", "ages", "karnofs", "sex", "ivdrug", "pzdvs", "tx"]


def _from_package():
    from sksurv.datasets import load_aids
    X, y = load_aids()
    df = pd.DataFrame({
        "cd4": X.cd4.astype(float),
        "age": X.age.astype(float),
        "karnof": X.karnof.astype(int),
        "sex": (X.sex.astype(int) == 2).astype(int),       # 1 = female
        "ivdrug": (X.ivdrug.astype(int) == 2).astype(int),  # 1 = ever
        "priorzdv": X.priorzdv.astype(float),
        "tx": X.tx.astype(int),                             # 1 = three drug
        "time": y["time"].astype(float),
        "event": y["censor"].astype(int),
    })
    return df.reset_index(drop=True)


def load_actg320():
    """Return the real trial data, from the local cache if it exists."""
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE)
    df = _from_package()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def add_scaled(df):
    out = df.copy()
    out["cd4s"] = (out.cd4 - CD4_CENTRE) / CD4_SCALE
    out["ages"] = (out.age - AGE_CENTRE) / AGE_SCALE
    out["karnofs"] = (out.karnof - KARNOF_CENTRE) / KARNOF_SCALE
    out["pzdvs"] = (out.priorzdv - PZDV_CENTRE) / PZDV_SCALE
    return out


def _person_months(df):
    """Expand the real trial data to one row per patient-month at risk."""
    month_of_exit = (np.ceil(df.time.to_numpy() / DAYS_PER_MONTH)
                     .clip(1, HORIZON).astype(int))
    idx = np.repeat(np.arange(len(df)), month_of_exit)
    offsets = np.cumsum(month_of_exit) - month_of_exit
    month = np.arange(month_of_exit.sum()) - np.repeat(offsets, month_of_exit) + 1
    died = ((df.event.to_numpy()[idx] == 1) & (month == month_of_exit[idx]))
    pm = df.iloc[idx].reset_index(drop=True)
    pm["month"] = month
    pm["died"] = died.astype(int)
    return pm


def fit_mortality_model(df=None):
    """
    Fit the discrete-time hazard of death on the real outcomes.

    Returns (coefficients as a dict over FEATURES, intercept, covariate pool).
    The covariate pool is the scaled baseline table that the simulation draws
    patients from.
    """
    df = load_actg320() if df is None else df
    scaled = add_scaled(df)
    pm = _person_months(scaled)
    model = LogisticRegression(max_iter=3000, C=1e6)
    model.fit(pm[FEATURES].values, pm["died"].values)
    coefs = dict(zip(FEATURES, model.coef_[0]))
    return coefs, float(model.intercept_[0]), scaled[FEATURES].reset_index(drop=True)


def describe():
    df = load_actg320()
    return dict(n=len(df), events=int(df.event.sum()),
                event_rate=float(df.event.mean()),
                max_days=float(df.time.max()),
                cd4_median=float(df.cd4.median()),
                age_median=float(df.age.median()))


if __name__ == "__main__":
    print(describe())
    coefs, intercept, pool = fit_mortality_model()
    print("intercept %+.4f" % intercept)
    for k, v in coefs.items():
        print("  %-8s %+.4f  HR %.3f" % (k, v, np.exp(v)))
    print("covariate pool", pool.shape)
