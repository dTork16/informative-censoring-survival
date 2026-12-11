# When the people who disappear are the people who died

A survival analysis project about loss to follow-up in HIV treatment
programmes, built on real patient records from the ACTG 320 trial, and about
the gap between a mortality estimate that is defensible and one that is
correct.

The short version: the standard estimator understates mortality by about 44%,
the standard correction for it recovers roughly one percentage point of that,
and the only thing that works is sending someone out to find a sample of the
patients who stopped coming. This is a data collection problem wearing the
costume of a statistics problem.

![estimator comparison](figures/fig1_estimators.png)

## What this is about

Treatment programmes report how many of their patients are alive a year after
starting antiretroviral therapy. The number comes from a Kaplan-Meier
estimator, which treats patients who stop attending as censored. That assumes
a patient last seen in month 4 has the same onward risk of death as a patient
still attending in month 4.

In a well resourced setting that is tolerable. In a programme where an eighth
of the cohort disappears within a year, and where roughly half of those who
disappear turn out to have died, it is badly wrong, and wrong in one
direction only. Survival always looks better than it was.

What makes this worth a project rather than a complaint is the shape of the
problem. The bias does not come from a confounder a better model could adjust
away. It comes from the fact that for a large share of the cohort the outcome
was never recorded anywhere, and death is itself the reason the record stops.
No reweighting of observed data recovers information that was never
collected. That claim is easy to make and easy to get wrong, so this project
tests it in a setting where the right answer is known and checks which
methods find it.

## Where the data came from

This is a plasmode simulation. The covariates and their effects are taken
from a real clinical dataset, and only the thing being studied is imposed.
Being explicit about which is which is the point of the design.

**Real, from ACTG 320.** The AIDS Clinical Trials Group protocol 320 was a
randomised trial of three-drug against two-drug antiretroviral therapy,
reported by Hammer and colleagues in the *New England Journal of Medicine* in
1997. It enrolled 1,151 patients with CD4 counts of 200 cells per cubic
millimetre or below and followed them for up to 364 days, recording 96
deaths. The dataset ships inside `scikit-survival` and a copy is cached in
`data/actg320.csv`.

Two things come from it. Every simulated patient is a real patient's baseline
record, drawn with replacement from the 1,151, so the joint distribution of
CD4 count, age, Karnofsky score, prior zidovudine exposure, sex, injection
drug use and treatment arm is the real one, correlations included. And the
effect of each of those on the monthly hazard of death is fitted to the
trial's real outcomes rather than chosen:

| Covariate | Fitted hazard ratio |
|---|---|
| CD4 count, per 70 cells | 0.355 |
| Age, per 10 years | 1.256 |
| Karnofsky score, per 10 points | 0.571 |
| Female | 1.117 |
| Injection drug use | 1.117 |
| Three-drug arm | 0.510 |

The treatment coefficient is the useful check. ACTG 320's own headline result
was that the three-drug arm roughly halved progression and death, and the fit
recovers a hazard ratio of 0.51 without being told to. That is asserted in the
test suite.

**Imposed.** Three things are constructed, because they have to be. A shift to
the death intercept, so twelve month mortality matches sub-Saharan treatment
programmes rather than a North American trial population. An unobserved
frailty entering both hazards. And the two mechanisms that turn a death into
a censored observation.

The reason the last one cannot be borrowed from real data is the whole
premise of the project. A real dataset cannot tell you what happened to the
patients it lost. That is the quantity of interest, it is unobservable by
construction, and it is why the literature argues about it and why tracing
studies have to go out and physically find people. Scoring estimators against
truth requires a world where the truth was generated. Everything that could
be borrowed from real data was.

**Calibrated against.** Mortality and loss to follow-up levels are tuned to
Brinkhof and colleagues, *Adjusting Mortality for Loss to Follow-Up: Analysis
of Five ART Programmes in Sub-Saharan Africa*, PLoS ONE 2010, 5(11):e14149,
from the IeDEA collaboration: 15,915 treatment-naive adults at five
programmes in Côte d'Ivoire, Kenya, Malawi and South Africa, with samples of
the lost patients traced.

| Quantity | Published | Here |
|---|---|---|
| Loss to follow-up at 12 months | 14.3% overall, 5.7% to 28.9% by programme | 13.0% |
| Naive 12 month mortality | 6.3% overall, 5.7% to 10.9% by programme | 7.3% |
| Mortality after correction | 10.2% to 16.9% | 13.0% (true value) |
| Mortality among those traced | about 46% | 47.2% |
| Ratio of corrected to naive | 1.27 to 1.79 | 1.78 |

Those targets are asserted in the tests so they cannot drift.

## The question

1. How far wrong is the estimate programmes actually report, and does the
   usual statistical correction fix it?
2. If not, how much tracing is needed before the corrected figure can be
   trusted? Tracing costs money and staff time, so the useful answer is a
   number.
3. How does this depend on how good the programme's death reporting already
   is?

## Methodology

### The two censoring mechanisms

**Death ascertainment.** A patient who dies while still enrolled has the death
reported with probability 0.60. The other 40% are recorded as having stopped
attending. In programmes without vital registration linkage this is the main
route by which mortality goes missing, and it is informative censoring in its
purest form, because the censoring event is the death.

**Shared frailty.** Disengagement while alive is driven partly by an
unrecorded characteristic that also raises mortality, standing for distance
from the clinic, transport cost, or severity not captured by the recorded
variables. So even patients who genuinely walked away were at higher risk
than those who stayed.

Neither is visible in the recorded covariates. That is the point.

### Estimators

| Estimator | What it assumes |
|---|---|
| Naive Kaplan-Meier | Patients lost have the same onward risk as those retained |
| LTFU assumed alive | Nobody who disappeared died |
| LTFU assumed dead | Everyone who disappeared died |
| IPCW on recorded covariates | Dropout is independent of death given the recorded baseline variables and month |
| IPCW including the frailty | Same, with the hidden characteristic supplied |
| Double sampling | A random share of the lost are traced and reweighted |

IPCW fits a logistic model for the monthly dropout hazard on the real
baseline covariates plus month, and up-weights each person-month under
observation by the inverse of its cumulative probability of remaining
uncensored. Weights are clipped at 20.

The oracle variant cannot be computed in practice and is a diagnostic. If the
ordinary version fails and the oracle succeeds, the problem is an omitted
variable. If the oracle fails too, the information is absent rather than
merely unadjusted, and that distinction is the core of the project.

### Experiments

Study 1 runs 200 cohorts of 3,000 patients and reports bias, empirical
standard error and RMSE. Study 2 reuses the same cohorts and varies the share
of lost patients traced from 5% to 100%. Study 3 sweeps death ascertainment
from 30% to 100% over 60 cohorts per level.

## Results

### The standard correction is cosmetic

True 12 month mortality is 13.0%. Over 200 cohorts:

| Estimator | Mean estimate | Relative bias | RMSE |
|---|---|---|---|
| LTFU assumed alive | 6.8% | -47.2% | 0.0614 |
| Naive Kaplan-Meier | 7.3% | -43.8% | 0.0569 |
| IPCW on recorded covariates | 7.5% | -42.2% | 0.0549 |
| IPCW including the frailty | 8.4% | -35.6% | 0.0464 |
| Tracing 25% of the lost | 13.0% | -0.1% | 0.0061 |
| LTFU assumed dead | 19.8% | +52.8% | 0.0687 |

IPCW on the recorded covariates moves the estimate from 7.29% to 7.50%. It
closes about four percent of a gap of nearly six percentage points, while
producing weights, diagnostics and the general appearance of having handled
the problem.

The oracle row is the more interesting one. Handed the hidden characteristic,
the estimate reaches only 8.4% and remains 36% below the truth. The residual
is the ascertainment mechanism, and no covariate fixes it, because those
patients are not misclassified on a covariate. Their outcome is missing.

Both bounding assumptions are available and both are useless. One is 47% too
low, the other 53% too high, and the interval between them is wide enough to
contain almost any policy conclusion.

### Tracing one patient in twenty removes the bias

![tracing budget](figures/fig2_tracing_budget.png)

| Share of lost traced | Patients traced | Bias (pp) | RMSE (pp) | RMSE against naive |
|---|---|---|---|---|
| 5% | 19 | -0.05 | 1.49 | 26% |
| 10% | 39 | -0.10 | 1.04 | 18% |
| 15% | 58 | +0.02 | 0.75 | 13% |
| 20% | 78 | +0.04 | 0.66 | 12% |
| 30% | 117 | 0.00 | 0.52 | 9% |
| 50% | 195 | +0.02 | 0.30 | 5% |
| 100% | 389 | 0.00 | 0.00 | 0% |

The bias is gone at the smallest fraction tested. Double sampling is unbiased
at any fraction, so everything above 5% buys precision rather than
correctness. Tracing 19 patients out of a cohort of 3,000 cuts total error to
a quarter of the naive estimator's, and tracing 78 cuts it to an eighth.

That is the practically useful result. The question a programme manager faces
is not whether tracing is a good idea in the abstract but whether an honest
mortality figure is worth a few days of fieldwork, and it costs far less than
the intuition suggests.

### Better death reporting shrinks the problem without solving it

![ascertainment](figures/fig3_ascertainment.png)

| Deaths ascertained | Naive bias | IPCW bias | Tracing 25% |
|---|---|---|---|
| 30% | -71.2% | -69.9% | -0.1% |
| 50% | -53.1% | -51.6% | -0.5% |
| 60% | -44.1% | -42.6% | -0.6% |
| 80% | -26.3% | -25.0% | -0.8% |
| 100% | -9.0% | -8.2% | -0.4% |

The gap between naive and IPCW is between one and one and a half percentage
points at every level, so the correction is not merely weak in the calibrated
scenario, it is weak across the whole range. And with perfect death reporting
the naive estimate is still 9% too low, because frailty-driven disengagement
remains. Fixing death registration would be enormously valuable and would
still leave a biased survival curve.

## Limitations

ACTG 320 is a North American randomised trial from 1996 and 1997, not a
sub-Saharan treatment programme. The covariate structure is real HIV patient
data at a comparable stage of disease, and the fitted effects are real, but
the population is not the one the conclusions are about. Mortality and loss
to follow-up levels are calibrated to the African programmes while the
covariate structure comes from the trial, and those two things do not come
from the same place. A version built on cohort data from the programmes
themselves would be better, and IeDEA will release such data on application.

Tracing is assumed to always succeed. Real tracing studies reach between half
and three quarters of those they look for, and the unreachable are plausibly
different again. The fractions here should be read as the share successfully
traced, not attempted.

The frailty is a single normal scalar entering both hazards linearly. Real
unmeasured heterogeneity will not be shaped like that, and a different shape
would change the oracle result in particular.

Twelve discrete monthly intervals is coarse, chosen so the censoring model is
a plain logistic regression and the whole thing runs in half a minute.
Continuous time with a Cox censoring model would be closer to practice and
should not change the direction of anything.

There is no competing risks structure. Transfers to other clinics are folded
into disengagement, which overstates mortality among the lost somewhat, since
a patient who moved is likelier alive than one who simply stopped attending.
The published tracing studies handle this by classifying outcomes among the
traced, which would be worth adding.

Finally, the headline conclusion is one the design makes easy to reach. The
simulation contains a mechanism weighting cannot fix, so finding that
weighting does not fix it is not a surprise. What the experiment adds is
magnitude: the correction recovers four percent of the gap rather than, say,
half of it, and an oracle correction still leaves thirty-six percent. Those
numbers were not obvious in advance, and they are why the recommendation is
tracing rather than better modelling.

## Conclusions

The reported survival of a treatment programme is partly a measurement of the
programme's record keeping. Where deaths go unascertained, the published
survival curve describes who remained visible, and reporting it without that
caveat makes programmes look better the worse their follow-up is.

The usual statistical remedy does not work, and it is worth being precise
about why. Inverse probability weighting assumes whatever drives dropout is
measured. When dropout is driven by the outcome itself, that assumption is
not approximately satisfied but structurally false, and the output still
looks entirely normal. Nothing in the weighted analysis reveals the failure.

A small amount of tracing resolves it. Five percent of the lost, 19 people in
a cohort of 3,000, removes the bias and cuts total error to a quarter. That
is the one intervention here with a good return, and it is fieldwork rather
than analysis.

The general lesson is the one worth carrying elsewhere. When an estimator's
assumption fails because data is absent rather than unadjusted, more
sophisticated modelling of the data you have cannot help, and the effort
belongs in collecting a small amount of the data you do not have.

## Running it

```bash
pip install -r requirements.txt
python realdata.py                # prints the fitted real effects
python experiment.py              # about 35 seconds, writes results/ and figures/
python -m pytest test_estimators.py -q
```

## Files

| File | Contents |
|---|---|
| `realdata.py` | Loads ACTG 320, fits the real mortality effects, caches the data |
| `simulate.py` | Draws real patients, imposes the two censoring mechanisms, holds ground truth |
| `estimators.py` | The six estimators |
| `experiment.py` | The three studies, tables and figures |
| `test_estimators.py` | 44 tests, including that the fit reproduces the trial result and that estimators recover truth when their assumptions hold |
| `data/actg320.csv` | Cached copy of the real trial data |
| `results/`, `figures/` | Output |

## References

Hammer SM, Squires KE, Hughes MD, et al. A controlled trial of two
nucleoside analogues plus indinavir in persons with human immunodeficiency
virus infection and CD4 cell counts of 200 per cubic millimeter or less.
*New England Journal of Medicine* 1997; 337(11): 725-733.

Brinkhof MWG, Spycher BD, Yiannoutsos C, et al. Adjusting Mortality for Loss
to Follow-Up: Analysis of Five ART Programmes in Sub-Saharan Africa. *PLoS
ONE* 2010; 5(11): e14149.
