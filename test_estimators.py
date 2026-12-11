"""
Test suite.

    python -m pytest test_estimators.py -q

The tests that matter most are the ones in TestRecoversTruthWhenItShould. An
experiment that shows an estimator failing is only worth reading if the same
estimator can be shown to succeed when its assumptions are met. Otherwise the
failure might just be a bug.
"""
import numpy as np
import pytest

from realdata import load_actg320, fit_mortality_model, FEATURES, describe
from simulate import (simulate_cohort, true_mortality, mortality_among_lost,
                      person_month_frame, group_cumprod_lagged)
from estimators import (naive_km, ltfu_assumed_alive, ltfu_assumed_dead,
                        ipcw, oracle_ipcw, double_sampling)

NO_COVARIATE_DROPOUT = {f: 0.0 for f in FEATURES}


class TestRealDataIsWhatItClaimsToBe:
    """ACTG 320 as published: 1,151 patients, 96 events, up to 364 days."""

    def test_dataset_dimensions(self):
        d = describe()
        assert d["n"] == 1151
        assert d["events"] == 96
        assert d["max_days"] == 364.0

    def test_cd4_distribution_matches_an_advanced_disease_population(self):
        df = load_actg320()
        assert 60 <= df.cd4.median() <= 90
        assert df.cd4.max() <= 400

    def test_fitted_treatment_effect_reproduces_the_trial_result(self):
        """ACTG 320 found the three-drug arm roughly halved progression and
        death. If the fit does not recover that, it is not reading the real
        structure."""
        coefs, _, _ = fit_mortality_model()
        assert 0.35 <= np.exp(coefs["tx"]) <= 0.70

    def test_fitted_cd4_effect_is_strongly_protective(self):
        coefs, _, _ = fit_mortality_model()
        assert np.exp(coefs["cd4s"]) < 0.6

    def test_covariate_pool_has_one_row_per_real_patient(self):
        _, _, pool = fit_mortality_model()
        assert pool.shape == (1151, len(FEATURES))

    def test_simulated_patients_are_drawn_from_the_real_records(self):
        _, _, pool = fit_mortality_model()
        coh = simulate_cohort(n=500, seed=9)
        real = {tuple(np.round(r, 8)) for r in pool.to_numpy()}
        for row in coh["X"][:200]:
            assert tuple(np.round(row, 8)) in real


class TestSimulationIsInternallyConsistent:

    def setup_method(self):
        self.coh = simulate_cohort(n=2000, seed=11)

    def test_observation_month_within_horizon(self):
        c = self.coh
        assert c["obs_month"].min() >= 1
        assert c["obs_month"].max() <= c["months"]

    def test_died_true_matches_death_month(self):
        c = self.coh
        assert np.array_equal(c["died_true"], c["death_month"] > 0)

    def test_observed_deaths_are_real_deaths(self):
        c = self.coh
        seen = c["obs_status"] == 1
        assert c["died_true"][seen].all()

    def test_observed_death_month_equals_true_death_month(self):
        c = self.coh
        seen = c["obs_status"] == 1
        assert np.array_equal(c["obs_month"][seen], c["death_month"][seen])

    def test_lost_and_observed_death_are_disjoint(self):
        c = self.coh
        assert not np.any(c["lost"] & (c["obs_status"] == 1))

    def test_lost_is_death_is_a_subset_of_lost(self):
        c = self.coh
        assert np.all(c["lost_is_death"] <= c["lost"])

    def test_every_patient_is_in_exactly_one_category(self):
        c = self.coh
        seen_death = c["obs_status"] == 1
        admin = ~seen_death & ~c["lost"]
        assert (seen_death.sum() + c["lost"].sum() + admin.sum()) == c["n"]

    def test_administratively_censored_patients_are_followed_to_the_end(self):
        c = self.coh
        admin = (c["obs_status"] == 0) & ~c["lost"]
        assert np.all(c["obs_month"][admin] == c["months"])

    def test_same_seed_gives_same_cohort(self):
        a = simulate_cohort(n=500, seed=4)
        b = simulate_cohort(n=500, seed=4)
        assert np.array_equal(a["obs_month"], b["obs_month"])
        assert np.array_equal(a["died_true"], b["died_true"])

    def test_different_seeds_give_different_cohorts(self):
        a = simulate_cohort(n=500, seed=4)
        b = simulate_cohort(n=500, seed=5)
        assert not np.array_equal(a["obs_month"], b["obs_month"])


class TestCalibrationMatchesPublishedCohorts:
    """The simulation is calibrated against Brinkhof et al. 2010, which
    reported 14.3% loss to follow-up and mortality near 46% among the lost."""

    def setup_method(self):
        self.coh = simulate_cohort(n=20000, seed=77)

    def test_loss_to_follow_up_in_published_range(self):
        assert 0.08 <= self.coh["lost"].mean() <= 0.22

    def test_mortality_among_lost_in_published_range(self):
        assert 0.35 <= mortality_among_lost(self.coh) <= 0.55

    def test_naive_estimate_in_published_range(self):
        assert 0.05 <= naive_km(self.coh) <= 0.11

    def test_true_mortality_in_published_adjusted_range(self):
        assert 0.10 <= true_mortality(self.coh) <= 0.17


class TestRecoversTruthWhenItShould:
    """Remove the two mechanisms and the standard estimators must become
    unbiased. If they do not, the headline result is a bug, not a finding."""

    def test_naive_km_unbiased_under_fully_random_censoring(self):
        coh = simulate_cohort(n=40000, p_ascertain=1.0, frailty_drop=0.0,
                              dropout_coefs=NO_COVARIATE_DROPOUT, seed=21)
        assert abs(naive_km(coh) - true_mortality(coh)) < 0.01

    def test_ipcw_unbiased_under_fully_random_censoring(self):
        coh = simulate_cohort(n=40000, p_ascertain=1.0, frailty_drop=0.0,
                              dropout_coefs=NO_COVARIATE_DROPOUT, seed=22)
        assert abs(ipcw(coh) - true_mortality(coh)) < 0.01

    def test_ipcw_beats_naive_when_dropout_depends_only_on_covariates(self):
        """Censoring informative through recorded covariates alone is the
        case IPCW is designed for, so it should close most of the gap."""
        coh = simulate_cohort(n=40000, p_ascertain=1.0, frailty_drop=0.0,
                              base_drop=-4.1, seed=23)
        t = true_mortality(coh)
        assert abs(ipcw(coh) - t) < abs(naive_km(coh) - t)

    def test_no_censoring_means_every_estimator_agrees(self):
        coh = simulate_cohort(n=8000, p_ascertain=1.0, frailty_drop=0.0,
                              dropout_coefs=NO_COVARIATE_DROPOUT,
                              base_drop=-30.0, seed=24)
        assert coh["lost"].sum() == 0
        t = true_mortality(coh)
        assert abs(naive_km(coh) - t) < 1e-9
        assert abs(ltfu_assumed_alive(coh) - t) < 1e-9
        assert abs(ltfu_assumed_dead(coh) - t) < 1e-9


class TestBoundsAndOrdering:

    def setup_method(self):
        self.coh = simulate_cohort(n=4000, seed=31)

    def test_all_estimates_are_probabilities(self):
        c = self.coh
        for est in (naive_km(c), ltfu_assumed_alive(c), ltfu_assumed_dead(c),
                    ipcw(c), oracle_ipcw(c)):
            assert 0.0 <= est <= 1.0

    def test_assumed_dead_brackets_the_truth_from_above(self):
        c = self.coh
        assert ltfu_assumed_dead(c) >= true_mortality(c)

    def test_assumed_alive_brackets_the_truth_from_below(self):
        c = self.coh
        assert ltfu_assumed_alive(c) <= true_mortality(c)

    def test_naive_km_underestimates(self):
        c = self.coh
        assert naive_km(c) < true_mortality(c)

    def test_oracle_ipcw_is_no_worse_than_plain_ipcw(self):
        c = self.coh
        t = true_mortality(c)
        assert abs(oracle_ipcw(c) - t) <= abs(ipcw(c) - t) + 1e-9


class TestDoubleSampling:

    def setup_method(self):
        self.coh = simulate_cohort(n=4000, seed=41)
        self.rng = np.random.default_rng(0)

    def test_full_tracing_recovers_the_truth_exactly(self):
        est = double_sampling(self.coh, 1.0, self.rng)
        assert abs(est - true_mortality(self.coh)) < 1e-12

    def test_unbiased_across_repeated_samples(self):
        t = true_mortality(self.coh)
        draws = [double_sampling(self.coh, 0.2, self.rng) for _ in range(400)]
        assert abs(np.mean(draws) - t) < 0.004

    def test_variance_falls_as_more_are_traced(self):
        lo = np.std([double_sampling(self.coh, 0.1, self.rng)
                     for _ in range(300)])
        hi = np.std([double_sampling(self.coh, 0.6, self.rng)
                     for _ in range(300)])
        assert hi < lo

    def test_returns_nan_when_nobody_is_traced(self):
        assert np.isnan(double_sampling(self.coh, 0.0, self.rng))

    def test_handles_a_cohort_with_no_losses(self):
        coh = simulate_cohort(n=2000, p_ascertain=1.0, frailty_drop=0.0,
                              dropout_coefs=NO_COVARIATE_DROPOUT,
                              base_drop=-30.0, seed=42)
        est = double_sampling(coh, 0.5, self.rng)
        assert abs(est - true_mortality(coh)) < 1e-9


class TestPersonMonthExpansion:

    def test_row_count_equals_total_follow_up(self):
        coh = simulate_cohort(n=600, seed=51)
        pid, month, Xrow, dropped, died = person_month_frame(coh)
        assert len(pid) == coh["obs_month"].sum()

    def test_each_patient_has_consecutive_months_from_one(self):
        coh = simulate_cohort(n=300, seed=52)
        pid, month, *_ = person_month_frame(coh)
        for i in np.unique(pid)[:40]:
            m = month[pid == i]
            assert np.array_equal(m, np.arange(1, coh["obs_month"][i] + 1))

    def test_event_flags_fall_on_the_last_row_only(self):
        coh = simulate_cohort(n=600, seed=53)
        pid, month, Xrow, dropped, died = person_month_frame(coh)
        assert died.sum() == int(np.sum(coh["obs_status"] == 1))
        assert dropped.sum() == int(coh["lost"].sum())

    def test_covariates_are_carried_through_unchanged(self):
        coh = simulate_cohort(n=400, seed=54)
        pid, month, Xrow, *_ = person_month_frame(coh)
        assert np.array_equal(Xrow, coh["X"][pid])


class TestGroupCumprod:

    def test_matches_a_direct_loop(self):
        lengths = np.array([3, 1, 4])
        pid = np.repeat(np.arange(3), lengths)
        values = np.array([0.9, 0.8, 0.7, 0.5, 0.95, 0.9, 0.85, 0.8])
        got = group_cumprod_lagged(pid, values, lengths)
        want = []
        for i, L in enumerate(lengths):
            running = 1.0
            for k in range(L):
                want.append(running)
                running *= values[pid == i][k]
        assert np.allclose(got, np.array(want))

    def test_first_row_of_each_group_is_one(self):
        lengths = np.array([2, 5, 1])
        pid = np.repeat(np.arange(3), lengths)
        values = np.full(lengths.sum(), 0.7)
        got = group_cumprod_lagged(pid, values, lengths)
        starts = np.cumsum(lengths) - lengths
        assert np.allclose(got[starts], 1.0)


class TestTheHeadlineResult:
    """The claims the README makes, asserted so they cannot rot silently."""

    def setup_method(self):
        self.coh = simulate_cohort(n=20000, seed=61)
        self.truth = true_mortality(self.coh)

    def test_naive_km_understates_mortality_by_at_least_a_third(self):
        assert naive_km(self.coh) < 0.67 * self.truth

    def test_ipcw_on_recorded_covariates_barely_helps(self):
        gap_naive = self.truth - naive_km(self.coh)
        gap_ipcw = self.truth - ipcw(self.coh)
        assert gap_ipcw > 0.9 * gap_naive

    def test_even_the_oracle_leaves_most_of_the_gap(self):
        gap_naive = self.truth - naive_km(self.coh)
        gap_oracle = self.truth - oracle_ipcw(self.coh)
        assert gap_oracle > 0.5 * gap_naive

    def test_tracing_one_in_twenty_removes_most_of_the_error(self):
        rng = np.random.default_rng(3)
        draws = [double_sampling(self.coh, 0.05, rng) for _ in range(300)]
        rmse_traced = np.sqrt(np.mean((np.array(draws) - self.truth) ** 2))
        assert rmse_traced < 0.5 * (self.truth - naive_km(self.coh))
