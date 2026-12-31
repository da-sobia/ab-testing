"""Statistical tests for two-group experiments."""
import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize


class ABTestAnalyzer:
    """All differences are reported as B minus A."""

    def __init__(self, alpha: float = 0.05):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha

    @staticmethod
    def _clean(x):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        if len(x) < 2:
            raise ValueError("each group needs at least two observations")
        return x

    def _result(self, statistic, p, **extra):
        return {"statistic": float(statistic), "p_value": float(p),
                "significant": bool(p < self.alpha), **extra}

    @staticmethod
    def cohens_d(a, b) -> float:
        a, b = np.asarray(a, float), np.asarray(b, float)
        pooled = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
        return float((b.mean() - a.mean()) / np.sqrt(pooled))

    def t_test(self, a, b, equal_var: bool = False):
        """Welch by default; equal_var=True gives Student's t-test."""
        a, b = self._clean(a), self._clean(b)
        res = stats.ttest_ind(b, a, equal_var=equal_var)
        ci = res.confidence_interval(1 - self.alpha)
        return self._result(res.statistic, res.pvalue, difference=float(b.mean() - a.mean()),
                            ci=(float(ci.low), float(ci.high)), cohens_d=self.cohens_d(a, b))

    def chi_square(self, success_a, n_a, success_b, n_b, correction: bool = True):
        if not (0 <= success_a <= n_a and 0 <= success_b <= n_b and min(n_a, n_b) > 0):
            raise ValueError("need 0 <= successes <= n and n > 0")
        table = [[success_a, n_a - success_a], [success_b, n_b - success_b]]
        res = stats.chi2_contingency(table, correction=correction)
        low, high = confint_proportions_2indep(success_b, n_b, success_a, n_a,
                                               method="wald", alpha=self.alpha)
        return self._result(res.statistic, res.pvalue, difference=success_b / n_b - success_a / n_a,
                            ci=(float(low), float(high)), min_expected=float(res.expected_freq.min()))

    def mann_whitney(self, a, b):
        a, b = self._clean(a), self._clean(b)
        res = stats.mannwhitneyu(b, a, alternative="two-sided")
        return self._result(res.statistic, res.pvalue,
                            rank_biserial=float(2 * res.statistic / (len(a) * len(b)) - 1))

    def bootstrap_ci(self, a, b, func=np.mean, n_boot: int = 5000, seed: int = 0):
        a, b, rng = self._clean(a), self._clean(b), np.random.default_rng(seed)
        diffs = np.array([func(rng.choice(b, len(b))) - func(rng.choice(a, len(a)))
                          for _ in range(n_boot)])
        low, high = np.quantile(diffs, [self.alpha / 2, 1 - self.alpha / 2])
        return {"difference": float(func(b) - func(a)), "ci": (float(low), float(high)),
                "distribution": diffs}

    def sample_size_means(self, effect_size, power=0.8) -> int:
        n = TTestIndPower().solve_power(effect_size=abs(effect_size), alpha=self.alpha, power=power)
        return int(np.ceil(n))

    def sample_size_proportions(self, p1, p2, power=0.8) -> int:
        h = abs(proportion_effectsize(p1, p2))
        return int(np.ceil(NormalIndPower().solve_power(effect_size=h, alpha=self.alpha, power=power)))

    def power_means(self, effect_size, n_per_group) -> float:
        return float(TTestIndPower().power(abs(effect_size), n_per_group, self.alpha))
