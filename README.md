# A/B testing and statistical inference toolkit

`ABTestAnalyzer` plus a web calculator. Differences are always B minus A.

## Methods
**Welch t-test** (default, unequal variances)

$$t=\frac{\bar x_B-\bar x_A}{\sqrt{s_A^2/n_A+s_B^2/n_B}},\qquad \nu=\frac{(s_A^2/n_A+s_B^2/n_B)^2}{\frac{(s_A^2/n_A)^2}{n_A-1}+\frac{(s_B^2/n_B)^2}{n_B-1}}$$

**Student t-test** pools the variance, $s_p^2=\frac{(n_A-1)s_A^2+(n_B-1)s_B^2}{n_A+n_B-2}$, with $n_A+n_B-2$ degrees of freedom.

**Cohen's d:** $d=(\bar x_B-\bar x_A)/s_p$.

**Chi-square:** $\chi^2=\sum (O-E)^2/E$, with Yates correction by default for 2x2 tables. Be cautious if any expected count is below 5. The interval for the rate difference is Wald.

**Mann-Whitney U:** $U_B=R_B-n_B(n_B+1)/2$; effect size is rank-biserial $2U_B/(n_An_B)-1$. It compares distributions, and only compares medians if the shapes match.

**Bootstrap:** resample each group with replacement 5,000 times and take the percentile interval of the difference.

**Sample size** (per group, normal approximation): $n\approx 2\left(\frac{z_{1-\alpha/2}+z_{1-\beta}}{d}\right)^2$. For proportions, use Cohen's $h=2\arcsin\sqrt{p_2}-2\arcsin\sqrt{p_1}$. The code solves power numerically with statsmodels.

## Good practice
Fix the sample size and primary metric before starting, do not stop on a significant peek, and correct for multiple comparisons. A p-value is not the probability that there is no effect.

## CSV format
Columns `group` (two values) and `value` (numeric). The first group alphabetically is A.

## Setup
Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Run from this folder.

```bash
streamlit run app.py
pytest
```

## Repository structure
```
ab_testing_core.py   app.py
tests/test_stats.py   conftest.py   requirements.txt   README.md
```
