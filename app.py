import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

from ab_testing_core import ABTestAnalyzer

st.set_page_config(page_title="A/B testing toolkit", layout="wide")
st.title("A/B testing toolkit")
alpha = st.sidebar.slider("Significance level", 0.01, 0.10, 0.05, 0.01)
ab = ABTestAnalyzer(alpha)
upload, summary, conversion, power = st.tabs(["Upload CSV", "Summary statistics", "Conversion rates", "Sample size"])


def show(title, result):
    st.subheader(title)
    st.write({k: v for k, v in result.items() if k != "distribution"})


with upload:
    st.caption("CSV with a 'group' column (two values) and a numeric 'value' column. Demo data shown otherwise.")
    file = st.file_uploader("Experiment data", type="csv")
    if file:
        df = pd.read_csv(file)
    else:
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"group": ["A"] * 200 + ["B"] * 200,
                           "value": np.r_[rng.normal(70, 10, 200), rng.normal(73, 10, 200)]})
    try:
        groups = sorted(df.group.dropna().unique())
        if len(groups) != 2:
            raise ValueError("'group' must contain exactly two values")
        a, b = (pd.to_numeric(df.loc[df.group == g, "value"]).dropna() for g in groups)
        show(f"Welch t-test ({groups[1]} minus {groups[0]})", ab.t_test(a, b))
        show("Student t-test", ab.t_test(a, b, equal_var=True))
        show("Mann-Whitney U", ab.mann_whitney(a, b))
        boot = ab.bootstrap_ci(a, b)
        show("Bootstrap difference in means", boot)
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
        for g, x in zip(groups, (a, b)):
            sns.kdeplot(x, ax=left, label=str(g), fill=True)
        left.legend()
        sns.histplot(boot["distribution"], ax=right)
        for edge in boot["ci"]:
            right.axvline(edge, color="crimson", ls="--")
        st.pyplot(fig)
        plt.close(fig)
    except (AttributeError, KeyError, ValueError) as exc:
        st.error(f"Could not analyse this file: {exc}")

with summary:
    cols = st.columns(2)
    vals = [(c.number_input(f"Mean {g}", value=m), c.number_input(f"SD {g}", 0.01, value=10.0),
             c.number_input(f"n {g}", 2, value=100)) for c, g, m in zip(cols, "AB", (50.0, 53.0))]
    (m1, s1, n1), (m2, s2, n2) = vals
    res = stats.ttest_ind_from_stats(m2, s2, n2, m1, s1, n1, equal_var=False)
    v1, v2 = s1**2 / n1, s2**2 / n2
    se, dof = np.sqrt(v1 + v2), (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    half = stats.t.ppf(1 - alpha / 2, dof) * se
    d = (m2 - m1) / np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    st.write({"t": res.statistic, "p_value": res.pvalue, "cohens_d": d,
              "difference_ci": (m2 - m1 - half, m2 - m1 + half)})
    x = np.linspace(-5, 5, 400)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(x, stats.t.pdf(x, dof))
    crit = stats.t.ppf(1 - alpha / 2, dof)
    ax.fill_between(x, stats.t.pdf(x, dof), where=abs(x) > crit, alpha=0.3, label="rejection region")
    ax.axvline(np.clip(res.statistic, -5, 5), color="crimson", label="observed t")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with conversion:
    a, b = st.columns(2)
    n_a = a.number_input("Visitors A", 1, value=1000)
    x_a = a.number_input("Conversions A", 0, value=100)
    n_b = b.number_input("Visitors B", 1, value=1000)
    x_b = b.number_input("Conversions B", 0, value=130)
    try:
        show("Chi-square test", ab.chi_square(x_a, n_a, x_b, n_b))
    except ValueError as exc:
        st.error(str(exc))

with power:
    base = st.number_input("Baseline conversion rate", 0.001, 0.999, 0.10)
    target = st.number_input("Target conversion rate", 0.001, 0.999, 0.12)
    goal = st.slider("Power", 0.5, 0.99, 0.8)
    if base == target:
        st.info("Choose two different rates.")
    else:
        st.metric("Required per group (proportions)", f"{ab.sample_size_proportions(base, target, goal):,}")
    d = st.number_input("Cohen's d for a mean comparison", 0.01, 3.0, 0.3)
    st.metric("Required per group (means)", f"{ab.sample_size_means(d, goal):,}")
