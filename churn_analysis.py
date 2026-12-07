"""
Customer churn analysis
=======================

Usage:
    python churn_analysis.py customer_churn_clean.csv output_dir

Input: the cleaned dataset produced by clean_churn_data.py.
Output (in output_dir):
    metrics.json           every number used in the report
    segment_churn.csv      churn rate by every segment
    drivers.csv            logistic-regression odds ratios
    fig_*.png              charts (bar plots, boxplots, heatmaps)

Definitions
  Churn rate        churned customers / all customers
  MRR               sum of monthly charges across all customers (pre-churn base)
  MRR loss          sum of monthly charges of churned customers
  Monthly churn     churned customers / total customer-months observed (sum of tenure).
                    This converts a one-off snapshot into a per-month rate.
  Expected lifetime 1 / monthly churn (months)
  CLV               ARPU x expected lifetime   (revenue-based; no margin data available)

Needs: pandas, numpy, scipy, matplotlib.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, norm

# ---------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
BLUE_RAMP = ["#f2f7fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200,
})


def pct(x):
    return f"{x * 100:.1f}%"


def inr(x):
    return f"₹{x:,.0f}"


# ---------------------------------------------------------------- data
def load(path):
    df = pd.read_csv(path)
    df["churned"] = (df["churn"] == "Yes").astype(int)
    df["tenure_band"] = pd.cut(df.tenure_months, [-1, 6, 12, 24, 48, 72],
                               labels=["0–6", "7–12", "13–24", "25–48", "49–72"])
    df["ticket_band"] = pd.cut(df.support_tickets, [-1, 0, 1, 2, 3, 99],
                               labels=["0", "1", "2", "3", "4+"])
    df["late_band"] = pd.cut(df.late_payments, [-1, 0, 1, 2, 99], labels=["0", "1", "2", "3+"])
    df["age_band"] = pd.cut(df.age, [17, 25, 35, 45, 55, 99],
                            labels=["18–25", "26–35", "36–45", "46–55", "56+"])
    return df


# ---------------------------------------------------------------- metrics
def headline_metrics(df):
    n, churners = len(df), int(df.churned.sum())
    mrr = df.monthly_charges_inr.sum()
    mrr_lost = df.loc[df.churned == 1, "monthly_charges_inr"].sum()
    exposure = df.tenure_months.sum()
    monthly_churn = churners / exposure
    arpu = df.monthly_charges_inr.mean()
    lifetime = 1 / monthly_churn
    m = {
        "customers": n, "churned": churners, "retained": n - churners,
        "churn_rate": churners / n,
        "mrr_total": mrr, "mrr_lost": mrr_lost, "mrr_lost_share": mrr_lost / mrr,
        "annual_revenue_lost": mrr_lost * 12,
        "arpu": arpu, "customer_months": int(exposure),
        "monthly_churn_rate": monthly_churn, "expected_lifetime_months": lifetime,
        "clv": arpu * lifetime,
        "avg_total_charges_churned": df.loc[df.churned == 1, "total_charges_inr"].mean(),
        "avg_total_charges_retained": df.loc[df.churned == 0, "total_charges_inr"].mean(),
    }
    # CLV and MRR loss by segment
    seg = {}
    for col in ["contract_type", "subscription_type"]:
        rows = {}
        for k, g in df.groupby(col):
            mc = g.churned.sum() / g.tenure_months.sum()
            rows[k] = {
                "customers": len(g), "churn_rate": g.churned.mean(),
                "arpu": g.monthly_charges_inr.mean(), "monthly_churn_rate": mc,
                "expected_lifetime_months": 1 / mc, "clv": g.monthly_charges_inr.mean() / mc,
                "mrr_lost": g.loc[g.churned == 1, "monthly_charges_inr"].sum(),
            }
        seg[col] = rows
    m["by_segment"] = seg
    # Revenue at risk: still-active customers with the high-risk profile
    risk = df[(df.churned == 0) & (df.contract_type == "Month-to-Month")
              & ((df.late_payments >= 2) | (df.support_tickets >= 3))]
    m["at_risk_customers"] = len(risk)
    m["at_risk_mrr"] = risk.monthly_charges_inr.sum()
    return m


def segment_table(df):
    cols = {"contract_type": "Contract type", "tenure_band": "Tenure (months)",
            "payment_method": "Payment method", "auto_pay": "AutoPay",
            "late_band": "Late payments", "ticket_band": "Support tickets",
            "subscription_type": "Plan", "region": "Region", "age_band": "Age"}
    out = []
    for col, label in cols.items():
        g = df.groupby(col, observed=True).agg(customers=("churned", "size"),
                                               churned=("churned", "sum"),
                                               churn_rate=("churned", "mean"),
                                               mrr_lost=("monthly_charges_inr",
                                                         lambda s: s[df.loc[s.index, "churned"] == 1].sum()))
        p = chi2_contingency(pd.crosstab(df[col], df.churned))[1]
        for k, r in g.iterrows():
            out.append({"dimension": label, "segment": str(k), **r.to_dict(), "chi2_p": p})
    return pd.DataFrame(out)


def numeric_comparison(df):
    rows = []
    for c in ["tenure_months", "monthly_charges_inr", "total_charges_inr",
              "support_tickets", "late_payments", "age"]:
        a, b = df.loc[df.churned == 1, c], df.loc[df.churned == 0, c]
        rows.append({"variable": c, "churned_mean": a.mean(), "retained_mean": b.mean(),
                     "mann_whitney_p": mannwhitneyu(a, b).pvalue})
    return pd.DataFrame(rows)


def logistic_drivers(df):
    """Plain Newton-Raphson logistic regression so no extra package is needed."""
    X = pd.DataFrame({
        "Month-to-Month contract (vs Two Year)": (df.contract_type == "Month-to-Month").astype(float),
        "One Year contract (vs Two Year)": (df.contract_type == "One Year").astype(float),
        "Tenure (+12 months)": df.tenure_months / 12,
        "Support tickets (+1)": df.support_tickets.astype(float),
        "Late payments (+1)": df.late_payments.astype(float),
        "AutoPay on": (df.auto_pay == "Yes").astype(float),
        "Pays by UPI (vs Card)": (df.payment_method == "UPI").astype(float),
        "Pays by Wallet (vs Card)": (df.payment_method == "Wallet").astype(float),
        "Pays by Net Banking (vs Card)": (df.payment_method == "Net Banking").astype(float),
        "Pro plan (vs Basic)": (df.subscription_type == "Pro").astype(float),
        "Standard plan (vs Basic)": (df.subscription_type == "Standard").astype(float),
        "Age (+10 years)": df.age / 10,
    })
    A = np.column_stack([np.ones(len(X)), X.values])
    y = df.churned.values.astype(float)
    beta = np.zeros(A.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-A @ beta))
        W = p * (1 - p)
        H = A.T @ (A * W[:, None])
        step = np.linalg.solve(H, A.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    z = beta / se
    res = pd.DataFrame({"driver": ["Intercept"] + list(X.columns), "coef": beta, "se": se,
                        "odds_ratio": np.exp(beta), "ci_low": np.exp(beta - 1.96 * se),
                        "ci_high": np.exp(beta + 1.96 * se), "p_value": 2 * norm.sf(np.abs(z))})
    p = 1 / (1 + np.exp(-A @ beta))
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = len(y) * (y.mean() * np.log(y.mean()) + (1 - y.mean()) * np.log(1 - y.mean()))
    # AUC via rank statistic
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return res[res.driver != "Intercept"].reset_index(drop=True), {"pseudo_r2": 1 - ll / ll0, "auc": auc}


# ---------------------------------------------------------------- charts
def bar_rates(ax, labels, rates, counts, baseline, title, highlight=None, base_label=False):
    x = np.arange(len(labels))
    colors = [BLUE] * len(labels)
    if highlight is not None:
        colors = ["#9dc8f7"] * len(labels)
        for i in highlight:
            colors[i] = BLUE
    ax.bar(x, rates, width=0.6, color=colors, zorder=2)
    ax.axhline(baseline, color=INK2, lw=1, ls=(0, (4, 3)), zorder=3)
    if base_label:
        ax.text(len(labels) - 0.5, baseline + 0.015, f"Overall {pct(baseline)}", ha="right",
                va="bottom", color=INK2, fontsize=8.5)
    for i, (r, n) in enumerate(zip(rates, counts)):
        ax.text(i, r + 0.012, pct(r), ha="center", va="bottom", fontsize=9.5, color=INK,
                fontweight="bold", zorder=4,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, counts)], fontsize=9)
    ax.set_ylim(0, max(max(rates), baseline) * 1.22)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_ylabel("Churn rate")
    ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=False)


def save(fig, out, name, base=None):
    if base is not None:
        fig.text(0.99, 0.01, f"Dashed line = overall churn rate ({pct(base)})", ha="right",
                 va="bottom", fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)


def make_charts(df, m, drivers, out):
    base = m["churn_rate"]

    def grp(col):
        g = df.groupby(col, observed=True).churned.agg(["mean", "size"])
        return list(g.index.astype(str)), g["mean"].values, g["size"].values

    # 1. Contract
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    l, r, n = grp("contract_type")
    bar_rates(ax, l, r, n, base, "Churn rate by contract type", highlight=[0])
    save(fig, out, "fig_contract.png", base)

    # 2. Tenure
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    l, r, n = grp("tenure_band")
    bar_rates(ax, l, r, n, base, "Churn rate by tenure (months)", highlight=[0])
    save(fig, out, "fig_tenure.png", base)

    # 3. Payment method
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    l, r, n = grp("payment_method")
    bar_rates(ax, l, r, n, base, "Churn rate by payment method")
    save(fig, out, "fig_payment.png", base)

    # 4. Behaviour: late payments and support tickets
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    l, r, n = grp("late_band")
    bar_rates(axes[0], l, r, n, base, "By late payments", base_label=False)
    l, r, n = grp("ticket_band")
    bar_rates(axes[1], l, r, n, base, "By support tickets", base_label=False)
    axes[1].set_ylabel("")
    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for a in axes:
        a.set_ylim(0, ymax)
    save(fig, out, "fig_behaviour.png", base)

    # 5. Boxplots
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3))
    for ax, (col, title, fmt) in zip(axes, [
            ("tenure_months", "Tenure (months)", None),
            ("monthly_charges_inr", "Monthly charge (₹)", None),
            ("total_charges_inr", "Total charges (₹ '000)", 1000)]):
        data = [df.loc[df.churned == 0, col], df.loc[df.churned == 1, col]]
        if fmt:
            data = [d / fmt for d in data]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops=dict(color="white", lw=2),
                        whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                        flierprops=dict(marker="o", ms=3, mfc=INK2, mec="none", alpha=0.5))
        for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
            patch.set(facecolor=c, edgecolor=c)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Retained", "Churned"])
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
    save(fig, out, "fig_boxplots.png")

    # 6. Heatmaps
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)

    def heat(ax, rows, cols, title, row_order=None):
        t = df.pivot_table(index=rows, columns=cols, values="churned", aggfunc="mean", observed=True)
        c = df.pivot_table(index=rows, columns=cols, values="churned", aggfunc="size", observed=True)
        if row_order:
            t, c = t.loc[row_order], c.loc[row_order]
        im = ax.imshow(t.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v, k = t.values[i, j], c.values[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, f"{v * 100:.0f}%\nn={int(k)}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.5 else INK)
        ax.set_xticks(range(t.shape[1]))
        ax.set_xticklabels(t.columns.astype(str), fontsize=9)
        ax.set_yticks(range(t.shape[0]))
        ax.set_yticklabels(t.index.astype(str), fontsize=9)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=8, fontsize=11)
        return im

    order = ["Month-to-Month", "One Year", "Two Year"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [5, 4]})
    heat(axes[0], "contract_type", "tenure_band", "Contract × tenure (months)", order)
    im = heat(axes[1], "contract_type", "late_band", "Contract × late payments", order)
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    cb.outline.set_visible(False)
    cb.set_label("Churn rate", color=INK2)
    fig.savefig(out / "fig_heatmap.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # 7. Correlation heatmap (diverging)
    num = df[["churned", "tenure_months", "monthly_charges_inr", "total_charges_inr",
              "support_tickets", "late_payments", "age"]].copy()
    num["month_to_month"] = (df.contract_type == "Month-to-Month").astype(int)
    num["auto_pay"] = (df.auto_pay == "Yes").astype(int)
    names = ["Churned", "Tenure", "Monthly charge", "Total charges", "Support tickets",
             "Late payments", "Age", "Month-to-Month", "AutoPay"]
    corr = num.corr().values
    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f18a59", "#c4401a"])
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    im = ax.imshow(corr, cmap=div, vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(corr[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Correlation matrix (Pearson)", pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    save(fig, out, "fig_correlation.png")

    # 8. Driver odds ratios
    d = drivers.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = np.arange(len(d))
    sig = d.p_value < 0.05
    for yi, (_, r) in zip(y, d.iterrows()):
        c = (ORANGE if r.odds_ratio > 1 else BLUE) if r.p_value < 0.05 else "#c2c2c2"
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r.odds_ratio, yi, "o", ms=8, color=c, mec="white", mew=2, zorder=3)
        ax.text(max(r.ci_high, r.odds_ratio) * 1.08, yi,
                f"{r.odds_ratio:.2f}×" + ("" if r.p_value < 0.05 else "  (n.s.)"),
                va="center", fontsize=8.5, color=INK if r.p_value < 0.05 else INK2)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 14)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks(y)
    ax.set_yticklabels(d.driver, fontsize=8.5)
    ax.set_xlabel("Odds ratio (log scale, 95% CI)  —  >1 raises churn, <1 lowers it")
    ax.set_title("Churn drivers (logistic regression)", pad=10)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_drivers.png")


def main(in_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(in_path)
    m = headline_metrics(df)
    seg = segment_table(df)
    nums = numeric_comparison(df)
    drivers, fit = logistic_drivers(df)
    m["model_fit"] = fit
    seg.to_csv(out / "segment_churn.csv", index=False)
    drivers.to_csv(out / "drivers.csv", index=False)
    nums.to_csv(out / "numeric_comparison.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    make_charts(df, m, drivers, out)

    print(f"Customers {m['customers']}, churned {m['churned']} -> churn rate {pct(m['churn_rate'])}")
    print(f"MRR {inr(m['mrr_total'])}; lost {inr(m['mrr_lost'])} ({pct(m['mrr_lost_share'])}); "
          f"annualised {inr(m['annual_revenue_lost'])}")
    print(f"Monthly churn {pct(m['monthly_churn_rate'])}; lifetime {m['expected_lifetime_months']:.1f} mo; "
          f"ARPU {inr(m['arpu'])}; CLV {inr(m['clv'])}")
    print(f"At-risk active customers {m['at_risk_customers']}, MRR {inr(m['at_risk_mrr'])}")
    for col, rows in m["by_segment"].items():
        for k, r in rows.items():
            print(f"  {col}={k}: churn {pct(r['churn_rate'])}, monthly {pct(r['monthly_churn_rate'])}, "
                  f"life {r['expected_lifetime_months']:.0f} mo, CLV {inr(r['clv'])}, MRR lost {inr(r['mrr_lost'])}")
    print(drivers[["driver", "odds_ratio", "ci_low", "ci_high", "p_value"]].round(3).to_string())
    print(fit)
    print(nums.round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python churn_analysis.py <clean.csv> <output_dir>")
    main(sys.argv[1], sys.argv[2])
