<div align="center">

# 📊 Customer Insights — A Statistical Investigation

**Descriptive Statistics, Assumption Verification & Inferential Hypothesis Testing ($t$-Tests, One-Way ANOVA, Pearson Correlation) in Python**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/statistical_investigation.py)
[![SciPy](https://img.shields.io/badge/SciPy-Hypothesis%20Testing-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](notebooks/customer_insights_stats.ipynb)
[![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4C72B0?style=flat-square)](assets/06_correlation_heatmap.png)
[![Portfolio](https://img.shields.io/badge/Back%20to%20Profile-namitak2403--wq-181717?style=flat-square&logo=github)](https://github.com/namitak2403-wq)

</div>

---

## 📌 Project Overview

A rigorous statistical investigation of **`US_Customer_Insights_Dataset.csv`** (**10,675 transaction rows** across **1,000 unique customers** in **10 US states** and **5 education levels**). To prevent pseudoreplication / over-counting repeat transactions, the raw transactional table is first aggregated to a clean **one-row-per-customer** table (`1,000` rows × `10` columns) before running descriptive analysis, distribution diagnostics, assumption verification, and 4 formal hypothesis tests ($\alpha = 0.05$).

---

## 📋 Descriptive Summary (Customer-Level Table, $N = 1,000$)

- **Age:** Mean `~49 years` (range `18–80`, std `~18.2`), uniformly distributed across age groups
- **Monthly Spend:** Mean `$330.55` (median `$325.95`, std `$71.73`, range `$135–$594`) — **right-skewed** with high-spending upper outliers
- **Days Since Last Interaction:** Mean `100.3 days` (median `64 days`, std `112.4`, max `1,139 days`)
- **Demographics Mode:** `Male`, `Master` degree, `Married = No`

---

## 🧪 Hypothesis Testing Summary ($\alpha = 0.05$)

| Business Question | Statistical Test | Statistic | p-value | Decision | Key Finding |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Do males & females spend differently? | Independent $t$-test | $t = 0.143$ | `0.886` | **Fail to Reject $H_0$** | Male `$331.20` vs Female `$330.41` (`$0.79` diff) |
| Does education level impact spend? | One-Way ANOVA | $F = 0.553$ | `0.697` | **Fail to Reject $H_0$** | Tightly clustered (`$326.18` Associate to `$335.98` Master's) |
| Are older customers less active? | Pearson Correlation | $r = -0.004$ | `0.895` | **Fail to Reject $H_0$** | Zero linear correlation between age & engagement recency |
| Does spend vary significantly by state? | One-Way ANOVA | $F = 1.006$ | `0.433` | **Fail to Reject $H_0$** | Ohio (`$341.64`) to Texas (`$319.79`) spread is within sampling noise |

### 💡 Strategic Takeaway
At the 5% significance level, **none** of the static demographic traits (gender, education, age, state) significantly explain monthly spend or engagement recency. Marketing strategy should pivot **away from demographic targeting** toward **behavioral segmentation** and **VIP retention** for the right-skewed top 25% spending cohort (`>$375/month`).

---

## 📈 Visual Diagnostics

<p align="center">
  <img src="assets/01_age_and_spend_distributions.png" alt="Age and Monthly Spend Histograms & Boxplots" width="48%" />
  <img src="assets/06_correlation_heatmap.png" alt="Numeric Correlation Matrix Heatmap" width="48%" />
</p>
<p align="center">
  <img src="assets/04_spend_kde_by_education.png" alt="Spending KDE by Education Level" width="48%" />
  <img src="assets/05_spend_kde_by_marital_status.png" alt="Spending KDE by Marital Status" width="48%" />
</p>
<p align="center">
  <img src="assets/02_demographics_bar_charts.png" alt="Customer Counts by Gender, Education, and State" width="60%" />
  <img src="assets/03_age_vs_monthly_spend.png" alt="Scatterplot of Age vs Monthly Spend" width="36%" />
</p>

---

## 🗂️ Repository Structure

```text
customer-insights-statistical-analysis/
├── assets/
│   ├── 01_age_and_spend_distributions.png
│   ├── 02_demographics_bar_charts.png
│   ├── 03_age_vs_monthly_spend.png
│   ├── 04_spend_kde_by_education.png
│   ├── 05_spend_kde_by_marital_status.png
│   └── 06_correlation_heatmap.png
├── data/
│   └── US_Customer_Insights_Dataset.csv        # 10,675 transaction rows, 12 columns
├── notebooks/
│   └── customer_insights_stats.ipynb           # Full statistical walkthrough & assumptions
├── src/
│   └── statistical_investigation.py            # Standalone reproducible script
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run Locally

```bash
pip install -r requirements.txt
python src/statistical_investigation.py
```
Or open [`notebooks/customer_insights_stats.ipynb`](notebooks/customer_insights_stats.ipynb) in Jupyter.

---

<div align="center">
  <b>Author:</b> <a href="https://github.com/namitak2403-wq">Namita Kumari</a> · Data Analyst (Fresher) | SQL · Python · Excel · Power BI · Tableau · Gen AI for BI
</div>
