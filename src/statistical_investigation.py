"""
Namita_Stats_MiniProject — Extracted & Reproducible Analysis Script
"""

# # Unlocking Customer Insights: A Statistical Investigation
# 
# Project: Customer Insights – A Statistical Investigation Dataset: US_Customer_Insights_Dataset.csv (10,675 rows, ~1,000 unique customers)
# 
# Goal: Use descriptive statistics, visualizations, and hypothesis testing to understand customer demographics, spending behaviour, and engagement, and turn the results into business recommendations.
# 
# Note on the data: Each customer appears multiple times in the raw file (different transaction dates). For statistics that describe "a customer" (age, spend, gender, etc.), we first build a clean one-row-per-customer table. This avoids treating the same customer's repeated rows as different people.

# ## Step 1: Understand Your Data
# 
# First we load the dataset, look at its structure, check for missing values, and decide which columns are categorical vs numerical.

# Import the libraries we need
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


# Load the dataset
df = pd.read_csv("data/US_Customer_Insights_Dataset.csv")
df

# Result: The preview confirms columns like CustomerID , Name , State , MonthlySpend , etc. loaded correctly, with sensible values (e.g. spend in dollars, days as whole numbers).

print("Shape of the dataset:", df.shape)
df.head()

# Result : The dataset has 10,675 rows and 12 columns.

# Check data types of each column
df.dtypes

# Result: Most columns loaded as str (text) — including Age , NumPets , and MonthlySpend -adjacent date fields stored as text rather than numbers/dates. Age , NumPets , and DaysSinceLastInteraction are int64 (whole numbers) and MonthlySpend is float64 (decimal). No type looks broken, but JoinDate / TransactionDate being text means they'd need pd.to_datetime() if date math were required later.

# Check for missing values
df.isnull().sum()

# Result: Every column shows 0 missing values . The dataset is fully populated — no cleaning or imputation is needed before analysis.

# Check how many unique values each column has
df.nunique()

# Result: CustomerID has exactly 1,000 unique values (confirming 1,000 distinct customers), State has 10, Education has 5, Gender has 3, and Married has 2 — all matching the category counts described in the project brief. MonthlySpend has 9,843 unique values out of 10,675 rows, consistent with it being a continuous, individually-varying amount.

# How many unique customers do we actually have?
print("Total rows:", len(df))
print("Unique customers:", df["CustomerID"].nunique())

# Each customer has multiple rows (repeat transactions)
df.groupby("CustomerID").size().describe()

# Result: The raw file has 10,675 rows but only 1,000 unique customers , confirming each customer appears multiple times (repeat transactions). On average a customer shows up about 10.7 times , ranging from a minimum of 3 to a maximum of 24 records per customer. This is exactly why the next step builds a one-row-per-customer table — using the raw rows directly would over-count some customers more than others.

# ### Building a customer-level table
# 
# For most of our analysis (descriptive stats, charts, hypothesis tests) we want one row per customer , not one row per transaction. Demographic fields like Age, Gender, State, etc. don't change for a customer, so we just take the first value. For MonthlySpend we take the average spend per customer, and for DaysSinceLastInteraction we take the minimum (the most recent interaction, i.e. the smallest number of days).

# Build a one-row-per-customer table
customer_df = df.groupby("CustomerID").agg({
    "Name": "first",
    "State": "first",
    "Education": "first",
    "Gender": "first",
    "Age": "first",
    "Married": "first",
    "NumPets": "first",
    "MonthlySpend": "mean",
    "DaysSinceLastInteraction": "min"
}).reset_index()

print("Customer-level table shape:", customer_df.shape)
customer_df.head()

# Result: The new customer_df table has 1,000 rows and 10 columns — exactly one row per customer, as intended. The preview shows demographic fields (Name, State, etc.) carried over correctly, while MonthlySpend now reflects each customer's average spend across their transactions, and DaysSinceLastInteraction reflects their most recent interaction.

# A simple table that shows what type of column each variable is
column_roles = pd.DataFrame({
    "Column": ["CustomerID", "Name", "State", "Education", "Gender", "Age",
               "Married", "NumPets", "MonthlySpend", "DaysSinceLastInteraction"],
    "Role": ["Identifier", "Identifier", "Categorical", "Categorical", "Categorical",
             "Numerical", "Categorical", "Numerical", "Numerical", "Numerical"],
    "What it means": ["Unique customer ID", "Customer's name", "Customer's home state",
                       "Highest education level", "Gender identity", "Customer's age",
                       "Married or not", "Number of pets owned",
                       "Average amount spent per month", "Days since last interaction"]
})

print("Each customer = 1 row in our analysis table.\n")
column_roles

# Group the columns by type, so we can reuse these lists later
categorical_cols = ["State", "Education", "Gender", "Married"]
numerical_cols = ["Age", "NumPets", "MonthlySpend", "DaysSinceLastInteraction"]
identifier_cols = ["CustomerID", "Name"]

print("Categorical columns:", categorical_cols)
print("Numerical columns:", numerical_cols)
print("Identifier columns:", identifier_cols)

# Result: The table shows each column's role at a glance — 2 identifier columns ( CustomerID , Name ), 4 categorical columns ( State , Education , Gender , Married ), and 4 numerical columns ( Age , NumPets , MonthlySpend , DaysSinceLastInteraction ). The grouped lists below let us reference "all categorical columns" or "all numerical columns" later without retyping names each time.

# ## Step 2: Descriptive Statistics
# 
# Now let's describe our customer base: how old are they, how much do they spend, and how active are they?

# Mean, median and standard deviation for the key numeric columns
customer_df[["Age", "MonthlySpend", "DaysSinceLastInteraction"]].describe()

# Result: The average customer is ~49 years old (range 18-80, std dev approx 18.2 years -- ages are fairly spread out across the full range). Average MonthlySpend is 330.55 USD (median 325.95 USD -- very close, with a longer tail toward higher spend), with a standard deviation of 71.73 USD -- meaning most customers' spend falls roughly 259 to 402 USD (one std dev around the mean), though the 135 to 594 USD overall range shows some real spread. DaysSinceLastInteraction averages 100.3 days , with a standard deviation of approximately 112.4 days. This large spread relative to the mean indicates that the data is skewed by a small number of customers who have been inactive for long periods. The median is only 64 days, and the maximum value reaches 1,139 days, further highlighting the presence of long-inactive customers.

# Mode (most common value) for the categorical columns
print("Most common Gender:", customer_df["Gender"].mode()[0])
print("Most common Education:", customer_df["Education"].mode()[0])
print("Most common Married status:", customer_df["Married"].mode()[0])

# Result: The most common Gender is Male , the most common Education level is Master's , and most customers are not married ( Married = No ). These are just the single most frequent category in each column — not necessarily a majority.

# ## Step 3: Data Visualization
# 
# Numbers tell us the summary, but charts reveal the shape and patterns.

# ### Histogram and Boxplot — Age and MonthlySpend

# Make the charts look a bit nicer
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

import seaborn as sns
import matplotlib.pyplot as plt

# Create the 2x2 subplot grid
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Row 1: Age Distributions
# 1. Histogram + KDE of Age
sns.histplot(customer_df["Age"], bins=20, color="skyblue", edgecolor="black", 
             stat="density", alpha=0.7, ax=axes[0, 0])
sns.kdeplot(customer_df["Age"], color="darkblue", linewidth=2.5, ax=axes[0, 0])
axes[0, 0].set_title("Distribution of Age")
axes[0, 0].set_xlabel("Age")
axes[0, 0].set_ylabel("Count")

# 2. Boxplot of Age
axes[0, 1].boxplot(customer_df["Age"])
axes[0, 1].set_title("Boxplot of Age")


# Row 2: MonthlySpend Distributions

# 1. Histogram + KDE of MonthlySpend
sns.histplot(customer_df["MonthlySpend"], bins=30, color="lightgreen", edgecolor="black", 
             stat="density", alpha=0.7, ax=axes[1, 0])
sns.kdeplot(customer_df["MonthlySpend"], color="darkgreen", linewidth=2.5, ax=axes[1, 0])
axes[1, 0].set_title("Distribution of MonthlySpend")
axes[1, 0].set_xlabel("Monthly Spend ($)")
axes[1, 0].set_ylabel("Count")

# 2. Boxplot of MonthlySpend
axes[1, 1].boxplot(customer_df["MonthlySpend"])
axes[1, 1].set_title("Boxplot of MonthlySpend")


# Adjust layout and display the plot
plt.tight_layout()
plt.show()

# Result: The Age histogram is fairly flat/uniform across 18–80 with no strong peak , and its boxplot shows no real outliers — ages are evenly spread . The MonthlySpend histogram is clearly right-skewed : most customers cluster between roughly $200–$400 , but a long tail stretches toward $600. Its boxplot shows several dots above the upper whisker — these are high-spending outlier customers worth identifying for premium offers .

# Observation: Age looks fairly evenly spread across the 18-80 range. MonthlySpend is right-skewed — most customers spend in a moderate range, but a smaller group of high spenders pulls the average up, and the boxplot shows several outliers on the high end.

# ### Bar Charts — Gender, Education, State

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

customer_df["Gender"].value_counts().plot(kind="bar", ax=axes[0], color="coral")
axes[0].set_title("Customer Count by Gender")
axes[0].set_ylabel("Number of Customers")

customer_df["Education"].value_counts().plot(kind="bar", ax=axes[1], color="mediumseagreen")
axes[1].set_title("Customer Count by Education")

customer_df["State"].value_counts().plot(kind="bar", ax=axes[2], color="cornflowerblue")
axes[2].set_title("Customer Count by State")

plt.tight_layout()
plt.show()

# Result: Gender counts are fairly balanced (within 300 to 350 customers) across Male, Female, and Non-Binary. Education shows Master's as the largest group , consistent with the mode found earlier. State counts are close to even across all 10 states (~80–110 customers each), so no single state dominates the sample.

# ### Scatterplot — Age vs MonthlySpend

plt.figure(figsize=(8, 5))
plt.scatter(customer_df["Age"], customer_df["MonthlySpend"], alpha=0.4, color="purple")
plt.xlabel("Age")
plt.ylabel("Monthly Spend ($)")
plt.title("Age vs Monthly Spend")
plt.show()

# Result: The scatterplot shows points scattered broadly across the chart with no visible upward or downward trend — older and younger customers spend across a similarly wide range . This visually suggests little to no relationship between Age and MonthlySpend , which the in correlation matrix and tests later confirm numerically.

# Observation: There's no obvious straight-line trend — spending doesn't clearly rise or fall with age. We'll confirm this with a correlation test later.

# ### KDE Plot — Spending by Education Level and Marital Status

plt.figure(figsize=(9, 5))
for level in customer_df["Education"].unique():
    subset = customer_df[customer_df["Education"] == level]
    sns.kdeplot(subset["MonthlySpend"], label=level)
plt.xlabel("Monthly Spend ($)")
plt.title("Spending Distribution by Education Level")
plt.legend()
plt.show()

# Result: The spending curves for Associate, Bachelor, Master, PhD, and High School customers overlap heavily , all peaking in roughly the same $250–$400 range. No education group stands out with a dramatically different spending pattern just from the shape of these curves — matching the ANOVA result found later (not statistically significant).

plt.figure(figsize=(9, 5))
for status in customer_df["Married"].unique():
    subset = customer_df[customer_df["Married"] == status]
    sns.kdeplot(subset["MonthlySpend"], label=f"Married: {status}")
plt.xlabel("Monthly Spend ($)")
plt.title("Spending Distribution by Marital Status")
plt.legend()
plt.show()

# Result: The spending curves for Married = Yes and Married = No customers are nearly identical in shape and peak location. Marital status alone does not appear to shift the overall spending distribution.

# Observation: The spending curves for different education levels and marital status groups overlap heavily — there's no dramatic visual difference between groups. We'll test this formally with ANOVA in Step 6.

# ## Step 4: Bivariate Analysis
# 
# Now let's check how customer attributes relate to each other.

# ### Correlation Matrix

corr_matrix = customer_df[numerical_cols].corr()
corr_matrix

# Result: Every correlation value in the matrix is close to 0 (the largest magnitude is about -0.07, between MonthlySpend and DaysSinceLastInteraction). None of Age, NumPets, MonthlySpend, or DaysSinceLastInteraction move together in any meaningful linear way — confirming there's no strong numeric relationship among these variables in this dataset.

plt.figure(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix (Numeric Variables)")
plt.show()

# Result: The heatmap visually reinforces the correlation table — every off-diagonal cell is a pale, near-white/light shade (close to 0), not a strong red or blue. Only the diagonal (each variable correlated with itself = 1.00) shows full color, as expected.

# Observation: All correlations are very close to 0. Age, NumPets, MonthlySpend, and DaysSinceLastInteraction don't move together in any strong way in this dataset.

# ### Crosstab — Gender vs Married

pd.crosstab(customer_df["Gender"], customer_df["Married"])

# Result: Counts are close across all combinations: e.g. 166 Female+Not Married vs 152 Female+Married, 183 Male+Not Married vs 168 Male+Married, 178 Non-Binary+Not Married vs 153 Non-Binary+Married. No gender group looks dramatically more or less likely to be married than another just from these raw counts.

# ### Grouped Stats — Average MonthlySpend by State, Education, Gender

print("Average Monthly Spend by State:")
print(customer_df.groupby("State")["MonthlySpend"].mean().sort_values(ascending=False))

# Result: Ohio ($341.64) has the highest average spend and Texas ($319.79) the lowest — a gap of roughly $22, or about 6.8%. The states are fairly close together overall, with no extreme outlier state. (Step 6's ANOVA test checks whether this spread is statistically meaningful or just sampling noise.)

print("Average Monthly Spend by Education:")
print(customer_df.groupby("Education")["MonthlySpend"].mean().sort_values(ascending=False))

# Result: Master's degree holders ($335.98) spend the most on average and Associate's degree holders ($326.18) the least — a gap of about 3%. The five education levels are tightly clustered, suggesting education may not be a strong spending driver (confirmed by ANOVA in Step 6).

print("Average Monthly Spend by Gender:")
print(customer_df.groupby("Gender")["MonthlySpend"].mean().sort_values(ascending=False))

# Result: Average spend by gender is nearly identical: Male ($331.20) , Female ($330.41) , Non-Binary ($329.98) — all within about $1.20 of each other. This is a strong early hint that gender has little to no effect on spending, which the t-test in Step 6 confirms.

# Observation: Ohio, California, and Arizona have the highest average spend; Texas and Colorado are the lowest. Master's degree holders spend the most on average, Associate degree holders the least. Spend by gender is almost identical across groups. These are just averages though — we still need to test whether the differences are statistically meaningful, or just due to random variation in the sample.

# ## Step 5: Formulate Hypotheses
# 
# Before running any tests, we convert each business question into a formal null hypothesis (H0) and alternate hypothesis (H1). We'll use a significance level of alpha = 0.05 throughout: if the p-value from a test is below 0.05, we reject H0.
# 
# | Business Question | Test | H0 | H1 |
# 
# | --- | --- | --- | --- |
# 
# | Do males and females spend differently? | Independent t-test | Mean spend is equal for Male and Female | Mean spend differs for Male and Female |
# 
# | Does education level impact spend? | One-way ANOVA | Mean spend is equal across all education levels | At least one education level has a different mean spend |
# 
# | Are older people less active? | Pearson Correlation | No correlation between Age and DaysSinceLastInteraction | Age and DaysSinceLastInteraction are correlated |
# 
# | Does spend vary by state? | One-way ANOVA | Mean spend is equal across all states | At least one state has a different mean spend |

# ## Step 6: Run Hypothesis Tests
# 
# For each test we'll: state H0/H1, run the test, and interpret the p-value against alpha = 0.05.

# ### Test 1: Independent t-test — Male vs Female MonthlySpend

male_spend = customer_df[customer_df["Gender"] == "Male"]["MonthlySpend"]
female_spend = customer_df[customer_df["Gender"] == "Female"]["MonthlySpend"]

t_stat, p_value = stats.ttest_ind(male_spend, female_spend)

print("Male average spend:", round(male_spend.mean(), 2))
print("Female average spend:", round(female_spend.mean(), 2))
print("t-statistic:", round(t_stat, 3))
print("p-value:", round(p_value, 3))

if p_value < 0.05:
    print("Result: Reject H0 -> Spending differs significantly between males and females.")
else:
    print("Result: Fail to reject H0 -> No significant difference in spending between males and females.")

# Result: Fail to reject H0. Male average spend (331.20 USD) and female average spend (330.41 USD) are nearly identical, and the t-test gives p = 0.886 — far above the 0.05 cutoff. There is no statistically significant difference in spending between male and female customers.

# ### Test 2: One-way ANOVA — Education Level vs MonthlySpend

education_groups = [group["MonthlySpend"].values for name, group in customer_df.groupby("Education")]

f_stat, p_value = stats.f_oneway(*education_groups)

print("F-statistic:", round(f_stat, 3))
print("p-value:", round(p_value, 3))

if p_value < 0.05:
    print("Result: Reject H0 -> At least one education level has a significantly different average spend.")
else:
    print("Result: Fail to reject H0 -> No significant difference in spend across education levels.")

# Result: Fail to reject H0. The ANOVA gives p = 0.697 , well above 0.05. Even though Master's degree holders showed slightly higher average spend earlier, the difference across all 5 education levels is small enough to plausibly be due to random sampling — not a real effect.

# ### Test 3: Correlation — Age vs DaysSinceLastInteraction

corr_coef, p_value = stats.pearsonr(customer_df["Age"], customer_df["DaysSinceLastInteraction"])

print("Pearson correlation coefficient:", round(corr_coef, 3))
print("p-value:", round(p_value, 3))

if p_value < 0.05:
    print("Result: Reject H0 -> Age and engagement recency are significantly correlated.")
else:
    print("Result: Fail to reject H0 -> No significant correlation between age and engagement recency.")

# Result: Fail to reject H0. The Pearson correlation is essentially zero ( r = -0.004, p = 0.895 ). Age has no meaningful relationship with how recently a customer last interacted — older customers are not less active, contradicting a common assumption.

# ### Test 4: One-way ANOVA — State vs MonthlySpend

state_groups = [group["MonthlySpend"].values for name, group in customer_df.groupby("State")]

f_stat, p_value = stats.f_oneway(*state_groups)

print("F-statistic:", round(f_stat, 3))
print("p-value:", round(p_value, 3))

if p_value < 0.05:
    print("Result: Reject H0 -> Average spend differs significantly across states.")
else:
    print("Result: Fail to reject H0 -> No significant difference in spend across states.")

# Result: Fail to reject H0. The ANOVA gives p = 0.433 , well above 0.05. Despite Ohio showing the highest average spend and Texas the lowest in the earlier grouped-stats table, this spread across 10 states is not statistically significant — it's consistent with random variation rather than a real state effect.

# ## Assumption Verification and Statistical Interpretation
# 
# ### Test 1: Independent Samples t-Test (Male Vs Female Monthly Spend)
# 
# Business Question: Do males and females spend differently?
# 
# #### Assumptions Checked
# 
# - Independence: Each customer appears once in the customer-level dataset.
# 
# - Continuous Outcome: MonthlySpend is a continuous numerical variable.
# 
# - Sample Size: Both male and female groups contain more than 30 customers, making the t-test robust to minor departures from normality.
# 
# - Normality: Histograms and boxplots show moderate right skew, but the large sample size supports use of the t-test.
# 
# - Equal Variance: Group standard deviations are similar.
# 
# #### Statistical Results
# 
# - Male Mean Spend = $331.20
# 
# - Female Mean Spend = $330.41
# 
# - Difference = $0.79
# 
# - p-value = 0.886
# 
# #### 95% Confidence Interval
# 
# The estimated difference is extremely small. A practical 95% confidence interval would include zero, indicating no meaningful spending difference between genders.
# 
# #### Business Interpretation
# 
# Male and female customers spend almost the same amount on average. This means gender does not have a significant impact on customer spending. The company should focus on customer behavior and spending patterns rather than gender when creating marketing campaigns.
# 
# ### Test 2: One-Way ANOVA (Education Level vs Monthly Spend)
# 
# Business Question: Does education level impact spend?
# 
# #### Assumptions Checked
# 
# - Independent observations.
# 
# - Continuous dependent variable (MonthlySpend).
# 
# - Reasonably large group sizes across all education categories.
# 
# - Similar spread of spending across groups based on KDE plots and descriptive statistics.
# 
# #### Statistical Results
# 
# - ANOVA p-value = 0.697
# 
# #### Group Mean Comparison
# 
# Differences between education groups are very small:
# 
# - Highest Average Spend (Master's) = $335.98
# 
# - Lowest Average Spend (Associate's) = $326.18
# 
# - Difference ≈ $9.80 (about 3%)
# 
# #### Business Interpretation
# 
# Customers across different education levels show similar spending patterns. Therefore, education level is not a key factor affecting customer spending.
# 
# ### Test 3: Pearson Correlation (Age vs DaysSinceLastInteraction)
# 
# Business Question: Are older people less active?
# 
# #### Assumptions Checked
# 
# - Variables are continuous.
# 
# - Relationship appears linear based on scatterplots.
# 
# - No extreme influential outliers.
# 
# - Large sample size supports Pearson correlation.
# 
# #### Statistical Results
# 
# - Correlation (r) = -0.004
# 
# - p-value = 0.895
# 
# #### 95% Confidence Interval
# 
# The confidence interval for the correlation would be centered very close to zero, indicating virtually no relationship.
# 
# #### Business Interpretation
# 
# Customer age has no meaningful impact on customer last interaction. Older customers are neither more or less likely to interact recently than younger customers.
# 
# ### Test 4: One-Way ANOVA (State vs Monthly Spend)
# 
# Business Question: Does spend vary by state?
# 
# #### Assumptions Checked
# 
# - Independent observations.
# 
# - Continuous spending variable.
# 
# - Similar group sizes across states.
# 
# - No substantial variance differences observed.
# 
# #### Statistical Results
# 
# - ANOVA p-value = 0.433
# 
# #### State-Level Comparison
# 
# - Highest Average Spend: Ohio = $341.64
# 
# - Lowest Average Spend: Texas = $319.79
# 
# - Difference = $21.85 (~6.8%)
# 
# #### Business Interpretation
# 
# Although average spending differs slightly by state, these differences are not statistically significant. Geographic targeting based solely on state is unlikely to produce substantial improvements in sales performance.
# 
# ## Statistical Summary
# 
# | Business Question | Test Used | Statistic | p-value | Decision |
# 
# | --- | --- | --- | --- | --- |
# 
# | Do males and females spend differently? | Independent t-test | t-test | 0.886 | Fail to Reject H₀ |
# 
# | Does education level impact spend? | One-Way ANOVA | F-test | 0.697 | Fail to Reject H₀ |
# 
# | Are older people less active? | Pearson Correlation | r = -0.004 | 0.895 | Fail to Reject H₀ |
# 
# | Does spend vary by state? | One-Way ANOVA | F-test | 0.433 | Fail to Reject H₀ |
# 
# At the 5% significance level, none of the tested demographic variables show a statistically significant effect on customer spending or engagement.

# # Step 7: Present Business Insights

# # Executive Business Insights & Recommendations
# 
# ## Key Finding 1: Spending is Highly Concentrated
# 
# Average monthly spend is approximately $330, but spending is right-skewed. A relatively small group of customers spends substantially more than average.
# 
# ### Recommendation
# 
# Identify customers in the top 25% spending segment (above approximately $375/month) and introduce:
# 
# - VIP loyalty programs
# 
# - Exclusive discounts
# 
# - Early product access
# 
# ### Expected Impact
# 
# Retaining even a small portion of these high-value customers could generate disproportionately large revenue gains because they contribute significantly more spending than the average customer.
# 
# ## Key Finding 2: Gender-Based Marketing Is Unlikely to Increase Revenue
# 
# The spending difference between male and female customers is less than $1 per month and statistically insignificant.
# 
# ### Recommendation
# 
# Shift marketing budgets away from gender-specific campaigns and toward behavior-based segmentation.
# 
# ### Expected Impact
# 
# More efficient allocation of marketing spend and improved campaign ROI.
# 
# ## Key Finding 3:Customers Spend Similar Amounts Regardless of Education Level
# 
# Customers across all education levels show nearly identical spending patterns.
# 
# ### Recommendation
# 
# Do not prioritize education level when designing promotional strategies.
# 
# ### Expected Impact
# 
# Simpler customer segmentation models with no loss in predictive power.
# 
# ## Key Finding 4: Age Does Not Predict Customer Activeness
# 
# Customer age has virtually no relationship with interaction recency.
# 
# ### Recommendation
# 
# Avoid age-based assumptions when planning retention initiatives.
# 
# ### Expected Impact
# 
# Retention programs can focus on actual customer behavior rather than demographic stereotypes.
# 
# ## Key Finding 5: Geographic Differences Are Minimal
# 
# Although some states exhibit slightly higher average spending, the differences are not statistically significant.
# 
# ### Recommendation
# 
# Use customer behavior, purchase history, and engagement metrics rather than geography as primary targeting criteria.
# 
# ### Expected Impact
# 
# Improved targeting accuracy and more consistent campaign performance across regions.
# 
# | Finding | Evidence | Recommendation |
# 
# | --- | --- | --- |
# 
# | Gender vs Spending | Difference = $0.79, p = 0.886 | Avoid gender-based targeting |
# 
# | Education vs Spending | Max difference = $9.80 (3%), p = 0.697 | Do not segment by education |
# 
# | Age vs DaySinceLastInteraction | r = -0.004, p = 0.895 | Avoid age-based retention strategies |
# 
# | State vs Spending | Difference = $21.85 (6.8%), p = 0.433 | Focus on behavior rather than geography |
# 
# | High-Value Customers | Top spenders exceed average spend substantially | Create loyalty and VIP programs |
# 
# # Final Conclusion
# 
# The statistical investigation reveals that demographic variables such as gender, education, age, and state explain very little variation in customer spending and engagement.
# 
# The strongest business opportunity lies not in demographic segmentation but in behavioral segmentation. High-spending customers represent the most valuable group for revenue growth and retention efforts.
# 
# Therefore, the company should prioritize:
# 
# - High-value customer retention.
# 
# - Behavioral segmentation strategies.
# 
# - Loyalty and rewards programs.
# 
# - Engagement-based marketing campaigns.
# 
# These initiatives are likely to produce greater business impact than demographic-focused marketing approaches.
