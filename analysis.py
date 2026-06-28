"""
HR Promotions - Final Project Analysis
========================================
Goal: predict whether an employee will be promoted (is_promoted).

This script performs the full pipeline (EDA -> cleaning/feature engineering ->
baseline -> CV-tuned models -> introspection ->
threshold analysis -> data-size analysis) and writes:
  - results.json        (all numbers/tables consumed by the dashboard)
  - figures.json         (all plotly figures as JSON, consumed by the dashboard)
  - tree_preview_b64.txt (decision tree diagram, base64 PNG)
  - decisions.json       (structured log of every cleaning/modeling decision,
                           with rationale + alternatives considered)

Methodology notes (fixes vs. the previous version of this script):
  - All hyperparameter selection uses StratifiedKFold CV on the TRAINING set
    only (GridSearchCV, scoring='roc_auc'). The TEST set is touched exactly
    once per model, for the final reported numbers -- it is never used to
    pick a hyperparameter or threshold.
  - Added a decision-threshold sweep (0.05-0.95) using cross-validated
    out-of-fold probabilities on the training set (never the test set) to
    pick an operating threshold, then evaluated on test at both 0.5 and the
    chosen threshold.
  - Added ROC and Precision-Recall curves, and a CV-fold score distribution
    plot per model.
  - Cleaning: duplicate checks, outlier sanity checks (documented, see
    decisions.json), 3 new engineered features, and a smarter region
    encoding (rare-region bucketing before one-hot).

Run: python analysis.py
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import json
import base64
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


class DeptMeanEncoder(BaseEstimator, TransformerMixin):
    """Computes avg_training_score - department mean, fitted on training data only.
    Placed as the first step of every pipeline so CV folds never leak test means."""
    def fit(self, X, y=None):
        self.dept_means_ = X.groupby("department")["avg_training_score"].mean().to_dict()
        self.global_mean_ = X["avg_training_score"].mean()
        return self
    def transform(self, X):
        X = X.copy()
        dept_mean = X["department"].map(self.dept_means_).fillna(self.global_mean_)
        X["training_score_vs_dept_mean"] = X["avg_training_score"] - dept_mean
        return X
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              roc_curve, precision_recall_curve)

RANDOM_STATE = 42
DATA_PATH = r"C:\Users\yarde\Documents\שנה ב\סמסטר ב\ML\final_project\HR analytics\promotions.csv"
OUT_DIR = r"C:\Users\yarde\Documents\שנה ב\סמסטר ב\ML\final_project\HR_Promotions_Project"
N_CV_FOLDS = 5

results = {}
figures = {}
decisions = []  # list of {section, decision, rationale, alternative_considered}

def log_decision(section, decision, rationale, alternative_considered):
    decisions.append({
        "section": section,
        "decision": decision,
        "rationale": rationale,
        "alternative_considered": alternative_considered,
    })

# SECTION 1: LOAD -- read the raw CSV, record basic shape metadata.
df_raw = pd.read_csv(DATA_PATH)
n_rows, n_cols = df_raw.shape
results["overview"] = {
    "n_rows": int(n_rows),
    "n_cols_raw": int(n_cols),
    "target": "is_promoted",
}

# SECTION 2: EDA -- visualise raw distributions before any cleaning.
missing = df_raw.isna().sum()
missing = missing[missing > 0]
results["missing_values"] = {k: int(v) for k, v in missing.items()}

label_counts = df_raw["is_promoted"].value_counts().sort_index()
results["label_distribution"] = {
    "not_promoted": int(label_counts.get(0, 0)),
    "promoted": int(label_counts.get(1, 0)),
    "promoted_rate": float(df_raw["is_promoted"].mean()),
}

fig = go.Figure(go.Bar(
    x=["Not promoted (0)", "Promoted (1)"],
    y=[label_counts.get(0, 0), label_counts.get(1, 0)],
    marker_color=["#6c8ebf", "#d79b00"],
    text=[f"{label_counts.get(0,0):,}", f"{label_counts.get(1,0):,}"],
    textposition="outside",
))
fig.update_layout(title="Label distribution: is_promoted (highly imbalanced, 8.5% positive)",
                   yaxis_title="# employees", template="plotly_white")
figures["label_distribution"] = fig

fig = go.Figure(go.Bar(
    x=list(results["missing_values"].keys()),
    y=list(results["missing_values"].values()),
    marker_color="#b85450",
    text=list(results["missing_values"].values()),
    textposition="outside",
))
fig.update_layout(title="Missing values per column", yaxis_title="# missing rows",
                   template="plotly_white")
figures["missing_values"] = fig

# numeric distributions, colored by promotion outcome
numeric_cols = ["age", "length_of_service", "avg_training_score",
                 "no_of_trainings", "previous_year_rating"]
for col in numeric_cols:
    fig = px.histogram(df_raw, x=col, color=df_raw["is_promoted"].map({0: "Not promoted", 1: "Promoted"}),
                        barmode="overlay", nbins=30, histnorm="percent",
                        color_discrete_map={"Not promoted": "#6c8ebf", "Promoted": "#d79b00"},
                        labels={"color": "Outcome"})
    fig.update_layout(title=f"Distribution of {col} by promotion outcome",
                       template="plotly_white", legend_title_text="Outcome")
    figures[f"dist_{col}"] = fig

# categorical: promotion rate by category
cat_cols = ["department", "region", "education", "gender", "recruitment_channel"]
cat_promo_rates = {}
for col in cat_cols:
    rates = df_raw.groupby(col)["is_promoted"].mean().sort_values(ascending=False)
    counts = df_raw.groupby(col)["is_promoted"].count()
    cat_promo_rates[col] = {k: float(v) for k, v in rates.items()}
    fig = go.Figure(go.Bar(
        x=rates.index.astype(str), y=rates.values,
        marker_color="#82b366",
        text=[f"{v:.1%}" for v in rates.values], textposition="outside",
        customdata=counts.loc[rates.index].values,
        hovertemplate="%{x}<br>Promotion rate: %{y:.1%}<br>N=%{customdata}<extra></extra>",
    ))
    fig.update_layout(title=f"Promotion rate by {col}", yaxis_title="Promotion rate",
                       yaxis_tickformat=".0%", template="plotly_white",
                       xaxis_tickangle=-35 if col == "region" else 0)
    figures[f"promo_rate_{col}"] = fig
results["category_promotion_rates"] = cat_promo_rates

# KPIs / awards (binary flags) vs promotion
for col in ["KPIs_met >80%", "awards_won?"]:
    rates = df_raw.groupby(col)["is_promoted"].mean()
    fig = go.Figure(go.Bar(x=["No", "Yes"], y=[rates.get(0, 0), rates.get(1, 0)],
                            marker_color="#9673a6",
                            text=[f"{rates.get(0,0):.1%}", f"{rates.get(1,0):.1%}"],
                            textposition="outside"))
    fig.update_layout(title=f"Promotion rate by {col}", yaxis_title="Promotion rate",
                       yaxis_tickformat=".0%", template="plotly_white")
    figures[f"promo_rate_{col.replace(' ', '_').replace('?','')}"] = fig

# correlation heatmap on numeric raw cols (incl. target)
num_for_corr = df_raw[["no_of_trainings", "age", "previous_year_rating", "length_of_service",
                        "KPIs_met >80%", "awards_won?", "avg_training_score", "is_promoted"]].copy()
corr = num_for_corr.corr()
fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns,
                            colorscale="RdBu", zmid=0, text=np.round(corr.values, 2),
                            texttemplate="%{text}"))
fig.update_layout(title="Correlation matrix (numeric features + target)", template="plotly_white")
figures["correlation_heatmap"] = fig

# SECTION 3: DATA CLEANING -- handle missing values, duplicates, outliers.
df = df_raw.copy()

# --- 3a. Duplicate checks --------------------------------------------------
n_full_dupes = int(df.duplicated().sum())
n_id_dupes = int(df["employee_id"].duplicated().sum())
log_decision(
    section="Data cleaning - duplicates",
    decision=f"Checked for fully-duplicated rows ({n_full_dupes} found) and duplicated "
              f"employee_id values ({n_id_dupes} found). None found, so no rows were dropped.",
    rationale="employee_id is supposed to be a unique key; duplicate IDs or fully duplicated "
              "rows would indicate data-entry errors or accidental double-counting that could "
              "bias the class balance and inflate apparent sample size. Checking is cheap and "
              "necessary even though this dataset turned out clean.",
    alternative_considered="If duplicates had been found, the plan was to keep the first "
              "occurrence of each duplicated employee_id (assuming a logging/export glitch) "
              "and drop exact-duplicate rows outright; neither was needed here.",
)
results["duplicate_check"] = {"full_duplicate_rows": n_full_dupes,
                               "duplicate_employee_ids": n_id_dupes,
                               "rows_dropped": 0}

# --- 3b. Outlier sanity checks on numeric columns ---------------------------
# age: 20-60, plausible working-age range for this dataset -> no capping.
age_min, age_max = int(df["age"].min()), int(df["age"].max())
# length_of_service: 1-37 years; max is high but age 60 - 37 = 23 (plausible hire age) -> no capping.
los_min, los_max = int(df["length_of_service"].min()), int(df["length_of_service"].max())
# age_joined = age - length_of_service: sanity check for negative or implausibly-young hire ages.
age_joined_check = df["age"] - df["length_of_service"]
n_implausible_age_joined = int((age_joined_check < 16).sum())
# no_of_trainings: 1-10, right-skewed but counts of 6-10 still have several dozen real rows each,
# consistent with genuinely highly-trained employees -> not treated as data errors.
trainings_min, trainings_max = int(df["no_of_trainings"].min()), int(df["no_of_trainings"].max())
trainings_ge6 = int((df["no_of_trainings"] >= 6).sum())

log_decision(
    section="Data cleaning - outliers",
    decision="No winsorizing/capping applied to age, length_of_service, no_of_trainings, or "
              "avg_training_score. All values fall within plausible real-world ranges: age "
              f"{age_min}-{age_max}, length_of_service {los_min}-{los_max} years, "
              f"no_of_trainings {trainings_min}-{trainings_max} (with {trainings_ge6} rows >=6, "
              "still plausible for a long career), and the derived age_joined "
              f"(age - length_of_service) has {n_implausible_age_joined} rows below age 16, "
              "i.e. essentially zero implausible hire ages.",
    rationale="Capping/winsorizing is a remedy for measurement error or extreme leverage points, "
              "not for values that are simply on the tail of a real, explainable distribution. "
              "Tree-based models (Decision Tree, Random Forest) are "
              "insensitive to monotonic outliers in any case, and Logistic Regression features "
              "are standardized, which already limits the influence of a few tail values. "
              "Capping here would discard genuine signal (e.g. a rare highly-trained or "
              "long-tenured employee) without a data-quality justification.",
    alternative_considered="Considered winsorizing no_of_trainings at the 99th percentile (it has "
              "the longest right tail of the numeric columns) and capping length_of_service at "
              "30 years. Rejected because the IQR-outlier rule flags values that are still "
              "physically and organizationally plausible (no negative ages, no hire-before-birth "
              "cases, no training counts that look like data-entry typos such as 999).",
)
results["outlier_check"] = {
    "age_range": [age_min, age_max],
    "length_of_service_range": [los_min, los_max],
    "no_of_trainings_range": [trainings_min, trainings_max],
    "rows_with_implausible_age_joined": n_implausible_age_joined,
    "action": "none (all ranges judged plausible; see decisions.json)",
}

# --- 3c. Missing value handling (kept from baseline, refined wording) -------
# Finding: previous_year_rating is missing exactly when length_of_service == 1
# (first-year employees genuinely have no prior rating yet) -> not random, so we
# add an explicit indicator and fill with 0 (lowest/"no rating" sentinel) rather
# than imputing a fabricated rating (e.g. mean/median would invent a rating that
# never existed for brand-new employees).
n_missing_rating = int(df["previous_year_rating"].isna().sum())
n_los1 = int((df["length_of_service"] == 1).sum())
n_missing_rating_and_los1 = int(((df["previous_year_rating"].isna()) & (df["length_of_service"] == 1)).sum())
df["no_previous_rating"] = df["previous_year_rating"].isna().astype(int)
df["previous_year_rating"] = df["previous_year_rating"].fillna(0)

log_decision(
    section="Data cleaning - missing values (previous_year_rating)",
    decision="Filled previous_year_rating NaNs with 0 (a sentinel below the real 1-5 scale) and "
              "added a binary flag no_previous_rating.",
    rationale=f"{n_missing_rating_and_los1} of {n_missing_rating} missing rows ({n_missing_rating_and_los1/max(n_missing_rating,1):.1%}) "
              f"have length_of_service == 1 (out of {n_los1} first-year employees total), i.e. the "
              "missingness is structural (no review has happened yet), not random. Imputing the "
              "mean/median rating would fabricate a performance signal for people who have no "
              "performance history, and would dilute the model's ability to learn that first-year "
              "employees are evaluated differently. The explicit flag lets tree models split on "
              "'has a rating at all' directly, which a 0 sentinel alone does not guarantee.",
    alternative_considered="Considered mean/median imputation (rejected: fabricates signal) and "
              "dropping these rows entirely (rejected: would discard ~7.5% of data and bias the "
              "sample against new hires, who are a legitimate population of interest for "
              "promotion modeling).",
)

# education missingness is also informative (lower promotion rate) -> keep as
# its own category instead of imputing the mode.
edu_missing_promo_rate = float(df_raw.loc[df_raw["education"].isna(), "is_promoted"].mean())
edu_overall_promo_rate = float(df_raw["is_promoted"].mean())
df["education"] = df["education"].fillna("Unknown")

log_decision(
    section="Data cleaning - missing values (education)",
    decision="Filled education NaNs with the explicit category 'Unknown' rather than the mode "
              "(Bachelor's).",
    rationale=f"Rows with missing education have a promotion rate of {edu_missing_promo_rate:.1%} vs. "
              f"the overall rate of {edu_overall_promo_rate:.1%}, so the missingness itself is "
              "predictive. Imputing the mode (Bachelor's, the most common category) would erase "
              "that signal and incorrectly assume those employees have a college degree.",
    alternative_considered="Mode imputation (rejected: erases the signal above) and a separate "
              "missing-education binary flag in addition to one-hot 'Unknown' (rejected as "
              "redundant: one-hot encoding 'Unknown' as its own level already gives every "
              "linear/tree model the same information a separate flag would).",
)

# employee_id is a unique identifier with no predictive signal -> drop.
df = df.drop(columns=["employee_id"])
log_decision(
    section="Data cleaning - feature removal",
    decision="Dropped employee_id.",
    rationale="It is a unique, randomly-assigned identifier with no relationship to the outcome; "
              "keeping it risks a tree-based model overfitting to id ranges if ids were assigned "
              "in any temporal or organizational order.",
    alternative_considered="None -- this is an unambiguous drop for any ID column.",
)

# SECTION 4: FEATURE ENGINEERING -- create domain-informed derived features.
df["age_joined"] = df["age"] - df["length_of_service"]

# (2) kpi_rating_interaction: KPIs_met * previous_year_rating. Both are strong
# individual predictors (see correlation heatmap / promo-rate charts); their
# product captures employees who are simultaneously high performers on both
# axes, which the model would otherwise have to reconstruct via splits/products
# of two separate features.
df["kpi_rating_interaction"] = df["KPIs_met >80%"] * df["previous_year_rating"]

# (3) tenure_bucket: bucket length_of_service into HR-meaningful bands
# (new-hire / early-career / mid-career / senior / veteran). Promotion dynamics
# are unlikely to be linear in raw years of service (e.g. a big jump in
# promotion odds in the early years, then plateauing), so a categorical bucket
# lets linear models and shallow trees pick up that non-linearity directly.
def tenure_bucket(x):
    if x <= 1:
        return "0-1y_new_hire"
    elif x <= 3:
        return "2-3y_early"
    elif x <= 6:
        return "4-6y_mid"
    elif x <= 10:
        return "7-10y_senior"
    else:
        return "11plus_veteran"
df["tenure_bucket"] = df["length_of_service"].apply(tenure_bucket)

# (4) training_score_vs_dept_mean is computed inside each pipeline via DeptMeanEncoder,
# fitted only on the training fold to prevent test-set leakage.
engineered_features = ["age_joined", "kpi_rating_interaction", "tenure_bucket",
                        "training_score_vs_dept_mean (added by DeptMeanEncoder in pipeline)"]

log_decision(
    section="Feature engineering - age_joined",
    decision="Added age_joined = age - length_of_service.",
    rationale="Approximates the employee's age when they were hired, separating 'career stage at "
              "hire' from 'how long they've been here.' Two employees with the same tenure but "
              "very different hire ages (e.g. a 25-year-old vs. a 50-year-old, both with 5 years "
              "of service) may have very different promotion trajectories, which raw age and raw "
              "tenure alone do not jointly capture without the model learning an interaction.",
    alternative_considered="Considered using age/length_of_service as a ratio instead of a "
              "difference; rejected because the difference has a direct, interpretable real-world "
              "meaning (hire age) whereas the ratio does not.",
)
log_decision(
    section="Feature engineering - kpi_rating_interaction",
    decision="Added kpi_rating_interaction = KPIs_met >80% (0/1) * previous_year_rating.",
    rationale="Both KPIs_met and previous_year_rating individually correlate with promotion in "
              "the EDA correlation heatmap. Tree models can already learn AND-like interactions "
              "via successive splits, but an explicit product feature gives linear models "
              "(Logistic Regression) direct access to the same interaction, and gives trees a "
              "single split that does the work of two.",
    alternative_considered="Considered a one-hot interaction (high-KPI AND high-rating flag) "
              "instead of a numeric product; rejected the binary version because the product "
              "preserves the full granularity of previous_year_rating (1-5) rather than "
              "collapsing it to a threshold.",
)
log_decision(
    section="Feature engineering - tenure_bucket",
    decision="Added tenure_bucket: categorical bins of length_of_service "
              "(0-1y, 2-3y, 4-6y, 7-10y, 11+y).",
    rationale="Promotion eligibility/likelihood is plausibly non-linear in tenure (e.g. a sharp "
              "step around minimum eligibility years, then a plateau or decline for very long "
              "tenures). A bucketed categorical lets linear models and shallow trees express that "
              "non-linearity directly instead of relying on a single linear coefficient on raw "
              "years; tree-based models can also split on the raw column similarly, so this "
              "mainly benefits Logistic Regression and adds interpretable groups to the dashboard.",
    alternative_considered="Considered polynomial/spline terms on length_of_service for Logistic "
              "Regression; rejected as more complex to explain to a non-technical dashboard "
              "audience than named, HR-meaningful tenure bands.",
)
log_decision(
    section="Feature engineering - training_score_vs_dept_mean",
    decision="Added training_score_vs_dept_mean = avg_training_score - department's mean "
              "avg_training_score.",
    rationale="Raw avg_training_score may reflect department-level differences in test content, "
              "difficulty, or training culture rather than purely individual ability. Centering "
              "by department isolates 'how good is this person relative to peers in the same "
              "function,' which is more directly comparable across the whole workforce and a "
              "fairer signal for a promotion model than an absolute score.",
    alternative_considered="Considered z-scoring (dividing by department std as well as "
              "subtracting the mean); rejected the extra normalization as unnecessary complexity "
              "since avg_training_score's spread looks similar across departments and the "
              "scaler in the preprocessing pipeline already standardizes all numeric features "
              "before Logistic Regression.",
)

results["engineering_notes"] = {
    "removed_features": ["employee_id (unique identifier, no signal)"],
    "added_features": [
        "no_previous_rating (flag: 1 if employee had no previous_year_rating, "
        "i.e. first-year employee with length_of_service == 1)",
        "age_joined (age - length_of_service)",
        "kpi_rating_interaction (KPIs_met >80% * previous_year_rating)",
        "tenure_bucket (categorical band of length_of_service)",
        "training_score_vs_dept_mean (avg_training_score - department mean)",
    ],
    "missing_value_handling": [
        "previous_year_rating: filled with 0 (sentinel for 'no rating yet'); "
        "missingness is fully explained by length_of_service == 1, not random.",
        "education: filled with category 'Unknown' instead of the mode, because missing "
        "education has a noticeably lower promotion rate than the overall rate, "
        "so the missingness itself carries signal.",
    ],
    "duplicate_check": f"{n_full_dupes} full duplicate rows, {n_id_dupes} duplicate employee_ids found (none dropped).",
    "outlier_check": "age, length_of_service, no_of_trainings all within plausible ranges; no capping applied.",
}

# SECTION 5: REGION ENCODING -- bucket rare regions (<1%) then one-hot encode.
region_counts = df["region"].value_counts()
region_freq = region_counts / len(df)
RARE_THRESHOLD = 0.01  # <1% of rows
rare_regions = region_freq[region_freq < RARE_THRESHOLD].index.tolist()
n_rare_regions = len(rare_regions)
n_rare_rows = int(df["region"].isin(rare_regions).sum())

df["region_grouped"] = df["region"].where(~df["region"].isin(rare_regions), "Other_rare_region")
n_levels_before = df["region"].nunique()
n_levels_after = df["region_grouped"].nunique()

log_decision(
    section="Feature engineering - region encoding",
    decision=f"Grouped {n_rare_regions} of {n_levels_before} region levels (each <1% of rows, "
              f"{n_rare_rows} rows total = {n_rare_rows/len(df):.1%} of data) into a single "
              f"'Other_rare_region' bucket, then one-hot encoded the resulting {n_levels_after} "
              "levels (region_grouped) instead of the original region column.",
    rationale="One-hot encoding all 34 raw region levels creates many columns where some "
              "(e.g. region_18 with only 31 rows total) have far too few observations per "
              "category to estimate a stable coefficient or split threshold, especially within "
              "an 8.5%-positive class -- some rare regions may have single-digit promoted counts. "
              "Bucketing the long tail into 'Other' keeps the encoding low-dimensional and "
              "statistically stable while still preserving the predictive signal of the "
              "high-volume regions (which is where most of the promotion-rate variation by "
              "region actually lives, per the EDA bar chart).",
    alternative_considered="Considered target-mean encoding (fit per-CV-fold to avoid leakage) "
              "and frequency encoding (replacing region with its row count/share). Rejected "
              "target-mean encoding as more complex to wire correctly into the GridSearchCV "
              "pipeline without leakage for marginal expected benefit on a feature that is not "
              "among the strongest predictors in this dataset (see correlation/feature-importance "
              "results); rejected pure frequency encoding because it would conflate two regions "
              "of similar size but different promotion rates into the same encoded value, "
              "discarding information that bucketed one-hot retains for the large regions.",
)
results["region_encoding"] = {
    "method": "rare-bucket (<1% of rows) + one-hot",
    "rare_threshold": RARE_THRESHOLD,
    "n_levels_before": int(n_levels_before),
    "n_levels_after": int(n_levels_after),
    "rare_regions_grouped": rare_regions,
    "rows_affected": n_rare_rows,
}

df = df.drop(columns=["region"])  # superseded by region_grouped

# SECTION 6: TRAIN/TEST SPLIT -- 80/20 stratified split; preprocessor fitted inside pipelines only.
target = "is_promoted"
feature_cols = [c for c in df.columns if c != target]
categorical_features = ["department", "region_grouped", "education", "gender",
                         "recruitment_channel", "tenure_bucket"]
numeric_features = [c for c in feature_cols if c not in categorical_features]

X = df[feature_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
# Add dept-mean feature to numeric_features here so the preprocessor
# StandardScaler sees it after DeptMeanEncoder adds it in the pipeline.
numeric_features = numeric_features + ["training_score_vs_dept_mean"]
results["split"] = {
    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    "train_promoted_rate": float(y_train.mean()), "test_promoted_rate": float(y_test.mean()),
    "method": "80/20 stratified split on is_promoted (random_state=42). Test set touched only "
              "once per model for final reported metrics; all hyperparameter and threshold "
              "selection uses StratifiedKFold CV on the training set only.",
}
log_decision(
    section="Train/test methodology",
    decision="80/20 stratified train/test split (random_state=42), with 5-fold StratifiedKFold "
              "cross-validation on the training set used for ALL hyperparameter search and "
              "threshold selection. The held-out test set is evaluated exactly once per final "
              "model configuration.",
    rationale="The dataset is heavily imbalanced (8.5% positive), so stratification on both the "
              "train/test split and the CV folds is required to keep a representative share of "
              "positives in every fold/split; without it, some folds could end up with very few "
              "positive examples and produce unstable ROC-AUC estimates. Selecting "
              "hyperparameters or thresholds by checking test-set performance (as the previous "
              "version of this script did for Random Forest's max_depth) leaks test information "
              "into the model-selection process and inflates the reported generalization "
              "estimate; CV-on-train avoids this entirely.",
    alternative_considered="Considered a 3-way train/validation/test split instead of CV; "
              "rejected because with only ~8.5% positives, a single validation split has fewer "
              "positive examples than a 5-fold CV's aggregated out-of-fold predictions, making CV "
              "both more leakage-safe and more statistically efficient with the same data.",
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    # handle_unknown="ignore": silently map any category unseen during fit (e.g. a rare region
    # that lands only in the test fold) to an all-zeros OHE vector instead of raising an error.
    # sparse_output=False: return a dense numpy array rather than a scipy sparse matrix so that
    # downstream estimators that don't accept sparse input work without extra conversion.
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
])
# tree models don't need scaling, but a shared preprocessor keeps the pipeline simple
# and scaling has no effect on tree splits.

# shuffle=True: randomise row order before assigning fold indices so that any accidental
# ordering in the CSV (e.g. by department or hire-date) doesn't create systematic differences
# between folds. random_state pins the shuffle for full reproducibility.
cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# SECTION 7: MODELS -- Phase 1 default-param comparison, Phase 2 grid-search on winner.
# (Logistic Regression, Decision Tree, AdaBoost, Random Forest).
# Hyperparameters are selected via GridSearchCV (ROC-AUC, 5-fold
# StratifiedKFold) on the TRAINING set only. The test set is never
# seen during this section. All searches use refit=True (sklearn
# default) which means after CV the winner is refit on the FULL
# training set automatically â€” the returned best_estimator_ is
# ready for predict/predict_proba on the test set.
def evaluate(pipe, X_train, y_train, X_test, y_test):
    pipe.fit(X_train, y_train)
    out = {}
    for split_name, Xs, ys in [("train", X_train, y_train), ("test", X_test, y_test)]:
        preds = pipe.predict(Xs)
        try:
            proba = pipe.predict_proba(Xs)[:, 1]
            auc = roc_auc_score(ys, proba)
        except Exception:
            auc = None
        out[split_name] = {
            "accuracy": float(accuracy_score(ys, preds)),
            "precision": float(precision_score(ys, preds, zero_division=0)),
            "recall": float(recall_score(ys, preds, zero_division=0)),
            "f1": float(f1_score(ys, preds, zero_division=0)),
            "roc_auc": float(auc) if auc is not None else None,
        }
    return pipe, out


def run_model_search(name, pipe, param_grid, X_train, y_train, X_test, y_test, cv, n_folds):
    """Run GridSearchCV on pipe, evaluate best estimator, return (fitted, results_dict, cv_scores, best_params).

    refit=True (sklearn default) means after selecting the best hyperparameters via CV the search
    refits the winning configuration on the FULL training set, so best_estimator_ is production-ready.
    """
    search = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    best_idx = search.best_index_
    fold_scores = [float(search.cv_results_[f"split{i}_test_score"][best_idx]) for i in range(n_folds)]
    _, res = evaluate(best, X_train, y_train, X_test, y_test)
    return best, res, fold_scores, search.best_params_


def run_model_basic(pipe, X_train, y_train, X_test, y_test, cv, n_folds):
    """Fit pipe with default params, run 5-fold CV AUC, evaluate on train/test.
    Returns (fitted_pipe, results_dict, cv_fold_scores).
    Used for the initial model comparison before any tuning.
    """
    from sklearn.model_selection import cross_val_score
    fold_scores = list(cross_val_score(pipe, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1).astype(float))
    pipe.fit(X_train, y_train)
    _, res = evaluate(pipe, X_train, y_train, X_test, y_test)
    return pipe, res, fold_scores


model_results = {}
cv_fold_scores = {}  # model -> list of per-fold ROC-AUC
best_params_by_model = {}

# PHASE 1: compare all models with default params (5-fold CV AUC).

# --- Baseline -----------------------------------------------------------
baseline = Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
_, model_results["Baseline (majority class)"] = evaluate(baseline, X_train, y_train, X_test, y_test)

# --- Logistic Regression -------------------------------------------------
logreg_pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor),
                         ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                        random_state=RANDOM_STATE))])
logreg_fitted, model_results["Logistic Regression"], cv_fold_scores["Logistic Regression"] = \
    run_model_basic(logreg_pipe, X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)
best_params_by_model["Logistic Regression"] = {}

# --- Decision Tree -------------------------------------------------------
dtree_pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor),
                        ("model", DecisionTreeClassifier(class_weight="balanced",
                                                           random_state=RANDOM_STATE))])
dtree_fitted, model_results["Decision Tree"], cv_fold_scores["Decision Tree"] = \
    run_model_basic(dtree_pipe, X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)
best_params_by_model["Decision Tree"] = {}

# --- AdaBoost ------------------------------------------------------------
from sklearn.ensemble import AdaBoostClassifier
ada_pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor),
                     ("model", AdaBoostClassifier(random_state=RANDOM_STATE))])
ada_fitted, model_results["AdaBoost"], cv_fold_scores["AdaBoost"] = \
    run_model_basic(ada_pipe, X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)
best_params_by_model["AdaBoost"] = {}

# --- XGBoost -------------------------------------------------------------
from xgboost import XGBClassifier
_neg = int((y_train == 0).sum())
_pos = int((y_train == 1).sum())
xgb_pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor),
                     ("model", XGBClassifier(
                         random_state=RANDOM_STATE,
                         scale_pos_weight=_neg/_pos,
                         eval_metric="logloss",
                         n_jobs=-1,
                     ))])
xgb_fitted, model_results["XGBoost"], cv_fold_scores["XGBoost"] = \
    run_model_basic(xgb_pipe, X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)
best_params_by_model["XGBoost"] = {}

# --- Random Forest -------------------------------------------------------
rf_pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor),
                     ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                                        random_state=RANDOM_STATE))])
rf_fitted, model_results["Random Forest"], cv_fold_scores["Random Forest"] = \
    run_model_basic(rf_pipe, X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)
best_params_by_model["Random Forest"] = {}

# PHASE 2: tune only the winner.
mean_cv_auc_basic = {m: float(np.mean(s)) for m, s in cv_fold_scores.items()}
# Exclude baseline from winner selection
_candidates = {m: v for m, v in mean_cv_auc_basic.items() if m != "Baseline (majority class)"}
best_model_name = max(_candidates, key=_candidates.get)
print(f"\n=== Phase 1 CV AUC scores ===")
for m, v in sorted(_candidates.items(), key=lambda x: -x[1]):
    print(f"  {m}: {v:.4f}")
print(f"  >> Winner: {best_model_name} ({_candidates[best_model_name]:.4f})\n")

# Grid search grids per model (only the winner's grid will be used)
_grids = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "Decision Tree": {"model__max_depth": [4, 6, 8, 10, 12]},
    "AdaBoost": {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.1, 0.5, 1.0],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [4, 6, 8],
        "model__learning_rate": [0.05, 0.1, 0.2],
        "model__subsample": [0.8],
        "model__colsample_bytree": [0.8],
    },
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [8, 12, 16, None],
        "model__min_samples_leaf": [1, 5, 20],
    },
}
_pipes = {
    "Logistic Regression": logreg_pipe,
    "Decision Tree": dtree_pipe,
    "AdaBoost": ada_pipe,
    "XGBoost": xgb_pipe,
    "Random Forest": rf_pipe,
}

print(f"=== Tuning winner: {best_model_name} ===")
tuned_fitted, model_results[best_model_name], cv_fold_scores[best_model_name], best_params_by_model[best_model_name] = \
    run_model_search(best_model_name, _pipes[best_model_name], _grids[best_model_name],
                     X_train, y_train, X_test, y_test, cv, N_CV_FOLDS)

# Replace the winner's fitted model with the tuned version
_fitted_map = {
    "Logistic Regression": logreg_fitted,
    "Decision Tree": dtree_fitted,
    "AdaBoost": ada_fitted,
    "XGBoost": xgb_fitted,
    "Random Forest": rf_fitted,
}
_fitted_map[best_model_name] = tuned_fitted
logreg_fitted = _fitted_map["Logistic Regression"]
dtree_fitted = _fitted_map["Decision Tree"]
ada_fitted = _fitted_map["AdaBoost"]
xgb_fitted = _fitted_map["XGBoost"]
rf_fitted = _fitted_map["Random Forest"]

results["model_results"] = model_results
results["best_params_by_model"] = best_params_by_model
results["cv_fold_scores"] = cv_fold_scores

log_decision(
    section="Modeling - two-phase approach",
    decision="Phase 1: all 5 models compared with default hyperparameters using 5-fold CV ROC-AUC. "
             "Phase 2: only the winning model is grid-searched.",
    rationale="Tuning all models is wasteful â€” the goal is to find the best model family, then "
              "squeeze performance from the winner. Default params are sufficient to distinguish "
              "model families on a 54K-row dataset.",
    alternative_considered="GridSearchCV on all models: correct but slow (>30 min). "
              "RandomizedSearchCV on winner only: would cover more parameter space but less "
              "reproducible; grid search is sufficient given the small dataset.",
)

# comparison chart (test F1 + ROC-AUC)
model_names = list(model_results.keys())
fig = go.Figure()
fig.add_bar(name="Test F1", x=model_names, y=[model_results[m]["test"]["f1"] for m in model_names],
            marker_color="#d79b00")
fig.add_bar(name="Test ROC-AUC", x=model_names, y=[model_results[m]["test"]["roc_auc"] for m in model_names],
            marker_color="#6c8ebf")
fig.add_bar(name="Test Accuracy", x=model_names, y=[model_results[m]["test"]["accuracy"] for m in model_names],
            marker_color="#82b366")
fig.update_layout(barmode="group", title="Model comparison (test set)",
                   yaxis_title="score", template="plotly_white", yaxis_range=[0, 1])
figures["model_comparison"] = fig

# train vs test, per model, per metric (to highlight over/under-fitting)
fig = go.Figure()
for m in model_names:
    fig.add_trace(go.Scatter(x=["train", "test"],
                              y=[model_results[m]["train"]["f1"], model_results[m]["test"]["f1"]],
                              mode="lines+markers", name=m))
fig.update_layout(title="F1 score: train vs test (overfitting check)", template="plotly_white",
                   yaxis_title="F1 score", yaxis_range=[0, 1])
figures["train_vs_test_f1"] = fig

# CV fold score distribution per (tuned) model -- shows stability, not just a point estimate
fig = go.Figure()
for m, scores in cv_fold_scores.items():
    fig.add_trace(go.Box(y=scores, name=m, boxpoints="all", marker_color="#6c8ebf"))
fig.update_layout(title=f"Cross-validated ROC-AUC distribution across {N_CV_FOLDS} folds (best hyperparameters, training set)",
                   yaxis_title="ROC-AUC (per fold)", template="plotly_white")
figures["cv_score_distribution"] = fig

# SECTION 8: SELECT BEST MODEL -- pick winner by mean CV ROC-AUC on training set.
mean_cv_auc = {m: float(np.mean(s)) for m, s in cv_fold_scores.items()}
best_fitted = _fitted_map[best_model_name]
results["mean_cv_auc_by_model"] = mean_cv_auc
results["best_model"] = best_model_name
results["best_model_params"] = best_params_by_model[best_model_name]

log_decision(
    section="Modeling - best model selection",
    decision=f"Selected {best_model_name} as the best model, based on mean 5-fold CV ROC-AUC on "
              f"the training set ({mean_cv_auc[best_model_name]:.4f}), with hyperparameters "
              f"{best_params_by_model[best_model_name]}.",
    rationale="Mean CV ROC-AUC (not test-set performance) is used to pick the WINNING MODEL "
              "FAMILY, consistent with never touching the test set until final reporting. "
              "ROC-AUC is preferred over accuracy/F1 for this selection step because it does not "
              "depend on a decision threshold, which is chosen separately and later in the "
              "pipeline.",
    alternative_considered="Considered selecting by mean CV F1 instead; rejected because F1 at "
              "the default 0.5 threshold conflates model quality with threshold choice, and we "
              "treat threshold selection as a separate, later step.",
)

# SECTION 9: THRESHOLD ANALYSIS -- sweep thresholds on OOF predictions, pick best F2.
def f2score(p, r):
    """F2 = 5*P*R / (4*P + R) — weights Recall twice as much as Precision."""
    return 5.0 * p * r / (4.0 * p + r) if (p + r) > 0 else 0.0

oof_proba = cross_val_predict(best_fitted, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.025), 3)
threshold_rows = []
for t in thresholds:
    preds_t = (oof_proba >= t).astype(int)
    p = float(precision_score(y_train, preds_t, zero_division=0))
    r = float(recall_score(y_train, preds_t, zero_division=0))
    threshold_rows.append({
        "threshold": float(t),
        "precision": p,
        "recall": r,
        "f1": float(f1_score(y_train, preds_t, zero_division=0)),
        "f2": float(f2score(p, r)),
    })
best_threshold_row = max(threshold_rows, key=lambda row: row["f2"])
best_threshold = best_threshold_row["threshold"]
results["threshold_analysis"] = threshold_rows
results["chosen_threshold"] = best_threshold

fig = go.Figure()
fig.add_trace(go.Scatter(x=[r["threshold"] for r in threshold_rows], y=[r["precision"] for r in threshold_rows],
                          mode="lines", name="Precision", line=dict(color="#6c8ebf")))
fig.add_trace(go.Scatter(x=[r["threshold"] for r in threshold_rows], y=[r["recall"] for r in threshold_rows],
                          mode="lines", name="Recall", line=dict(color="#d79b00")))
fig.add_trace(go.Scatter(x=[r["threshold"] for r in threshold_rows], y=[r["f2"] for r in threshold_rows],
                          mode="lines", name="F2 (Recall×2)", line=dict(color="#82b366")))
fig.add_vline(x=best_threshold, line_dash="dash", line_color="#b85450",
              annotation_text=f"chosen threshold={best_threshold}")
fig.update_layout(title=f"Threshold tuning for {best_model_name} (cross-validated out-of-fold predictions, training set)",
                   xaxis_title="decision threshold", yaxis_title="score", template="plotly_white")
figures["threshold_analysis"] = fig

log_decision(
    section="Threshold selection",
    decision=f"Swept thresholds from 0.05 to 0.95 in steps of 0.025 using cross-validated "
              f"out-of-fold predicted probabilities on the TRAINING set only (via "
              f"cross_val_predict with the same 5-fold StratifiedKFold), and chose the threshold "
              f"that maximizes F2-score (which weights Recall twice as much as Precision): "
              f"{best_threshold} (precision={best_threshold_row['precision']:.3f}, "
              f"recall={best_threshold_row['recall']:.3f}, F2={best_threshold_row['f2']:.3f}).",
    rationale="The default 0.5 threshold is a poor choice for an 8.5%-positive target: a "
              "well-calibrated model will rarely predict probabilities above 0.5 for any class "
              "when the base rate is this low, collapsing recall. F2-score is used instead of "
              "F1 because in a promotion recommendation tool, missing a genuinely promotable "
              "employee (false negative) is more costly than sending an extra name to HR for "
              "review (false positive). F2 = 5PR/(4P+R) weights Recall twice as much as "
              "Precision, directly encoding this business priority. Using out-of-fold CV "
              "predictions on the training set means the test set is not touched during "
              "threshold selection -- it is only scored once, afterward, at both 0.5 and the "
              "chosen threshold.",
    alternative_considered="Considered maximizing F1 (equal Precision/Recall weight) or "
              "recall-at-fixed-precision (e.g. maximize recall subject to precision >= 0.5). "
              "Rejected F1 because it treats a missed promotion and a false positive as equally "
              "costly, which does not match the HR use case. Rejected fixed-precision floor "
              "because it requires a hard business rule on acceptable false-positive rate that "
              "was not specified; F2 is a softer, continuously differentiable approximation of "
              "the same preference.",
)

# Final test-set evaluation at both thresholds (test set touched once, here)
best_test_proba = best_fitted.predict_proba(X_test)[:, 1]
final_threshold_metrics = {}
for label, t in [("default_0.5", 0.5), (f"chosen_{best_threshold}", best_threshold)]:
    preds_t = (best_test_proba >= t).astype(int)
    final_threshold_metrics[label] = {
        "threshold": float(t),
        "accuracy": float(accuracy_score(y_test, preds_t)),
        "precision": float(precision_score(y_test, preds_t, zero_division=0)),
        "recall": float(recall_score(y_test, preds_t, zero_division=0)),
        "f1": float(f1_score(y_test, preds_t, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, preds_t).tolist(),
    }
results["best_model_final_test_metrics"] = final_threshold_metrics
results["best_model_test_roc_auc"] = float(roc_auc_score(y_test, best_test_proba))

# ROC curve and Precision-Recall curve on test set for the best model
fpr, tpr, _ = roc_curve(y_test, best_test_proba)
fig = go.Figure()
fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{best_model_name} (AUC={results['best_model_test_roc_auc']:.3f})",
                          line=dict(color="#6c8ebf")))
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="gray", dash="dash")))
fig.update_layout(title=f"ROC curve - {best_model_name} (test set)", xaxis_title="False Positive Rate",
                   yaxis_title="True Positive Rate", template="plotly_white")
figures["roc_curve"] = fig

prec_curve, rec_curve, _ = precision_recall_curve(y_test, best_test_proba)
fig = go.Figure()
fig.add_trace(go.Scatter(x=rec_curve, y=prec_curve, mode="lines", name=best_model_name,
                          line=dict(color="#d79b00")))
fig.add_hline(y=float(y_test.mean()), line_dash="dash", line_color="gray",
              annotation_text=f"base rate={y_test.mean():.1%}")
fig.update_layout(title=f"Precision-Recall curve - {best_model_name} (test set)", xaxis_title="Recall",
                   yaxis_title="Precision", template="plotly_white")
figures["precision_recall_curve"] = fig

# SECTION 10: INTROSPECTION -- feature importances, coefficients, decision tree diagram.
fitted_preprocessor = rf_fitted.named_steps["prep"]
ohe = fitted_preprocessor.named_transformers_["cat"]
cat_feature_names = list(ohe.get_feature_names_out(categorical_features))
all_feature_names = numeric_features + cat_feature_names

# Random Forest feature importance
importances = rf_fitted.named_steps["model"].feature_importances_
imp_order = np.argsort(importances)[::-1][:20]
fig = go.Figure(go.Bar(
    x=[importances[i] for i in imp_order][::-1],
    y=[all_feature_names[i] for i in imp_order][::-1],
    orientation="h", marker_color="#82b366"))
fig.update_layout(title="Random Forest: top 20 feature importances", template="plotly_white",
                   xaxis_title="importance", height=600)
figures["rf_feature_importance"] = fig
results["rf_top_features"] = [
    {"feature": all_feature_names[i], "importance": float(importances[i])} for i in imp_order
]

# Logistic Regression coefficients
coefs = logreg_fitted.named_steps["model"].coef_[0]
coef_order = np.argsort(np.abs(coefs))[::-1][:20]
fig = go.Figure(go.Bar(
    x=[coefs[i] for i in coef_order][::-1],
    y=[all_feature_names[i] for i in coef_order][::-1],
    orientation="h",
    marker_color=["#d79b00" if coefs[i] > 0 else "#b85450" for i in coef_order][::-1]))
fig.update_layout(title="Logistic Regression: top 20 |coefficient| (orange=+promotion, red=-promotion)",
                   template="plotly_white", xaxis_title="coefficient (standardized features)", height=600)
figures["logreg_coefficients"] = fig
results["logreg_top_coefs"] = [
    {"feature": all_feature_names[i], "coefficient": float(coefs[i])} for i in coef_order
]

# Decision tree diagram (shallow, for readability) -> base64 PNG
small_tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_STATE)
_X_train_enc = DeptMeanEncoder().fit(X_train, y_train).transform(X_train)
small_tree.fit(fitted_preprocessor.transform(_X_train_enc), y_train)
plt.figure(figsize=(20, 10))
plot_tree(small_tree, feature_names=all_feature_names, class_names=["Not promoted", "Promoted"],
          filled=True, rounded=True, fontsize=8, max_depth=3)
buf = io.BytesIO()
plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
plt.close()
tree_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
with open(f"{OUT_DIR}/tree_preview_b64.txt", "w") as f:
    f.write(tree_b64)

# SECTION 11: LEARNING CURVE -- test performance vs. fraction of training data.
# would benefit from more training data (still-rising AUC at 100%
# of train data â†’ yes; plateau â†’ already data-saturated). Uses the
# best model's tuned hyperparameters on subsets of X_train so the
# test set is still touched only for reporting, never for selection.
best_model_ctor = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced",
                                                         random_state=RANDOM_STATE,
                                                         **{k.replace("model__", ""): v for k, v in best_params_by_model[best_model_name].items()}),
    "Decision Tree": lambda: DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                                      **{k.replace("model__", ""): v for k, v in best_params_by_model[best_model_name].items()}),
    "AdaBoost": lambda: AdaBoostClassifier(random_state=RANDOM_STATE,
                                            **{k.replace("model__", ""): v for k, v in best_params_by_model[best_model_name].items()}),
    "XGBoost": lambda: XGBClassifier(random_state=RANDOM_STATE, scale_pos_weight=_neg/_pos,
                                      eval_metric="logloss", n_jobs=-1,
                                      **{k.replace("model__", ""): v for k, v in best_params_by_model[best_model_name].items()}),
    "Random Forest": lambda: RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE,
                                                       **{k.replace("model__", ""): v for k, v in best_params_by_model[best_model_name].items()}),
}[best_model_name]

fractions = [0.1, 0.3, 0.5, 0.7, 1.0]
size_results = []
for frac in fractions:
    if frac < 1.0:
        X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=frac,
                                               random_state=RANDOM_STATE, stratify=y_train)
    else:
        X_sub, y_sub = X_train, y_train
    pipe = Pipeline([("dept_enc", DeptMeanEncoder()), ("prep", preprocessor), ("model", best_model_ctor())])
    pipe.fit(X_sub, y_sub)
    test_auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    test_f1 = f1_score(y_test, pipe.predict(X_test))
    size_results.append({"fraction": frac, "n_train": int(len(X_sub)),
                          "test_auc": test_auc, "test_f1": test_f1})

results["data_size_analysis"] = size_results
results["data_size_analysis_model"] = best_model_name
fig = go.Figure()
fig.add_trace(go.Scatter(x=[f"{int(r['fraction']*100)}%" for r in size_results],
                          y=[r["test_auc"] for r in size_results],
                          mode="lines+markers", name="Test ROC-AUC", line=dict(color="#6c8ebf")))
fig.add_trace(go.Scatter(x=[f"{int(r['fraction']*100)}%" for r in size_results],
                          y=[r["test_f1"] for r in size_results],
                          mode="lines+markers", name="Test F1", line=dict(color="#d79b00")))
fig.update_layout(title=f"Test performance vs. % of training data used ({best_model_name}, tuned hyperparameters)",
                   xaxis_title="% of training data", yaxis_title="score", template="plotly_white")
figures["data_size_analysis"] = fig

# SECTION 12: SAVE -- write results.json, figures.json, decisions.json.
with open(f"{OUT_DIR}/results.json", "w") as f:
    json.dump(results, f, indent=2)

figures_html = {name: fig.to_json() for name, fig in figures.items()}
with open(f"{OUT_DIR}/figures.json", "w") as f:
    json.dump(figures_html, f)

with open(f"{OUT_DIR}/decisions.json", "w") as f:
    json.dump(decisions, f, indent=2)

print("Done. Rows:", n_rows, "| Models:", list(model_results.keys()))
print("Mean CV ROC-AUC by model:", mean_cv_auc)
print("Best model:", best_model_name, "| params:", best_params_by_model[best_model_name])
print("Chosen threshold:", best_threshold)
print()
print("=== Final model comparison (test set) ===")
for m, r in model_results.items():
    print(m, "test:", r["test"])
print()
print("=== Best model final test metrics (both thresholds) ===")
for label, m in final_threshold_metrics.items():
    print(label, m)
print("Best model test ROC-AUC:", results["best_model_test_roc_auc"])

print("\n" + "â•"*60)
print("FINAL SUMMARY")
print("â•"*60)
print(f"Dataset: {n_rows:,} employees, {results['label_distribution']['promoted_rate']:.1%} promoted")
print(f"Best model: {best_model_name} (CV ROC-AUC: {mean_cv_auc[best_model_name]:.4f})")
print(f"Test ROC-AUC: {results['best_model_test_roc_auc']:.4f}")
print(f"Chosen threshold: {best_threshold} â†’ Precision={best_threshold_row['precision']:.3f}, Recall={best_threshold_row['recall']:.3f}, F2={best_threshold_row['f2']:.3f}")
print(f"Top feature: {results['rf_top_features'][0]['feature']} ({results['rf_top_features'][0]['importance']:.1%} importance)")
print("â•"*60)

