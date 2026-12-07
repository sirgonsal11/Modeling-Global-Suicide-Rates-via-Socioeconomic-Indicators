import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from functools import partial
from sklearn.model_selection import KFold, GridSearchCV, RandomizedSearchCV

data= pd.read_csv("merged.csv")
feature_columns = [
    "Year",
    "Schizophrenia (%)",
    "Bipolar disorder (%)",
    "Eating disorders (%)",
    "Anxiety disorders (%)",
    "Drug use disorders (%)",
    "Depression (%)",
    "Alcohol use disorders (%)",
    "gdp_per_capita_usd",
]
X = data[feature_columns].to_numpy()
Y = data["suicide_rate_per_100k"].to_numpy()

X_train, X_test, Y_train, Y_test = train_test_split(X, Y,test_size=0.2,random_state=42)
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"

def summarize_cv(name, search):
    idx = search.best_index_
    train_rmse = -search.cv_results_["mean_train_score"][idx]
    val_rmse = -search.cv_results_["mean_test_score"][idx]
    val_std = search.cv_results_["std_test_score"][idx]
    print(f"{name}")
    print(f"  Best Params:   {search.best_params_}")
    print(f"  CV Train RMSE: {train_rmse:.4f} | CV Val RMSE: {val_rmse:.4f} ± {val_std:.4f}")

ridge_cv = GridSearchCV(
    Ridge(),
    param_grid={"alpha": np.logspace(-3, 4, 30)},
    cv=cv,
    scoring=scoring,
    n_jobs=-1,
)
ridge_cv.fit(X_train_std, Y_train)
ridge_model = ridge_cv.best_estimator_
print("Best Ridge Params:", ridge_cv.best_params_)

Y_pred = ridge_model.predict(X_test_std)

r2 = r2_score(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
print("Ridge Regression R2 Score:", r2)
print("Ridge Regression Root Mean Squared Error:", rmse)

rf_cv = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_distributions={
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    n_iter=25,
    cv=cv,
    scoring=scoring,
    random_state=42,
    n_jobs=-1,
)
rf_cv.fit(X_train, Y_train)
rfmodel = rf_cv.best_estimator_
print("Best RF Params:", rf_cv.best_params_)
rfpred = rfmodel.predict(X_test)
rf_r2 = r2_score(Y_test, rfpred)
rf_rmse = np.sqrt(mean_squared_error(Y_test, rfpred))
print("Random Forest R2 Score:", rf_r2)
print("Random Forest Root Mean Squared Error:", rf_rmse)

sigma_train = np.std(Y_train)
eps_grid = [round(f * sigma_train, 4) for f in (0.01, 0.05, 0.1, 0.25)]
lap_kernels = [partial(laplacian_kernel, gamma=g) for g in [0.01, 0.05, 0.1, 0.5, 1.0]]

svr_configs = {
    "SVR (Poly)": GridSearchCV(
        SVR(kernel="poly"),
        {"degree": [2, 3, 4], "C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.1], "epsilon": eps_grid},
        cv=cv, scoring=scoring, n_jobs=-1,
    ),
    "SVR (RBF)": GridSearchCV(
        SVR(kernel="rbf"),
        {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.1, 1.0], "epsilon": eps_grid},
        cv=cv, scoring=scoring, n_jobs=-1,
    ),
    "SVR (Laplacian)": GridSearchCV(
        SVR(),
        {"kernel": lap_kernels, "C": [0.1, 1.0, 10.0, 100.0], "epsilon": eps_grid},
        cv=cv, scoring=scoring, n_jobs=-1,
    ),
}

svr_results = {}

for name, model in svr_configs.items():
    model.fit(X_train_std, Y_train)
    best_model = model.best_estimator_
    preds = model.predict(X_test_std)

    k_r2 = r2_score(Y_test, preds)
    k_rmse = np.sqrt(mean_squared_error(Y_test, preds))

    svr_results[name] = {
        "model": model,
        "pred": preds,
        "r2": k_r2,
        "rmse": k_rmse,
    }
    print(f"{name} -> Best Params: {model.best_params_}")
    print(f"{name} -> R2 Score: {k_r2:.4f} | RMSE: {k_rmse:.4f}")

sigma_test = np.std(Y_test)
print(f"Target Std Dev (sigma on Y_test): {sigma_test:.4f}\n")

model_rmses = {
    "Ridge Regression": rmse,
    "Random Forest": rf_rmse,
    "SVR (Poly)": svr_results["SVR (Poly)"]["rmse"],
    "SVR (RBF)": svr_results["SVR (RBF)"]["rmse"],
    "SVR (Laplacian)": svr_results["SVR (Laplacian)"]["rmse"],
}

for name, m_rmse in model_rmses.items():
    passed = m_rmse < sigma_test
    print(f"{name:18s} -> RMSE: {m_rmse:.4f} | RMSE < sigma? {passed}")

bins = np.quantile(Y_train, [0.2, 0.4, 0.6, 0.8])
Y_test_5class = np.digitize(Y_test, bins)


ridge_f1 = f1_score(Y_test_5class, np.digitize(Y_pred, bins), average="weighted")
rf_f1 = f1_score(Y_test_5class, np.digitize(rfpred, bins), average="weighted")
svr_rbf_f1 = f1_score(Y_test_5class, np.digitize(svr_results["SVR (RBF)"]["pred"], bins), average="weighted")
svr_lap_f1 = f1_score(Y_test_5class, np.digitize(svr_results["SVR (Laplacian)"]["pred"], bins), average="weighted")
svr_pol_f1 = f1_score(Y_test_5class, np.digitize(svr_results["SVR (Poly)"]["pred"], bins), average ="weighted")

print("\n--- 5-Class Weighted F1 Scores ---")
print(f"Ridge Regression F1 Score: {ridge_f1:.4f}")
print(f"Random Forest F1 Score:    {rf_f1:.4f}")
print(f"SVR (RBF) F1 Score:        {svr_rbf_f1:.4f}")
print(f"SVR (Laplacian) F1 Score:  {svr_lap_f1:.4f}")
print(f"SVR (Poly) F1 Score:  {svr_pol_f1:.4f}")



ridge_coefficients = np.abs(ridge_model.coef_)
ridge_importance_df = pd.DataFrame({"Feature": feature_columns, "Abs(Coefficient)": ridge_coefficients}).sort_values(by="Abs(Coefficient)", ascending=False)
print("\nRidge Regression Feature Importances")
print(ridge_importance_df.to_string(index=False))

importances = rfmodel.feature_importances_
featureimportance = pd.DataFrame({"Feature": feature_columns, "Importance": importances}).sort_values(by="Importance", ascending=False)
print("\nRandom Forest Feature Importances")
print(featureimportance.to_string(index=False))

svr_imp_dfs = {}
for name, info in svr_results.items():
    perm = permutation_importance(
        info["model"],
        X_test_std,
        Y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
    )
    svr_imp_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": perm.importances_mean,
    }).sort_values(by="Importance", ascending=False)

    svr_imp_dfs[name] = svr_imp_df.rename(columns={"Importance": name})
    print(f"\n{name} Feature Importances")
    print(svr_imp_df.to_string(index=False))


plot_df = pd.DataFrame(
    {"actual": Y_test,"rf_predicted": rfpred,"ridge_predicted": Y_pred,}
)
sampled_df = plot_df.sample(n=150, random_state=42).copy().sort_values(by="actual").reset_index(drop=True)

plt.figure(figsize=(12,7), dpi=300)
x_indices = np.arange(len(sampled_df))

plt.scatter(
    x_indices,
    sampled_df["actual"],
    color="#e74c3c",
    label="Actual Suicide Rate",
    marker="o",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.scatter(
    x_indices,
    sampled_df["rf_predicted"],
    color="#3498db",
    label="RF Predicted Suicide Rate",
    marker="^",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.scatter(
    x_indices,
    sampled_df["ridge_predicted"],
    color="#2ecc71",
    label="Ridge Predicted Suicide Rate",
    marker="s",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.title(
    "Ranked Actual vs. Predicted Suicide Rates \n(Random Forest & Ridge - 150 Random Test Samples)",
    fontsize=10,
    fontweight="bold",
    pad=15,
)
plt.xlabel(
    "Test Samples (Sorted in Ascending Order of Actual Rate)",
    fontsize=10,
    labelpad=10,
)
plt.ylabel("Suicide Rate (per 100k)", fontsize=8, labelpad=10)

plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
plt.tight_layout()
plt.show()




svr_plot_df = pd.DataFrame({
    "actual": Y_test,
    "svr_laplacian": svr_results["SVR (Laplacian)"]["pred"],
    "svr_rbf": svr_results["SVR (RBF)"]["pred"],
    "svr_poly": svr_results["SVR (Poly)"]["pred"],
})
svr_sampled_df = (
    svr_plot_df.sample(n=150, random_state=42)
    .copy()
    .sort_values(by="actual")
    .reset_index(drop=True)
)

plt.figure(figsize=(12, 7), dpi=300)
x_indices = np.arange(len(svr_sampled_df))

plt.scatter(
    x_indices,
    svr_sampled_df["actual"],
    color="#e74c3c",
    label="Actual Suicide Rate",
    marker="o",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.scatter(
    x_indices,
    svr_sampled_df["svr_laplacian"],
    color="#9b59b6",
    label="SVR (Laplacian) Predicted",
    marker="^",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.scatter(
    x_indices,
    svr_sampled_df["svr_rbf"],
    color="#f39c12",
    label="SVR (RBF) Predicted",
    marker="s",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)
plt.scatter(
    x_indices,
    svr_sampled_df["svr_poly"],
    color="#1abc9c",
    label="SVR (Poly) Predicted",
    marker="d",
    s=10,
    edgecolors="black",
    linewidths=0.3,
    alpha=0.8,
)

plt.title(
    "Ranked Actual vs. Predicted Suicide Rates \n(SVR Kernels: Laplacian, RBF & Poly - 150 Random Test Samples)",
    fontsize=10,
    fontweight="bold",
    pad=15,
)
plt.xlabel(
    "Test Samples (Sorted in Ascending Order of Actual Rate)",
    fontsize=10,
    labelpad=10,
)
plt.ylabel("Suicide Rate (per 100k)", fontsize=8, labelpad=10)

plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
plt.tight_layout()
plt.show()


comparison_df = pd.merge(
    ridge_importance_df, featureimportance, on="Feature"
)
comparison_df = comparison_df.sort_values(by="Importance", ascending=True)
fig, axes = plt.subplots(1, 2, figsize=(14, max(6, len(feature_columns) * 0.35)), dpi=300, sharey=True)
axes[0].barh(
    comparison_df["Feature"],
    comparison_df["Abs(Coefficient)"],
    color="#2ecc71",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.85,
)
axes[0].set_title(
    "Ridge Regression",
    fontsize=8,
    fontweight="bold",
    pad=10,
)
axes[0].set_xlabel("Absolute Coefficient Value", fontsize=8)
axes[0].set_ylabel("Features", fontsize=8)
axes[0].tick_params(axis='y', labelsize=6)
axes[0].grid(axis="x", linestyle="--", alpha=0.5)
axes[1].barh(
    comparison_df["Feature"],
    comparison_df["Importance"],
    color="#3498db",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.85,
)
axes[1].set_title(
    "Random Forest",
    fontsize=8,
    fontweight="bold",
    pad=10,
)
axes[1].set_xlabel("Importance Score", fontsize=8)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)
plt.suptitle(
    "Feature Importance: Ridge Regression vs. Random Forest",
    fontsize=8,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout()
plt.show()


svr_comparison_df = (
    svr_imp_dfs["SVR (Laplacian)"]
    .merge(svr_imp_dfs["SVR (RBF)"], on="Feature")
    .merge(svr_imp_dfs["SVR (Poly)"], on="Feature")
    .sort_values(by="SVR (Laplacian)", ascending=True)
)

fig, axes = plt.subplots(1, 3, figsize=(16, max(6, len(feature_columns) * 0.35)), dpi=300, sharey=True)

axes[0].barh(
    svr_comparison_df["Feature"],
    svr_comparison_df["SVR (Laplacian)"],
    color="#9b59b6",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.85,
)
axes[0].set_title("SVR (Laplacian)", fontsize=8, fontweight="bold", pad=10)
axes[0].set_xlabel("Permutation Importance \n (R² Drop)", fontsize=6)
axes[0].set_ylabel("Features", fontsize=8)
axes[0].tick_params(axis="y", labelsize=6)
axes[0].grid(axis="x", linestyle="--", alpha=0.5)

axes[1].barh(
    svr_comparison_df["Feature"],
    svr_comparison_df["SVR (RBF)"],
    color="#f39c12",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.85,
)
axes[1].set_title("SVR (RBF)", fontsize=8, fontweight="bold", pad=10)
axes[1].set_xlabel("Permutation Importance \n (R² Drop)", fontsize=6)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)

axes[2].barh(
    svr_comparison_df["Feature"],
    svr_comparison_df["SVR (Poly)"],
    color="#1abc9c",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.85,
)
axes[2].set_title("SVR (Poly)", fontsize=8, fontweight="bold", pad=10)
axes[2].set_xlabel("Permutation Importance \n(R² Drop)", fontsize=6)
axes[2].grid(axis="x", linestyle="--", alpha=0.5)

plt.suptitle(
    "Feature Importance: SVR (Laplacian) vs. SVR (RBF) vs. SVR (Poly)",
    fontsize=8,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout()
plt.show()




ridge_rmse = rmse
models = ["Ridge Regression", "Random Forest"]
r2_scores = [r2, rf_r2]
rmse_scores = [ridge_rmse, rf_rmse]

x = np.arange(len(models))
width = 0.30
fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

ax2 = ax1.twinx()
bars1 = ax1.bar(
    x - width / 2,
    r2_scores,
    width,
    label="R² Score (Higher is better)",
    color="#2ecc71",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)
bars2 = ax2.bar(
    x + width / 2,
    rmse_scores,
    width,
    label="RMSE (Lower is better)",
    color="#e74c3c",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)
ax1.set_xlabel("Models", fontsize=10, fontweight="bold", labelpad=8)
ax1.set_ylabel("R² Score", fontsize=10, color="#27ae60", fontweight="bold")
ax2.set_ylabel("Root Mean Squared Error (RMSE)", fontsize=10, color="#c0392b", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9, fontweight="bold")

ax1.set_ylim(0, 1.05) 
ax2.set_ylim(
    0, max(rmse_scores) * 1.2
)
ax1.grid(axis="y", linestyle="--", alpha=0.4)

lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(
    lines_1 + lines_2,
    labels_1 + labels_2,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    fontsize=9,
    frameon=True,
    facecolor="white",
)

plt.title(
    "Model Performance Comparison: R² Score vs. RMSE",
    fontsize=11,
    fontweight="bold",
    pad=25,
)
plt.tight_layout()
plt.show()



svr_models = ["SVR (Laplacian)", "SVR (RBF)", "SVR (Poly)"]
svr_r2_scores = [svr_results[m]["r2"] for m in svr_models]
svr_rmse_scores = [svr_results[m]["rmse"] for m in svr_models]

x = np.arange(len(svr_models))
width = 0.30
fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

ax2 = ax1.twinx()
bars1 = ax1.bar(
    x - width / 2,
    svr_r2_scores,
    width,
    label="R² Score (Higher is better)",
    color="#2ecc71",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)
bars2 = ax2.bar(
    x + width / 2,
    svr_rmse_scores,
    width,
    label="RMSE (Lower is better)",
    color="#e74c3c",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)
ax1.set_xlabel("SVR Kernels", fontsize=10, fontweight="bold", labelpad=8)
ax1.set_ylabel("R² Score", fontsize=10, color="#27ae60", fontweight="bold")
ax2.set_ylabel("Root Mean Squared Error (RMSE)", fontsize=10, color="#c0392b", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(svr_models, fontsize=9, fontweight="bold")

ax1.set_ylim(0, 1.05)
ax2.set_ylim(0, max(svr_rmse_scores) * 1.2)
ax1.grid(axis="y", linestyle="--", alpha=0.4)

lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(
    lines_1 + lines_2,
    labels_1 + labels_2,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    fontsize=9,
    frameon=True,
    facecolor="white",
)

plt.title(
    "SVR Kernel Performance Comparison: R² Score vs. RMSE",
    fontsize=11,
    fontweight="bold",
    pad=25,
)
plt.tight_layout()
plt.show()





all_models = [
    "SVR (Laplacian)",
    "Random Forest",
    "SVR (RBF)",
    "SVR (Poly)",
    "Ridge Regression",
]
all_f1_scores = [
    svr_lap_f1,
    rf_f1,
    svr_rbf_f1,
    svr_pol_f1,
    ridge_f1,
]
colors = ["#9b59b6", "#3498db", "#f39c12", "#1abc9c", "#2ecc71"]

fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
bars = ax.bar(
    all_models,
    all_f1_scores,
    width=0.5,
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)

# Value labels on top of each bar
for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.015,
        f"{bar.get_height():.4f}",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
    )

     #Random guessing baseline for 5 equal classes (1/5 = 0.20)
ax.axhline(
    0.20,
    color="#7f8c8d",
    linestyle=":",
    linewidth=1.1,
    label="Random Baseline (0.2000)",
)

ax.set_title(
    "Model Comparison: 5-Class Weighted F1 Score",
    fontsize=11,
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("Models", fontsize=10, fontweight="bold", labelpad=8)
ax.set_ylabel("5-Class Weighted F1 Score", fontsize=10, fontweight="bold")
ax.set_ylim(0, 1.0)
ax.tick_params(axis="x", labelsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

plt.tight_layout()
plt.show()

ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
svr_lap_pipe = make_pipeline(StandardScaler(), SVR(kernel=laplacian_kernel, C=10.0))

ridge_cv_pred = cross_val_predict(ridge_pipe, X, Y, cv=5)
svr_lap_cv_pred = cross_val_predict(svr_lap_pipe, X, Y, cv=5)

country_res_df = pd.DataFrame({
    "Country": data["Entity"],
    "Year": data["Year"],
    "actual": Y,
    "ridge_pred": ridge_cv_pred,
    "svr_lap_pred": svr_lap_cv_pred,
})

country_res_df["ridge_res"] = country_res_df["actual"] - country_res_df["ridge_pred"]
country_res_df["svr_lap_res"] = country_res_df["actual"] - country_res_df["svr_lap_pred"]

country_summary = country_res_df.groupby("Country").agg(
    n_years=("Year", "count"),
    actual_mean=("actual", "mean"),
    ridge_mean_res=("ridge_res", "mean"),
    ridge_pct_under=("ridge_res", lambda s: (s > 0).mean() * 100),
    svr_lap_mean_res=("svr_lap_res", "mean"),
    svr_lap_pct_under=("svr_lap_res", lambda s: (s > 0).mean() * 100),
).reset_index()

country_summary["both_underpredicted"] = (
    (country_summary["n_years"] >= 5)
    & (country_summary["ridge_pct_under"] >= 80)
    & (country_summary["svr_lap_pct_under"] >= 80)
)

country_summary["both_overpredicted"] = (
    (country_summary["n_years"] >= 5)
    & (country_summary["ridge_pct_under"] <= 20)
    & (country_summary["svr_lap_pct_under"] <= 20)
)

country_ranking = country_summary.sort_values(by="svr_lap_mean_res", ascending=False).reset_index(drop=True)

print("\n--- Full Country Residual Ranking (Sorted by SVR Laplacian Mean Residual) ---")
print(country_ranking.to_string(index=False))

consistently_higher = country_ranking[country_ranking["both_underpredicted"]].head(10)
consistently_lower = country_ranking[country_ranking["both_overpredicted"]].tail(10)

print("\n--- Top 10 Consistently Underpredicted Countries (Both Models >= 80% of Years) ---")
print(consistently_higher.to_string(index=False))

print("\n--- Top 10 Consistently Overpredicted Countries (Both Models <= 20% of Years) ---")
print(consistently_lower.to_string(index=False))

top_outliers = pd.concat([consistently_higher, consistently_lower]).sort_values(by="svr_lap_mean_res", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8), dpi=120)
y_pos = np.arange(len(top_outliers))
height = 0.35

ax.barh(
    y_pos - height / 2,
    top_outliers["ridge_mean_res"],
    height,
    label="Ridge Regression",
    color="#2ecc71",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)
ax.barh(
    y_pos + height / 2,
    top_outliers["svr_lap_mean_res"],
    height,
    label="SVR (Laplacian)",
    color="#9b59b6",
    edgecolor="black",
    linewidth=0.5,
    alpha=0.85,
)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(top_outliers["Country"], fontsize=9)
ax.set_xlabel("Mean Residual: Actual - Predicted (per 100k)", fontsize=10, fontweight="bold", labelpad=8)
ax.set_ylabel("Country", fontsize=10, fontweight="bold")
ax.set_title(
    "Country-Level Residual Comparison: Ridge Regression vs. SVR (Laplacian)\n(Positive = Underpredicted | Negative = Overpredicted)",
    fontsize=10,
    fontweight="bold",
    pad=12,
)
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white")

plt.subplots_adjust(left=0.22, right=0.96, top=0.90, bottom=0.10)
plt.savefig("country_residuals.png", dpi=300, bbox_inches="tight")
plt.show()
