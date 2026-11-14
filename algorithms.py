import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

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

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_std,Y_train)
Y_pred = ridge_model.predict(X_test_std)

r2 = r2_score(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
print("Ridge Regression R2 Score:", r2)
print("Ridge Regression Root Mean Squared Error:", rmse)

rfmodel = RandomForestRegressor(n_estimators=100,max_depth=10,random_state=42)
rfmodel.fit(X_train,Y_train)
rfpred = rfmodel.predict(X_test)
rf_r2 = r2_score(Y_test, rfpred)
rf_rmse = np.sqrt(mean_squared_error(Y_test, rfpred))
print("Random Forest R2 Score:", rf_r2)
print("Random Forest Root Mean Squared Error:", rf_rmse)


ridge_coefficients = np.abs(ridge_model.coef_)
ridge_importance_df = pd.DataFrame({"Feature": feature_columns, "Abs(Coefficient)": ridge_coefficients}).sort_values(by="Abs(Coefficient)", ascending=False)
print("\nRidge Regression Feature Importances")
print(ridge_importance_df.to_string(index=False))

importances = rfmodel.feature_importances_
featureimportance = pd.DataFrame({"Feature": feature_columns, "Importance": importances}).sort_values(by="Importance", ascending=False)
print("\nRandom Forest Feature Importances")
print(featureimportance.to_string(index=False))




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