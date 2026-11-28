"""
House Price Prediction - Compact ML Pipeline
Requirements: pip install pandas numpy matplotlib scikit-learn joblib
Run: python house_price_model.py
Dataset: house_data.csv (same folder). Nahi mila to synthetic demo data banega.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
OUT_DIR = "outputs_review2"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
def make_synthetic(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    locs = ["Downtown", "Suburb_A", "Suburb_B", "Midtown", "Outskirts"]
    loc_effect = {"Downtown": 40, "Midtown": 25, "Suburb_A": 10,
                  "Suburb_B": 5, "Outskirts": 0}
    area = rng.gamma(shape=6, scale=300, size=n).round(0)
    bedrooms = np.clip((area / 700 + rng.normal(0, 0.6, n)).round(), 1, 6)
    bathrooms = np.clip((bedrooms * 0.7 + rng.normal(0, 0.5, n)).round(), 1, 5)
    age = rng.gamma(shape=2, scale=7, size=n).round(1)
    location = rng.choice(locs, n, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    furnishing = rng.choice(["Unfurnished", "Semi-furnished", "Furnished"],
                            n, p=[0.3, 0.45, 0.25])
    furn_effect = pd.Series(furnishing).map(
        {"Unfurnished": 0, "Semi-furnished": 5, "Furnished": 10}).values
    price = (0.03 * area + 3 * bathrooms + 2 * bedrooms - 0.4 * age
             + pd.Series(location).map(loc_effect).values + furn_effect
             + rng.normal(0, 8, n))
    price = np.exp(np.log(np.clip(price, 5, None)) + rng.normal(0, 0.15, n))
    d = pd.DataFrame({
        "area_sqft": area, "location": location, "bedrooms": bedrooms,
        "bathrooms": bathrooms, "property_age": age,
        "furnishing_status": furnishing, "price": price.round(2),
    })
    for col, frac in [("area_sqft", .02), ("bathrooms", .015),
                      ("property_age", .03), ("furnishing_status", .01),
                      ("location", .005)]:
        d.loc[d.sample(frac=frac, random_state=1).index, col] = np.nan
    return d


if os.path.exists("house_data.csv"):
    df = pd.read_csv("house_data.csv")
    print("Loaded house_data.csv", df.shape)
else:
    print("house_data.csv nahi mili -> synthetic demo data use ho raha hai")
    df = make_synthetic()

# ----------------------------------------------------------------------
# 2. FEATURES
# ----------------------------------------------------------------------
TARGET = "price"
num_cols = [c for c in ["area_sqft", "bedrooms", "bathrooms", "property_age",
                        "nearby_facilities"]
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
cat_cols = [c for c in ["location", "furnishing_status"] if c in df.columns]
print("Numerical:", num_cols, "| Categorical:", cat_cols)

# ----------------------------------------------------------------------
# 3. CLEANING (target missing + IQR outliers)
# ----------------------------------------------------------------------
df = df.dropna(subset=[TARGET]).copy()
n0 = len(df)
for col in [c for c in ["area_sqft", TARGET, "property_age"] if c in df.columns]:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = max(q1 - 1.5 * iqr, 0), q3 + 1.5 * iqr
    df = df[df[col].isna() | ((df[col] >= lo) & (df[col] <= hi))]
print(f"Outliers removed: {n0 - len(df)} ({(n0 - len(df)) / n0:.1%}) -> {len(df)} rows left")

X = df[num_cols + cat_cols]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)


# ----------------------------------------------------------------------
# 4. PREPROCESSOR
# ----------------------------------------------------------------------
def make_preprocessor():
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore",
                                               drop="first", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])


# ----------------------------------------------------------------------
# 5. HYPERPARAMETER TUNING (Random Forest + Ridge)
# ----------------------------------------------------------------------
print("\n=== HYPERPARAMETER TUNING ===")
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rf_grid = GridSearchCV(
    Pipeline([("prep", make_preprocessor()),
              ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))]),
    param_grid={"model__n_estimators": [200, 400],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 3]},
    cv=kf, scoring="r2", n_jobs=-1)
rf_grid.fit(X_train, y_train)
print("RF best params :", rf_grid.best_params_)
print("RF best CV R2  :", round(rf_grid.best_score_, 4))

ridge_grid = GridSearchCV(
    Pipeline([("prep", make_preprocessor()), ("model", Ridge())]),
    param_grid={"model__alpha": [0.01, 0.1, 1, 10, 100]},
    cv=kf, scoring="r2")
ridge_grid.fit(X_train, y_train)
print("Ridge best alpha:", ridge_grid.best_params_, "| CV R2:",
      round(ridge_grid.best_score_, 4))

tuned = {"Tuned Random Forest": rf_grid.best_estimator_,
         "Tuned Ridge": ridge_grid.best_estimator_}
tuned_rows = []
for name, est in tuned.items():
    p = est.predict(X_test)
    tuned_rows.append({"Model": name,
                       "MAE": mean_absolute_error(y_test, p),
                       "RMSE": np.sqrt(mean_squared_error(y_test, p)),
                       "R2": r2_score(y_test, p)})
print(pd.DataFrame(tuned_rows).round(4).to_string(index=False))

# ----------------------------------------------------------------------
# 6. BEST MODEL, FINAL EVALUATION, SAVE
# ----------------------------------------------------------------------
scores = {n: r2_score(y_test, e.predict(X_test)) for n, e in tuned.items()}
best_name = max(scores, key=scores.get)
best_model = tuned[best_name]
print(f"\nBEST MODEL: {best_name}  (Test R2 = {scores[best_name]:.4f})")

pred = best_model.predict(X_test)
print(f"MAE  : {mean_absolute_error(y_test, pred):.3f}")
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, pred)):.3f}")
print(f"R2   : {r2_score(y_test, pred):.4f}")

joblib.dump(best_model, f"{OUT_DIR}/best_house_price_model.joblib")
print(f"Model saved -> {OUT_DIR}/best_house_price_model.joblib")

# ----------------------------------------------------------------------
# 7. PLOTS
# ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(y_test, pred, alpha=0.6)
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax[0].plot(lims, lims, "r--")
ax[0].set(xlabel="Actual Price", ylabel="Predicted Price", title="Actual vs Predicted")
ax[1].hist(y_test - pred, bins=30)
ax[1].set(xlabel="Residual (Actual - Predicted)", title="Residual Distribution")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/actual_vs_predicted.png", dpi=120)
plt.close()

rf_pipe = rf_grid.best_estimator_
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_,
                index=rf_pipe.named_steps["prep"].get_feature_names_out()).sort_values()
plt.figure(figsize=(8, 6))
imp.tail(15).plot(kind="barh")
plt.title("Top Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
plt.close()
print("\nTop features:\n", imp.sort_values(ascending=False).head(8).round(4))


# ----------------------------------------------------------------------
# 8. PREDICT ON NEW HOUSE
# ----------------------------------------------------------------------
def predict_price(model, **features):
    row = pd.DataFrame([features])
    for c in X.columns:                    # missing inputs -> NaN (imputer handle karega)
        if c not in row:
            row[c] = np.nan
    return float(model.predict(row[X.columns])[0])


example = dict(area_sqft=1800, bedrooms=3, bathrooms=2, property_age=5,
               location=X["location"].mode()[0] if "location" in X else None,
               furnishing_status="Semi-furnished")
example = {k: v for k, v in example.items() if k in X.columns}
print("\nNew house:", example)
print("Predicted price:", round(predict_price(best_model, **example), 2))
