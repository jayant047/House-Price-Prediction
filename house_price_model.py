"""
House Price Prediction - Complete Working ML Pipeline
(Preprocessing + Model Training + Tuning + Evaluation + Prediction)

Requirements: pip install pandas numpy matplotlib scikit-learn joblib
Optional    : pip install xgboost   (agar nahi hai to GradientBoosting use hoga)

Run: python house_price_model.py
Dataset: house_data.csv (same folder). Nahi mila to synthetic demo data banega.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # plots file mein save honge
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (train_test_split, KFold, cross_val_score,
                                     GridSearchCV)
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
OUT_DIR = "outputs_review2"
os.makedirs(OUT_DIR, exist_ok=True)

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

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
# 2. FEATURE LISTS
# ----------------------------------------------------------------------
TARGET = "price"
num_cols = [c for c in ["area_sqft", "bedrooms", "bathrooms", "property_age",
                        "nearby_facilities"]
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
cat_cols = [c for c in ["location", "furnishing_status"] if c in df.columns]
print("Numerical:", num_cols, "| Categorical:", cat_cols)

# ----------------------------------------------------------------------
# 3. CLEANING (row-level: target missing + IQR outliers)
# ----------------------------------------------------------------------
df = df.dropna(subset=[TARGET]).copy()

def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return max(q1 - k * iqr, 0), q3 + k * iqr

n0 = len(df)
for col in [c for c in ["area_sqft", TARGET, "property_age"] if c in df.columns]:
    lo, hi = iqr_bounds(df[col].dropna())
    # NaN rows ko mat hatao (unhe baad mein impute karenge)
    df = df[df[col].isna() | ((df[col] >= lo) & (df[col] <= hi))]
print(f"Outliers removed: {n0 - len(df)} ({(n0 - len(df)) / n0:.1%}) -> {len(df)} rows left")

X = df[num_cols + cat_cols]
y = df[TARGET]

# 80/20 split (split ke BAAD imputer/scaler/encoder fit honge -> no leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)

# ----------------------------------------------------------------------
# 4. PREPROCESSOR (Impute -> Scale / One-Hot)
# ----------------------------------------------------------------------
def make_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first",
                              sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

def build(model, log_target=False):
    pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe,
                                          func=np.log1p, inverse_func=np.expm1)
    return pipe

# ----------------------------------------------------------------------
# 5. CANDIDATE MODELS
# ----------------------------------------------------------------------
if HAS_XGB:
    boosted = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                           subsample=0.8, colsample_bytree=0.8,
                           random_state=RANDOM_STATE, n_jobs=-1)
    boosted_name = "XGBoost"
else:
    boosted = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                        max_depth=3, subsample=0.8,
                                        random_state=RANDOM_STATE)
    boosted_name = "GradientBoosting (XGBoost fallback)"

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.001, max_iter=10000),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE,
                                           n_jobs=-1),
    boosted_name: boosted,
}

# ----------------------------------------------------------------------
# 6. TRAIN + EVALUATE (raw price vs log price) + 5-fold CV
# ----------------------------------------------------------------------
def evaluate(pipe, Xtr, ytr, Xte, yte):
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    mse = mean_squared_error(yte, pred)
    return {"MAE": mean_absolute_error(yte, pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(yte, pred)}

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, mdl in models.items():
    for log_t in (False, True):
        pipe = build(mdl, log_target=log_t)
        m = evaluate(pipe, X_train, y_train, X_test, y_test)
        cv = cross_val_score(build(mdl, log_t), X_train, y_train, cv=kf, scoring="r2")
        rows.append({"Model": name, "Target": "log1p" if log_t else "raw",
                     **m, "CV_R2_mean": cv.mean(), "CV_R2_std": cv.std()})

results = (pd.DataFrame(rows).sort_values("R2", ascending=False)
           .reset_index(drop=True))
pd.set_option("display.width", 200)
print("\n=== MODEL COMPARISON (test set) ===")
print(results.round(4).to_string(index=False))
results.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)

# ----------------------------------------------------------------------
# 7. HYPERPARAMETER TUNING (GridSearchCV on Random Forest + Ridge)
# ----------------------------------------------------------------------
print("\n=== HYPERPARAMETER TUNING ===")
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
    pred = est.predict(X_test)
    tuned_rows.append({"Model": name,
                       "MAE": mean_absolute_error(y_test, pred),
                       "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                       "R2": r2_score(y_test, pred)})
print(pd.DataFrame(tuned_rows).round(4).to_string(index=False))

# ----------------------------------------------------------------------
# 8. PICK BEST MODEL, FINAL EVALUATION, SAVE
# ----------------------------------------------------------------------
candidates = {name: est for name, est in tuned.items()}
scores = {n: r2_score(y_test, e.predict(X_test)) for n, e in candidates.items()}
best_name = max(scores, key=scores.get)
best_model = candidates[best_name]
print(f"\nBEST MODEL: {best_name}  (Test R2 = {scores[best_name]:.4f})")

pred = best_model.predict(X_test)
print(f"MAE  : {mean_absolute_error(y_test, pred):.3f}")
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, pred)):.3f}")
print(f"R2   : {r2_score(y_test, pred):.4f}")

joblib.dump(best_model, f"{OUT_DIR}/best_house_price_model.joblib")
print(f"Model saved -> {OUT_DIR}/best_house_price_model.joblib")

# ----------------------------------------------------------------------
# 9. PLOTS: Actual vs Predicted, Residuals, Feature Importance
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

# Feature importance (Random Forest ho to)
rf_pipe = rf_grid.best_estimator_
feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_,
                index=feat_names).sort_values()
plt.figure(figsize=(8, 6))
imp.tail(15).plot(kind="barh")
plt.title("Top Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
plt.close()
print("\nTop features:\n", imp.sort_values(ascending=False).head(8).round(4))

# ----------------------------------------------------------------------
# 10. PREDICT ON NEW HOUSE
# ----------------------------------------------------------------------
def predict_price(model, **features):
    """Example: predict_price(model, area_sqft=1800, location='Downtown', ...)"""
    row = pd.DataFrame([features])
    for c in X.columns:                    # missing inputs -> NaN (imputer handle karega)
        if c not in row:
            row[c] = np.nan
    return float(model.predict(row[X.columns])[0])

sample_loc = X["location"].mode()[0] if "location" in X else None
example = dict(area_sqft=1800, bedrooms=3, bathrooms=2, property_age=5,
               location=sample_loc, furnishing_status="Semi-furnished")
example = {k: v for k, v in example.items() if k in X.columns}
print("\nNew house:", example)
print("Predicted price:", round(predict_price(best_model, **example), 2))

# Saved model baad mein aise load karo:
#   model = joblib.load("outputs_review2/best_house_price_model.joblib")
#   predict_price(model, area_sqft=2000, bedrooms=3, bathrooms=2, ...)
