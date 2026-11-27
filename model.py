"""Data cleaning, model training and prediction (no Streamlit code here)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
TARGET = "charges"
MIN_ROWS = 50
SEED = 42


def clean_features(df, require_target=False):
    """Normalise column names and values.

    Returns (cleaned_df, valid_mask). Invalid rows stay in the frame so the
    caller can decide whether to drop or report them.
    """
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    if df.columns.duplicated().any():
        raise ValueError("The file has duplicate column names.")

    numeric = NUMERIC + ([TARGET] if require_target else [])
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL:
        df[col] = df[col].astype("string").str.strip().str.lower()

    valid = df[required].notna().all(axis=1)
    valid &= df["age"].between(0, 120) & df["bmi"].between(5, 100)
    valid &= (df["children"] >= 0) & (df["children"] % 1 == 0)
    valid &= df["sex"].isin(["female", "male"]).fillna(False).astype(bool)
    valid &= df["smoker"].isin(["no", "yes"]).fillna(False).astype(bool)
    valid &= df["region"].fillna("").ne("")
    if require_target:
        valid &= df[TARGET] > 0
    return df, valid.fillna(False).astype(bool)


def prepare_training_data(df):
    """Return (training_frame, n_invalid_rows, n_duplicate_rows)."""
    df, valid = clean_features(df, require_target=True)
    good = df.loc[valid, FEATURES + [TARGET]]
    deduped = good.drop_duplicates().reset_index(drop=True)
    if len(deduped) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} valid, unique rows; found {len(deduped)}.")
    for col in CATEGORICAL:
        deduped[col] = deduped[col].astype(object)
    return deduped, int((~valid).sum()), len(good) - len(deduped)


def _add_interactions(X):
    """Smoking changes how much BMI and age matter, which a plain line misses."""
    X = X.copy()
    smoker = (X["smoker"] == "yes").astype(int)
    X["smoker_bmi"] = smoker * X["bmi"]
    X["smoker_obese"] = smoker * (X["bmi"] >= 30).astype(int)
    X["age_squared"] = X["age"] ** 2
    return X


def _pipeline(estimator, interactions=False):
    extra = ["smoker_bmi", "smoker_obese", "age_squared"] if interactions else []
    steps = []
    if interactions:
        steps.append(("interactions", FunctionTransformer(_add_interactions)))
    steps.append(("encode", ColumnTransformer([
        ("num", "passthrough", NUMERIC + extra),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
    ])))
    steps.append(("model", estimator))
    return Pipeline(steps)


def candidate_models():
    return {
        "Linear Regression": _pipeline(LinearRegression()),
        "Linear + interactions": _pipeline(LinearRegression(), interactions=True),
        "Random Forest": _pipeline(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=SEED)),
        "Gradient Boosting": _pipeline(GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED)),
    }


def _rmse(y, pred):
    return float(np.sqrt(mean_squared_error(y, pred)))


def train_models(data):
    """Compare all candidates.

    The best model is chosen by 5-fold cross-validation on the training split,
    so the test split stays untouched for an honest score. Each model is then
    refitted on all rows for making predictions.
    """
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, models, residuals, test_predictions = [], {}, {}, {}
    for name, pipe in candidate_models().items():
        oof = cross_val_predict(pipe, X_train, y_train, cv=folds)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "CV RMSE": _rmse(y_train, oof),
            "Test RMSE": _rmse(y_test, pred),
            "Test MAE": float(mean_absolute_error(y_test, pred)),
            "Test R²": float(r2_score(y_test, pred)),
        })
        residuals[name] = np.quantile(y_train - oof, [0.1, 0.9])
        test_predictions[name] = pred

    metrics = pd.DataFrame(rows).set_index("Model").sort_values("CV RMSE")
    best = metrics.index[0]

    importance = {}
    for name, pipe in candidate_models().items():
        pipe.fit(X_train, y_train)
        result = permutation_importance(
            pipe, X_test, y_test, n_repeats=5, random_state=SEED,
            scoring="neg_root_mean_squared_error")
        importance[name] = pd.Series(result.importances_mean, index=FEATURES).sort_values()
        models[name] = pipe.fit(X, y)

    return {
        "metrics": metrics,
        "best": best,
        "models": models,
        "residuals": residuals,
        "importance": importance,
        "y_test": y_test.to_numpy(),
        "test_predictions": test_predictions,
    }


def predict(model, X):
    """Predicted charges, never below zero."""
    X = X[FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = X[col].astype(object)
    return np.clip(model.predict(X), 0, None)


def prediction_range(estimate, residual_quantiles):
    """Rough 80% range from the cross-validation errors of the model."""
    low, high = residual_quantiles
    return max(0.0, estimate + min(low, 0)), max(0.0, estimate + max(high, 0))


def predict_batch(model, df, known_regions):
    """Add a predicted_charges column. Returns (result, n_skipped_rows)."""
    cleaned, valid = clean_features(df)
    valid &= cleaned["region"].isin(list(known_regions)).fillna(False).astype(bool)
    result = df.copy()
    result["predicted_charges"] = np.nan
    if valid.any():
        result.loc[valid.to_numpy(), "predicted_charges"] = predict(model, cleaned[valid]).round(2)
    return result, int((~valid).sum())
