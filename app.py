"""Streamlit dashboard. Run with: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import model as ml

DEFAULT_DATA = Path(__file__).parent / "insurance.csv"

st.set_page_config(page_title="Insurance Charges Analysis", page_icon="📊", layout="wide")


@st.cache_data
def load_data(file):
    return ml.prepare_training_data(pd.read_csv(file))


@st.cache_resource(show_spinner="Training and comparing models...", max_entries=5)
def train(data):
    return ml.train_models(data)


# --- Sidebar: data source ---
st.sidebar.title("Insurance EDA & Prediction")
uploaded = st.sidebar.file_uploader(
    "Use your own CSV (optional)", type=["csv"],
    help="Columns: age, sex, bmi, children, smoker, region, charges")

try:
    df, n_invalid, n_duplicates = load_data(uploaded if uploaded else DEFAULT_DATA)
except (ValueError, OSError) as error:  # covers pandas parse and encoding errors
    st.error(f"Could not load the data: {error}")
    st.stop()

st.sidebar.caption(f"Source: {uploaded.name if uploaded else 'bundled insurance.csv'}")
if n_invalid or n_duplicates:
    st.sidebar.caption(f"Removed {n_invalid} invalid and {n_duplicates} duplicate row(s).")

# --- Sidebar: filters ---
st.sidebar.subheader("Filters")
st.sidebar.caption("Apply to the Overview and Explore tabs only.")


def range_filter(label, column, cast):
    low, high = cast(df[column].min()), cast(df[column].max())
    if low == high:
        return low, high
    return st.sidebar.slider(label, low, high, (low, high))


age_range = range_filter("Age", "age", int)
bmi_range = range_filter("BMI", "bmi", float)
choices = {}
for column in ml.CATEGORICAL:
    options = sorted(df[column].unique())
    choices[column] = st.sidebar.multiselect(column.title(), options, default=options)

mask = df["age"].between(*age_range) & df["bmi"].between(*bmi_range)
for column, selected in choices.items():
    mask &= df[column].isin(selected)
view = df[mask]

results = train(df)

st.title("📊 Insurance Charges Dashboard")
overview_tab, explore_tab, model_tab, predict_tab, batch_tab = st.tabs(
    ["Overview", "Explore", "Models", "Predict", "Batch predict"])

# --- Overview ---
with overview_tab:
    if view.empty:
        st.warning("No rows match the current filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Records", f"{len(view):,}")
        c2.metric("Average charges", f"${view['charges'].mean():,.0f}")
        c3.metric("Median charges", f"${view['charges'].median():,.0f}")
        c4.metric("Smokers", f"{(view['smoker'] == 'yes').mean():.1%}")

        st.subheader("Dataset")
        st.dataframe(view, height=300)
        st.download_button("Download filtered data", view.to_csv(index=False),
                           "insurance_filtered.csv", "text/csv")

        st.subheader("Summary statistics")
        st.dataframe(view.describe())

        st.subheader("Average charges by group")
        group = st.selectbox("Group by", ["smoker", "region", "sex", "children"])
        summary = view.groupby(group)["charges"].agg(["count", "mean", "median"]).reset_index()
        st.plotly_chart(px.bar(summary, x=group, y="mean", hover_data=["count", "median"],
                               labels={"mean": "Average charges ($)"}))

# --- Explore ---
with explore_tab:
    if view.empty:
        st.warning("No rows match the current filters.")
    else:
        st.subheader("Distributions")
        col1, col2 = st.columns(2)
        for column, target, color, title in [
            ("age", col1, None, "Age distribution"),
            ("bmi", col2, None, "BMI distribution"),
            ("charges", col1, "smoker", "Charges distribution"),
            ("smoker", col2, "sex", "Smoker by sex"),
        ]:
            fig = px.histogram(view, x=column, color=color, title=title,
                               marginal=None if column == "smoker" else "box")
            fig.update_layout(bargap=0.05)
            target.plotly_chart(fig)

        st.subheader("Relationships with charges")
        col3, col4 = st.columns(2)
        x_axis = col3.selectbox("X axis", ["age", "bmi", "children"])
        color_by = col4.selectbox("Colour by", ["smoker", "sex", "region"])
        st.plotly_chart(px.scatter(view, x=x_axis, y="charges", color=color_by,
                                   marginal_x="box", marginal_y="box"))

        st.subheader("Correlation")
        encoded = view[["age", "bmi", "children", "charges"]].assign(
            smoker=(view["smoker"] == "yes").astype(int))
        if len(encoded) < 2:
            st.info("Select at least two rows to see correlations.")
        else:
            st.plotly_chart(px.imshow(encoded.corr(), text_auto=".2f", zmin=-1, zmax=1,
                                      color_continuous_scale="RdBu_r"))
            st.caption("A blank cell means that column has only one value in the selection.")

# --- Models ---
with model_tab:
    metrics, best = results["metrics"], results["best"]
    st.subheader("Model comparison")
    st.dataframe(metrics.style.format(
        {"CV RMSE": "${:,.0f}", "Test RMSE": "${:,.0f}", "Test MAE": "${:,.0f}",
         "Test R²": "{:.3f}"}))
    st.success(f"Best model: **{best}** (lowest cross-validation error)")
    st.caption("All models use all six inputs and ignore the sidebar filters. "
               "RMSE and MAE are in dollars (lower is better); R² closer to 1 is better.")

    inspect = st.selectbox("Inspect model", metrics.index)
    col5, col6 = st.columns(2)
    actual, predicted = results["y_test"], results["test_predictions"][inspect]
    fig = px.scatter(x=actual, y=predicted, title="Actual vs predicted (test data)",
                     labels={"x": "Actual charges ($)", "y": "Predicted charges ($)"})
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(),
                  line={"dash": "dash"})
    col5.plotly_chart(fig)
    importance = results["importance"][inspect]
    col6.plotly_chart(px.bar(
        x=importance.values, y=importance.index, orientation="h", title="Feature importance",
        labels={"x": "Increase in RMSE when shuffled ($)", "y": ""}))

# --- Predict ---
with predict_tab:
    st.subheader("Estimate charges")
    left, right = st.columns(2)
    age = left.slider("Age", int(df["age"].min()), int(df["age"].max()),
                      int(df["age"].median()), key="p_age")
    bmi = left.slider("BMI", float(df["bmi"].min()), float(df["bmi"].max()),
                      float(round(df["bmi"].median(), 1)), step=0.1, key="p_bmi")
    children = left.number_input("Children", 0, int(df["children"].max()), 0, step=1)
    sex = right.radio("Sex", sorted(df["sex"].unique()), horizontal=True)
    smoker = right.radio("Smoker?", ["no", "yes"], horizontal=True)
    region = right.selectbox("Region", sorted(df["region"].unique()))
    names = list(results["metrics"].index)
    chosen = right.selectbox("Model", names, index=names.index(results["best"]))

    person = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": int(children),
                            "smoker": smoker, "region": region}])
    estimator = results["models"][chosen]
    estimate = float(ml.predict(estimator, person)[0])
    low, high = ml.prediction_range(estimate, results["residuals"][chosen])

    st.metric("Estimated charges", f"${estimate:,.2f}")
    st.caption(f"Typical range (about 80% of cases): \\${low:,.0f} to \\${high:,.0f}. "
               "This is a learning project, not an insurance quote.")

    st.subheader("What if?")
    scenarios = {"Current": {}}
    scenarios["Non-smoker" if smoker == "yes" else "Smoker"] = {
        "smoker": "no" if smoker == "yes" else "yes"}
    if bmi > 25:
        scenarios["BMI of 25"] = {"bmi": 25.0}
    scenarios["10 years older"] = {"age": min(age + 10, int(df["age"].max()))}
    table = pd.concat([person.assign(**change) for change in scenarios.values()],
                      ignore_index=True)
    comparison = pd.DataFrame({"Scenario": list(scenarios),
                               "Estimate": ml.predict(estimator, table)})
    comparison["Difference"] = comparison["Estimate"] - estimate
    st.dataframe(comparison.style.format({"Estimate": "${:,.0f}", "Difference": "{:+,.0f}"}),
                 hide_index=True)
    st.caption(f"“10 years older” is capped at the oldest age in the data "
               f"({int(df['age'].max())}). These show model patterns, not cause and effect.")

# --- Batch predict ---
with batch_tab:
    st.subheader("Predict for many people at once")
    st.write(f"Upload a CSV with these columns: {', '.join(ml.FEATURES)}")
    st.download_button("Download template", df[ml.FEATURES].head(5).to_csv(index=False),
                       "batch_template.csv", "text/csv")
    batch_file = st.file_uploader("CSV to score", type=["csv"], key="batch")
    if batch_file:
        try:
            scored, skipped = ml.predict_batch(
                results["models"][results["best"]], pd.read_csv(batch_file),
                df["region"].unique())
        except ValueError as error:
            st.error(f"Could not score this file: {error}")
        else:
            if skipped:
                st.warning(f"{skipped} row(s) had missing or invalid values and were not scored.")
            st.caption(f"Scored with: {results['best']}")
            st.dataframe(scored)
            st.download_button("Download predictions", scored.to_csv(index=False),
                               "predictions.csv", "text/csv")
