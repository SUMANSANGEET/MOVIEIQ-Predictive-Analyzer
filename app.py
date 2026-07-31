"""
MovieIQ — Predictive Analytics on Film Success
Streamlit dashboard: upload your own movies.csv (or use the bundled default),
then explore EDA + statistical tests + a Random Forest success prediction.

Run locally:
    streamlit run MovieIQ.py

Deploy on Streamlit Community Cloud:
    Push this file + movies.csv (default dataset) + requirements.txt to a
    GitHub repo, then point Streamlit Cloud at MovieIQ.py as the main file.
    Users can still upload their own CSV from the deployed app's sidebar.
"""

import ast

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
)

st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")

PALETTE = {"success": "#2ecc71", "fail": "#e74c3c"}


# ─────────────────────────────────────────────────────────────────────────
# Data loading & preprocessing (cached so it only runs once per session)
# ─────────────────────────────────────────────────────────────────────────
def parse_genres(cell):
    if pd.isna(cell):
        return []
    text = str(cell).strip()
    if not text or text.lower() == "nan":
        return []
    # TMDB-style stringified list of dicts, e.g. "[{'id': 18, 'name': 'Drama'}]"
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [g.get("name", str(g)) if isinstance(g, dict) else str(g) for g in parsed]
    except (ValueError, SyntaxError):
        pass
    # Fallback: delimiter-separated plain genre names, e.g. "Action|Drama" or "Action, Drama"
    for delim in ["|", ",", ";", "/"]:
        if delim in text:
            return [g.strip() for g in text.split(delim) if g.strip()]
    return [text]


REQUIRED_COLUMNS = {"budget", "revenue", "popularity", "runtime", "vote_average", "title", "genres"}
NUMERIC_COLUMNS = ["budget", "revenue", "popularity", "runtime", "vote_average"]


def validate_columns(df: pd.DataFrame) -> set:
    """Returns the set of required columns missing from df."""
    return REQUIRED_COLUMNS - set(df.columns)


@st.cache_data(show_spinner=False)
def load_data(source):
    """source: a file path (str) or raw CSV bytes (from an uploaded file).
    Returns (dataframe, rows_dropped_due_to_bad_numeric_or_zero_values)."""
    import io
    if isinstance(source, (bytes, bytearray)):
        df = pd.read_csv(io.BytesIO(source))
    else:
        df = pd.read_csv(source)

    missing = validate_columns(df)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    # Coerce numeric columns; rows that can't be parsed become NaN and get dropped below
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=NUMERIC_COLUMNS)
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].reset_index(drop=True)
    dropped = before - len(df)

    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    df["genre_list"] = df["genres"].apply(parse_genres)
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df["n_genres"] = df["genre_list"].apply(len)
    return df, dropped


@st.cache_resource
def train_model(df: pd.DataFrame):
    mlb = MultiLabelBinarizer()
    genre_encoded = pd.DataFrame(
        mlb.fit_transform(df["genre_list"]),
        columns=[f"genre_{g}" for g in mlb.classes_],
        index=df.index,
    )
    feature_cols = ["budget", "popularity", "runtime", "vote_average", "n_genres"]
    X = pd.concat([df[feature_cols], genre_encoded], axis=1)
    y = df["success"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return model, mlb, X.columns.tolist(), metrics, importances


df_full, model, mlb, feature_columns, metrics, importances = None, None, None, None, None, None


# ─────────────────────────────────────────────────────────────────────────
# Sidebar — dataset upload + filters
# ─────────────────────────────────────────────────────────────────────────
st.sidebar.title("🎬 MovieIQ")

st.sidebar.subheader("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your own movies.csv",
    type=["csv"],
    help=(
        "Required columns: budget, revenue, popularity, runtime, vote_average, "
        "title, genres. Genres can be TMDB-style ([{'name': 'Drama'}]) or plain "
        "delimited text (e.g. 'Action|Drama')."
    ),
)

DEFAULT_DATA_PATH = "movies.csv"
using_default = True
load_error = None

if uploaded_file is not None:
    try:
        df_full, rows_dropped = load_data(uploaded_file.getvalue())
        using_default = False
        if len(df_full) == 0:
            load_error = "The uploaded file has no valid rows after cleaning (check numeric columns and budget/revenue > 0)."
            df_full = None
    except Exception as e:
        load_error = f"Couldn't use '{uploaded_file.name}': {e}"

if df_full is None:
    try:
        df_full, rows_dropped = load_data(DEFAULT_DATA_PATH)
        using_default = True
    except Exception as e:
        st.sidebar.error(f"Could not load default dataset either: {e}")
        st.error("No usable dataset available. Please upload a valid movies.csv.")
        st.stop()

if load_error:
    st.sidebar.error(f"⚠️ {load_error}\n\nFalling back to the default bundled dataset.")
elif not using_default:
    st.sidebar.success(f"✅ Using **{uploaded_file.name}** — {len(df_full):,} rows loaded.")
else:
    st.sidebar.info("Using the default bundled `movies.csv`. Upload your own CSV above to analyze different data.")

if rows_dropped > 0:
    st.sidebar.caption(
        f"({rows_dropped:,} row(s) dropped: missing/non-numeric fields or budget/revenue ≤ 0.)"
    )

model, mlb, feature_columns, metrics, importances = train_model(df_full)
all_genres = sorted(mlb.classes_)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
selected_genres = st.sidebar.multiselect(
    "Genre", options=all_genres, default=[],
    help="Leave empty to include all genres.",
)
min_vote = st.sidebar.slider(
    "Minimum vote average", min_value=0.0, max_value=10.0, value=0.0, step=0.1,
)

df = df_full.copy()
if selected_genres:
    df = df[df["genre_list"].apply(lambda gl: any(g in gl for g in selected_genres))]
df = df[df["vote_average"] >= min_vote]

st.sidebar.markdown("---")
st.sidebar.metric("Movies matching filters", f"{len(df):,} / {len(df_full):,}")
st.sidebar.caption(
    "Success rule: revenue > budget. This app trains a Random Forest on the "
    "*full* dataset once per upload (cached); the filters above only change "
    "what the charts and stats display, not what the model was trained on."
)


# ─────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────
st.title("🎬 MovieIQ — Predictive Analytics on Film Success")
active_name = "the default bundled dataset" if using_default else f"**{uploaded_file.name}**"
st.caption(
    f"A movie is labeled **successful** when its revenue exceeds its budget. "
    f"Currently analyzing {active_name}. Explore what separates hits from misses, then predict your own."
)

if len(df) == 0:
    st.warning("No movies match the current filters. Loosen the genre or vote-average filter.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Movies shown", f"{len(df):,}")
col2.metric("Success rate", f"{df['success'].mean():.1%}")
col3.metric("Avg. budget", f"${df['budget'].mean()/1e6:,.1f}M")
col4.metric("Avg. revenue", f"${df['revenue'].mean()/1e6:,.1f}M")

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────
# EDA
# ─────────────────────────────────────────────────────────────────────────
st.header("📊 Exploratory Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Budget vs Revenue", "Genre Trends", "Feature Distributions", "Correlation Heatmap"]
)

with tab1:
    fig = px.scatter(
        df, x="budget", y="revenue",
        color=df["success"].map({1: "Successful", 0: "Not Successful"}),
        color_discrete_map={"Successful": PALETTE["success"], "Not Successful": PALETTE["fail"]},
        hover_data=["title", "popularity", "vote_average"],
        labels={"budget": "Budget ($)", "revenue": "Revenue ($)", "color": "Outcome"},
        title="Budget vs. Revenue",
    )

    # Manual linear trendline via numpy (no statsmodels dependency — avoids the
    # plotly trendline="ols" import crash seen on some local Anaconda setups)
    if len(df) >= 2:
        slope, intercept = np.polyfit(df["budget"], df["revenue"], 1)
        x_line = np.array([df["budget"].min(), df["budget"].max()])
        y_line = slope * x_line + intercept
        fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines",
                                  line=dict(color="black", width=2), name="Trend (linear fit)"))

    max_val = max(df["budget"].max(), df["revenue"].max())
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val], mode="lines",
        line=dict(dash="dash", color="gray"), name="Break-even",
    ))
    st.plotly_chart(fig, use_container_width=True)

    corr = df["budget"].corr(df["revenue"])
    st.info(
        f"💡 **Insight:** budget↔revenue correlation is **{corr:.3f}** for the currently "
        f"filtered movies. Bigger budgets shift the odds toward more revenue, but the "
        f"scatter of both colors at every budget level shows budget alone doesn't decide "
        f"the outcome."
    )

with tab2:
    genre_exploded = df.explode("genre_list").rename(columns={"genre_list": "genre"})
    genre_freq = genre_exploded["genre"].value_counts().reset_index()
    genre_freq.columns = ["genre", "count"]
    genre_success = (
        genre_exploded.groupby("genre")["success"]
        .agg(success_rate="mean", n_movies="count")
        .reset_index()
        .query("n_movies >= 5")
        .sort_values("success_rate", ascending=False)
    )

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.bar(
            genre_freq.head(12), x="count", y="genre", orientation="h",
            title="Most Common Genres", color_discrete_sequence=["#3498db"],
        )
        fig1.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.bar(
            genre_success, x="success_rate", y="genre", orientation="h",
            title="Success Rate by Genre (min. 5 movies)", color_discrete_sequence=["#2ecc71"],
        )
        fig2.update_xaxes(tickformat=".0%")
        fig2.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig2, use_container_width=True)

    if len(genre_success) > 0:
        spread = genre_success["success_rate"].max() - genre_success["success_rate"].min()
        top_genre = genre_success.iloc[0]["genre"]
        st.info(
            f"💡 **Insight:** success rates across genres in the current filter span only "
            f"**{spread:.1%}** from top to bottom (highest: {top_genre}). Genre alone rarely "
            f"separates hits from misses — it's a weak signal compared to budget or popularity."
        )


with tab3:
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Popularity", "Runtime", "Vote Average"))
    for i, feature in enumerate(["popularity", "runtime", "vote_average"], start=1):
        for outcome, name, color in [(1, "Successful", PALETTE["success"]), (0, "Not Successful", PALETTE["fail"])]:
            fig.add_trace(
                go.Box(y=df.loc[df["success"] == outcome, feature], name=name, marker_color=color,
                       showlegend=(i == 1)),
                row=1, col=i,
            )
    fig.update_layout(height=450, title_text="Feature Distributions by Success Outcome")
    st.plotly_chart(fig, use_container_width=True)

    gaps = {}
    for feature in ["popularity", "runtime", "vote_average"]:
        means = df.groupby("success")[feature].mean()
        if 1 in means.index and 0 in means.index:
            gaps[feature] = means[1] - means[0]
    if gaps:
        strongest = max(gaps, key=lambda k: abs(gaps[k]))
        st.info(
            f"💡 **Insight:** under the current filters, **{strongest}** shows the widest "
            f"gap between successful and unsuccessful movies (Δ = {gaps[strongest]:+.2f}). "
            f"That's the feature most worth checking with a formal statistical test below."
        )


with tab4:
    num_cols = ["budget", "revenue", "popularity", "runtime", "vote_average", "success", "n_genres"]
    corr_matrix = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
                linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap — Numeric Features")
    st.pyplot(fig)
    st.info(
        "💡 **Insight:** `budget`–`revenue` is the one strongly correlated pair here "
        "(expected, since success is derived from both). `revenue` is deliberately excluded "
        "from the model features — using it would be leakage, since it was used to build the "
        "`success` label itself. The remaining numeric features are only weakly correlated "
        "with each other, so feature-importance scores below aren't being artificially split."
    )

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────
# Statistical tests
# ─────────────────────────────────────────────────────────────────────────
st.header("🧪 Statistical Tests")

c1, c2 = st.columns(2)

with c1:
    st.subheader("T-Test: vote_average")
    group_success = df.loc[df["success"] == 1, "vote_average"]
    group_fail = df.loc[df["success"] == 0, "vote_average"]
    if len(group_success) > 1 and len(group_fail) > 1:
        t_stat, p_value = stats.ttest_ind(group_success, group_fail, equal_var=False)
        st.write(f"**H0:** mean vote_average is equal across success groups")
        st.write(f"Successful mean: `{group_success.mean():.3f}`  |  Unsuccessful mean: `{group_fail.mean():.3f}`")
        st.write(f"t-statistic: `{t_stat:.3f}`  |  p-value: `{p_value:.4f}`")
        verdict = "significant difference ✅" if p_value < 0.05 else "no significant difference"
        st.info(f"At α=0.05: **{verdict}**")
    else:
        st.write("Not enough data in one of the groups under current filters.")

with c2:
    st.subheader("Chi-Square: primary_genre")
    contingency = pd.crosstab(df["primary_genre"], df["success"])
    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
        chi2, p_value_chi, dof, expected = stats.chi2_contingency(contingency)
        st.write(f"**H0:** genre and success are independent")
        st.write(f"Chi-square: `{chi2:.3f}`  |  dof: `{dof}`  |  p-value: `{p_value_chi:.4f}`")
        verdict = "genre IS associated with success ✅" if p_value_chi < 0.05 else "no significant association"
        st.info(f"At α=0.05: **{verdict}**")
    else:
        st.write("Not enough genre variety under current filters to run this test.")

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────
# Model performance (trained once on the full dataset)
# ─────────────────────────────────────────────────────────────────────────
st.header("🌲 Random Forest Model")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
m2.metric("Precision", f"{metrics['precision']:.3f}")
m3.metric("Recall", f"{metrics['recall']:.3f}")
m4.metric("F1-score", f"{metrics['f1']:.3f}")
m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

c1, c2 = st.columns(2)
with c1:
    cm = metrics["confusion_matrix"]
    labels = ["Not Successful", "Successful"]
    fig = px.imshow(
        cm, text_auto=True, x=labels, y=labels, color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion Matrix",
    )
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.bar(
        importances.head(12).sort_values(), orientation="h",
        title="Top 12 Feature Importances", labels={"value": "Importance", "index": "Feature"},
    )
    st.plotly_chart(fig, use_container_width=True)

roc_auc_val = metrics["roc_auc"]
if roc_auc_val >= 0.75:
    read = "The model shows strong, reliable separation between successes and failures."
elif roc_auc_val >= 0.60:
    read = "The model shows modest but real separation — useful as one signal among several, not a standalone verdict."
else:
    read = (
        "ROC-AUC this close to 0.50 means the model is barely better than a coin flip. "
        "The headline accuracy number looks fine mainly because the classes are imbalanced "
        "(most movies in this dataset are labeled successful) — don't let that mask the weak "
        "real signal. Genre, popularity, runtime, and vote_average alone don't capture what "
        "actually drives box-office outcomes (marketing spend, cast/franchise pull, release "
        "timing)."
    )
st.info(f"💡 **Insight:** ROC-AUC = **{roc_auc_val:.3f}**. {read}")

st.caption(
    "Model trained once on the full (unfiltered) dataset with an 80/20 stratified "
    "split; sidebar filters affect the charts and stats above but not this model."
)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────
st.header("🔮 Predict a Movie's Success")

with st.form("prediction_form"):
    p1, p2, p3 = st.columns(3)
    budget_in = p1.number_input("Budget ($)", min_value=1000, value=50_000_000, step=1_000_000)
    popularity_in = p2.number_input("Popularity", min_value=0.0, value=50.0, step=1.0)
    runtime_in = p3.number_input("Runtime (minutes)", min_value=1, value=110, step=1)

    p4, p5 = st.columns(2)
    vote_avg_in = p4.slider("Expected vote average", 0.0, 10.0, 6.5, 0.1)
    genres_in = p5.multiselect("Genre(s)", options=all_genres, default=all_genres[:1])

    submitted = st.form_submit_button("Predict")

if submitted:
    n_genres_in = max(len(genres_in), 1)
    row = pd.DataFrame([{
        "budget": budget_in, "popularity": popularity_in, "runtime": runtime_in,
        "vote_average": vote_avg_in, "n_genres": n_genres_in,
    }])
    genre_row = pd.DataFrame(0, index=row.index, columns=[c for c in feature_columns if c.startswith("genre_")])
    for g in genres_in:
        col = f"genre_{g}"
        if col in genre_row.columns:
            genre_row[col] = 1
    full_row = pd.concat([row, genre_row], axis=1)[feature_columns]

    pred = model.predict(full_row)[0]
    proba = model.predict_proba(full_row)[0, 1]

    if pred == 1:
        st.success(f"✅ Predicted: **Successful** — probability {proba:.1%}")
    else:
        st.error(f"❌ Predicted: **Not Successful** — probability of success {proba:.1%}")

    st.caption(
        f"Reality check: this model's ROC-AUC on held-out data is {metrics['roc_auc']:.3f} "
        "— treat this prediction as a rough directional signal, not a verdict."
    )

st.markdown("---")
st.caption("MovieIQ · Built with Streamlit, scikit-learn & Plotly · Data: movies.csv")