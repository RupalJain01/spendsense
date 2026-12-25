import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

st.set_page_config(page_title="SpendSense", page_icon="🕵️", layout="wide")
st.title("🕵️ SpendSense")
st.caption("Intelligent Expense Detective: see where your money goes and what looks unusual.")


# ---------- Cached helpers ----------
@st.cache_resource
def load_model():
    return joblib.load("categorizer.joblib")


@st.cache_data
def isolation_scores(features: pd.DataFrame):
    """Fit Isolation Forest once. Higher score = more unusual."""
    iso = IsolationForest(n_estimators=200, random_state=42)
    iso.fit(features)
    return -iso.score_samples(features)


model = load_model()

# ---------- Load data ----------
st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload transactions CSV", type="csv")
df = pd.read_csv(uploaded if uploaded else "transactions.csv")

missing = [c for c in ["date", "description", "amount"] if c not in df.columns]
if missing:
    st.error(f"Your CSV is missing these columns: {missing}")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df["description"] = df["description"].astype(str)

# ---------- Auto-categorize ----------
if "category" not in df.columns:
    df["category"] = model.predict(df["description"])
    st.sidebar.success("✅ No category column found, so the model predicted categories.")
elif st.sidebar.checkbox("Re-predict categories with the model"):
    df["category"] = model.predict(df["description"])

# ---------- Features for anomaly detection (computed on ALL data) ----------
stats = df.groupby("category")["amount"].agg(["mean", "std"])
df = df.join(stats, on="category")
df["z_score"] = ((df["amount"] - df["mean"]) / df["std"]).fillna(0)
df["ratio"] = df["amount"] / df["mean"]
df["iso_score"] = isolation_scores(df[["amount", "z_score", "ratio"]])

# ---------- Sidebar controls ----------
st.sidebar.header("🎛️ Filters")

min_d, max_d = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d),
                                   min_value=min_d, max_value=max_d)
if len(date_range) == 2:
    start, end = date_range
else:
    start = end = date_range[0]

all_cats = sorted(df["category"].unique())
cats = st.sidebar.multiselect("Categories", all_cats, default=all_cats)

lo, hi = float(df["amount"].min()), float(df["amount"].max())
amt_range = st.sidebar.slider("Amount range (₹)", lo, hi, (lo, hi))

search = st.sidebar.text_input("🔍 Search description", placeholder="e.g. Swiggy")

st.sidebar.header("🚨 Anomaly detection")
method = st.sidebar.radio("Method", ["Isolation Forest", "Z-score"],
                          help="Isolation Forest looks at amount, z-score and ratio together.")

if method == "Z-score":
    threshold = st.sidebar.slider("Sensitivity (z-score threshold)", 1.5, 5.0, 2.5, 0.1,
                                  help="Lower = flags more transactions.")
    df["flagged"] = df["z_score"] > threshold
    df["rank_score"] = df["z_score"]
else:
    pct = st.sidebar.slider("Share of transactions to flag (%)", 0.5, 10.0, 3.3, 0.1,
                            help="Higher = flags more transactions.")
    cutoff = np.percentile(df["iso_score"], 100 - pct)
    df["flagged"] = df["iso_score"] >= cutoff
    df["rank_score"] = df["iso_score"]

# ---------- Apply filters ----------
mask = (
    (df["date"].dt.date >= start) & (df["date"].dt.date <= end)
    & df["category"].isin(cats)
    & df["amount"].between(*amt_range)
)
if search:
    mask &= df["description"].str.contains(search, case=False, na=False)
view = df[mask].copy()

if view.empty:
    st.warning("No transactions match these filters. Try widening them.")
    st.stop()

view["month"] = view["date"].dt.to_period("M").astype(str)

# ---------- Metric cards ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total spent", f"₹{view['amount'].sum():,.0f}")
c2.metric("Transactions", f"{len(view):,}")
c3.metric("Avg per transaction", f"₹{view['amount'].mean():,.0f}")
c4.metric("Flagged unusual", int(view["flagged"].sum()))

# ---------- Tabs ----------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Overview", "📈 Trends", "🚨 Anomalies", "🗂️ Data", "🤖 Categorizer"])

# ----- Overview -----
with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Where your money goes")
        kind = st.radio("Chart type", ["Donut", "Pie", "Bar"], horizontal=True)
        by_cat = view.groupby("category", as_index=False)["amount"].sum()
        if kind == "Donut":
            fig = px.pie(by_cat, names="category", values="amount", hole=0.45)
        elif kind == "Pie":
            fig = px.pie(by_cat, names="category", values="amount")
        else:
            fig = px.bar(by_cat.sort_values("amount"), x="amount", y="category",
                         orientation="h")
        st.plotly_chart(fig)
    with right:
        st.subheader("Top places you spend")
        top_n = st.slider("How many to show", 3, 15, 8)
        top = (view.groupby("description")["amount"].sum()
               .sort_values(ascending=False).head(top_n).reset_index())
        st.plotly_chart(px.bar(top.sort_values("amount"), x="amount", y="description",
                               orientation="h"))

# ----- Trends -----
with tab2:
    st.subheader("Monthly spending")
    by_month = view.groupby("month", as_index=False)["amount"].sum()
    st.plotly_chart(px.bar(by_month, x="month", y="amount", text_auto=".0f"))

    st.subheader("Daily spending")
    smooth = st.checkbox("Show 7-day moving average", value=True)
    daily = view.groupby("date")["amount"].sum().reset_index()
    if smooth:
        daily["amount"] = daily["amount"].rolling(7, min_periods=1).mean()
    st.plotly_chart(px.line(daily, x="date", y="amount"))

    st.subheader("Which weekday do you spend most?")
    view["weekday"] = view["date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wk = view.groupby("weekday")["amount"].sum().reindex(order).reset_index()
    st.plotly_chart(px.bar(wk, x="weekday", y="amount"))

# ----- Anomalies -----
with tab3:
    st.subheader(f"Method in use: {method}")

    # Live accuracy against the planted anomalies (only if the CSV has is_anomaly)
    if "is_anomaly" in df.columns:
        truth = df["is_anomaly"].astype(int)
        pred = df["flagged"].astype(int)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Caught", f"{int(((pred == 1) & (truth == 1)).sum())} / {int(truth.sum())}")
        m2.metric("Precision", f"{precision_score(truth, pred, zero_division=0):.2f}")
        m3.metric("Recall", f"{recall_score(truth, pred, zero_division=0):.2f}")
        m4.metric("F1", f"{f1_score(truth, pred, zero_division=0):.2f}")
        st.caption("Measured against the 15 planted anomalies in the synthetic data, "
                   "on all transactions (not affected by the filters).")
    else:
        st.info("No `is_anomaly` column in this CSV, so accuracy can't be measured.")

    st.subheader("Every transaction, flagged ones in red")
    st.plotly_chart(px.scatter(
        view, x="date", y="amount", color="flagged",
        color_discrete_map={True: "red", False: "lightgray"},
        hover_data=["description", "category"]))

    flagged = view[view["flagged"]].sort_values("rank_score", ascending=False)
    st.subheader(f"{len(flagged)} unusual transactions")
    if flagged.empty:
        st.success("Nothing unusual with the current settings.")
    else:
        for _, r in flagged.head(10).iterrows():
            with st.expander(f"{r['date'].date()}  |  ₹{r['amount']:,.0f}  |  {r['description']}"):
                st.write(f"Category: **{r['category']}**")
                st.write(f"This is **{r['ratio']:.1f}x** your average for {r['category']} "
                         f"(₹{r['mean']:,.0f}).")
                st.write(f"Z-score: **{r['z_score']:.2f}**  |  "
                         f"Isolation score: **{r['iso_score']:.3f}** (higher = more unusual)")

# ----- Data -----
with tab4:
    st.subheader("Filtered transactions")
    show_cols = ["date", "description", "amount", "category", "flagged"]
    st.dataframe(view[show_cols].sort_values("date", ascending=False))
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download filtered data (CSV)",
                       view[show_cols].to_csv(index=False), "filtered.csv", "text/csv")
    d2.download_button("⬇️ Download flagged only (CSV)",
                       view[view["flagged"]][show_cols].to_csv(index=False),
                       "flagged.csv", "text/csv")

# ----- Categorizer -----
with tab5:
    st.subheader("Try the categorizer")
    text = st.text_input("Type a transaction description",
                         placeholder="e.g. Swiggy dinner, Uber to college, Netflix")
    if text.strip():
        probs = model.predict_proba([text])[0]
        best = probs.argmax()
        label = f"Predicted category: **{model.classes_[best]}** ({probs[best] * 100:.0f}% confidence)"
        if probs[best] < 0.35:
            st.warning(label + " ⚠️ Low confidence: the model may not know these words.")
        else:
            st.success(label)
        prob_df = pd.DataFrame({"category": model.classes_, "probability": probs})
        st.plotly_chart(px.bar(prob_df.sort_values("probability"),
                               x="probability", y="category", orientation="h"))
    else:
        st.info("Type a description above to see the model's prediction.")

    st.divider()
    st.subheader("How good is the model?")
    st.write("Trained with **TF-IDF + Logistic Regression** on 80% of the data and "
             "tested on the other 20%. Test accuracy was **100%**, but the data is "
             "synthetic with a small vocabulary, so real-world accuracy would be lower.")
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="Confusion matrix on the test set")