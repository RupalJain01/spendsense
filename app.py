import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SpendSense", page_icon="🕵️", layout="wide")

st.title("🕵️ SpendSense")
st.caption("Intelligent Expense Detective: see where your money goes and what looks unusual.")

# ---------- Load data ----------
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload transactions CSV", type="csv")
df = pd.read_csv(uploaded if uploaded else "transactions.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

# ---------- Sidebar filters ----------
cats = st.sidebar.multiselect("Categories", sorted(df["category"].unique()),
                              default=sorted(df["category"].unique()))
df = df[df["category"].isin(cats)]

# ---------- Placeholder anomaly check (z-score per category) ----------
# We'll replace this with Isolation Forest later.
stats = df.groupby("category")["amount"].agg(["mean", "std"])
df = df.join(stats, on="category")
df["z_score"] = (df["amount"] - df["mean"]) / df["std"]
df["flagged"] = df["z_score"] > 3

# ---------- Metric cards ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total spent", f"₹{df['amount'].sum():,.0f}")
c2.metric("Transactions", f"{len(df):,}")
c3.metric("Avg per transaction", f"₹{df['amount'].mean():,.0f}")
c4.metric("Flagged unusual", int(df["flagged"].sum()))

st.divider()

# ---------- Charts ----------
left, right = st.columns(2)

with left:
    st.subheader("Where your money goes")
    by_cat = df.groupby("category", as_index=False)["amount"].sum()
    st.plotly_chart(px.pie(by_cat, names="category", values="amount", hole=0.45),
                    use_container_width=True)

with right:
    st.subheader("Monthly trend")
    by_month = df.groupby("month", as_index=False)["amount"].sum()
    st.plotly_chart(px.bar(by_month, x="month", y="amount"),
                    use_container_width=True)

# ---------- Anomalies ----------
st.subheader("🚨 Unusual transactions")
flagged = df[df["flagged"]].sort_values("z_score", ascending=False)

if flagged.empty:
    st.success("Nothing unusual found.")
else:
    for _, r in flagged.head(5).iterrows():
        times = r["amount"] / r["mean"]
        st.warning(f"**{r['date'].date()}**: ₹{r['amount']:,.0f} on "
                   f"{r['description']} ({r['category']}), "
                   f"{times:.1f}x your average for this category.")

# ---------- Raw data ----------
with st.expander("View all transactions"):
    st.dataframe(df[["date", "description", "amount", "category", "flagged"]],
                 use_container_width=True)