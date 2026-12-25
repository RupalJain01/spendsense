import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# 1. Load data and build features
df = pd.read_csv("transactions.csv")
stats = df.groupby("category")["amount"].agg(["mean", "std"])
df = df.join(stats, on="category")
df["z_score"] = (df["amount"] - df["mean"]) / df["std"]   # how far above category average
df["ratio"] = df["amount"] / df["mean"]                   # how many times the average

truth = df["is_anomaly"]   # the 15 planted anomalies = correct answers


def report(name, flagged):
    p = precision_score(truth, flagged)
    r = recall_score(truth, flagged)
    f = f1_score(truth, flagged)
    caught = int(((flagged == 1) & (truth == 1)).sum())
    print(f"{name:<42} flagged={int(flagged.sum()):>3}  caught={caught:>2}/15  "
          f"precision={p:.2f}  recall={r:.2f}  f1={f:.2f}")


# 2. Method A: z-score per category at different thresholds
print("METHOD A: Z-SCORE")
for t in [2.0, 2.5, 3.0, 3.5]:
    report(f"z-score > {t}", (df["z_score"] > t).astype(int))

# 3. Method B: Isolation Forest
print("\nMETHOD B: ISOLATION FOREST")

# B1: amount only (ignores category)
iso1 = IsolationForest(n_estimators=200, contamination=0.033, random_state=42)
df["if_amount"] = (iso1.fit_predict(df[["amount"]]) == -1).astype(int)
report("Isolation Forest (amount only)", df["if_amount"])

# B2: amount + category-aware features
features = ["amount", "z_score", "ratio"]
iso2 = IsolationForest(n_estimators=200, contamination=0.033, random_state=42)
df["if_full"] = (iso2.fit_predict(df[features]) == -1).astype(int)
report("Isolation Forest (amount+z-score+ratio)", df["if_full"])

# 4. Which planted anomalies did the best method miss?
missed = df[(df["is_anomaly"] == 1) & (df["if_full"] == 0)]
print("\nPLANTED ANOMALIES MISSED BY ISOLATION FOREST (amount+z-score+ratio)")
print(missed[["date", "description", "amount", "category", "z_score", "ratio"]]
      .round(2).to_string(index=False))