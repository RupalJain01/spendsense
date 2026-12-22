import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the data
df = pd.read_csv("transactions.csv")
df["date"] = pd.to_datetime(df["date"])

# 2. First look
print("FIRST 5 ROWS");           print(df.head())
print("\nSHAPE (rows, columns)"); print(df.shape)
print("\nCOLUMN INFO");           df.info()
print("\nAMOUNT STATISTICS");     print(df["amount"].describe())

# 3. Group and count (same idea as SQL GROUP BY)
print("\nTRANSACTIONS PER CATEGORY")
print(df["category"].value_counts())
print("\nTOTAL SPEND PER CATEGORY")
print(df.groupby("category")["amount"].sum().sort_values(ascending=False))
print("\nAVERAGE AMOUNT PER CATEGORY")
print(df.groupby("category")["amount"].mean().round(2))

# 4. Filter rows (same idea as SQL WHERE)
print("\nTRANSACTIONS ABOVE 3000")
print(df[df["amount"] > 3000])
print("\nPLANTED ANOMALIES (ground truth)")
print(df[df["is_anomaly"] == 1][["date", "description", "amount", "category"]])

# 5. Three charts
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

df.groupby("category")["amount"].sum().sort_values().plot(
    kind="barh", ax=axes[0], color="steelblue")
axes[0].set_title("Total spend per category")

axes[1].hist(df["amount"], bins=40, color="orange", edgecolor="black")
axes[1].set_title("Distribution of amounts")

df.groupby("date")["amount"].sum().plot(ax=axes[2], color="green")
axes[2].set_title("Daily spend over time")

plt.tight_layout()
plt.savefig("exploration.png", dpi=150)
plt.show()