import pandas as pd

df = pd.read_csv("transactions.csv")
df[["date", "description", "amount"]].to_csv("no_category.csv", index=False)
print("Created no_category.csv with columns:", list(df[["date", "description", "amount"]].columns))