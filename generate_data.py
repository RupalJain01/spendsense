import random
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)

# category -> (example descriptions, typical amount range in INR)
CATEGORIES = {
    "Food":          (["Swiggy order", "Zomato order", "Dominos Pizza", "Campus canteen", "Chai Sutta Bar"], (80, 500)),
    "Transport":     (["Uber ride", "Ola ride", "Metro recharge", "Petrol pump", "Rapido bike"], (30, 400)),
    "Shopping":      (["Amazon order", "Flipkart order", "Myntra order", "Decathlon store"], (300, 2500)),
    "Entertainment": (["Netflix subscription", "Spotify premium", "BookMyShow tickets", "Steam game"], (100, 800)),
    "Education":     (["Udemy course", "Coursera subscription", "Stationery shop", "Book purchase"], (100, 1500)),
    "Bills":         (["Jio recharge", "Airtel recharge", "Hostel mess fee", "Electricity bill"], (200, 1500)),
}

# how often each category appears (Food is most frequent)
WEIGHTS = {"Food": 40, "Transport": 25, "Shopping": 10,
           "Entertainment": 8, "Education": 7, "Bills": 10}

rows = []
start = datetime(2025, 1, 1)

for day in range(180):                       # 6 months of data
    date = start + timedelta(days=day)
    for _ in range(random.randint(1, 4)):    # 1-4 transactions a day
        cat = random.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
        descriptions, (low, high) = CATEGORIES[cat]
        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "description": random.choice(descriptions),
            "amount": round(random.uniform(low, high), 2),
            "category": cat,
            "is_anomaly": 0,
        })

df = pd.DataFrame(rows)

# plant 15 anomalies: normal descriptions but unusually large amounts
anomaly_idx = random.sample(range(len(df)), 15)
for i in anomaly_idx:
    df.loc[i, "amount"] = round(df.loc[i, "amount"] * random.uniform(5, 10), 2)
    df.loc[i, "is_anomaly"] = 1

df.to_csv("transactions.csv", index=False)
print(df.head(10))
print("\nTotal rows:", len(df))
print("\nSpend per category:\n", df.groupby("category")["amount"].sum())