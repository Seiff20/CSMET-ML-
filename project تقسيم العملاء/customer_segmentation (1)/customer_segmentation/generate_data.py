"""Generate a synthetic dataset with the same columns as the Kaggle
'Mall Customers' dataset. If you have the real file, put it in
data/Mall_Customers.csv and skip this script."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# (income mean, income std, spending mean, spending std, count)
groups = [
    (26, 7, 20, 8, 40),    # low income, low spending
    (26, 7, 78, 9, 35),    # low income, high spending
    (55, 8, 50, 8, 45),    # medium income, medium spending
    (87, 9, 20, 8, 35),    # high income, low spending
    (87, 9, 80, 8, 45),    # high income, high spending
]

rows = []
for inc_m, inc_s, sp_m, sp_s, n in groups:
    income = rng.normal(inc_m, inc_s, n).clip(15, 137)
    spend = rng.normal(sp_m, sp_s, n).clip(1, 99)
    age = rng.integers(18, 66, n)
    gender = rng.choice(["Male", "Female"], n)
    rows.append(pd.DataFrame({"Gender": gender, "Age": age,
                              "Annual Income (k$)": income.round().astype(int),
                              "Spending Score (1-100)": spend.round().astype(int)}))

df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "CustomerID", range(1, len(df) + 1))
df.to_csv("data/Mall_Customers.csv", index=False)
print(f"Saved {len(df)} customers to data/Mall_Customers.csv")
