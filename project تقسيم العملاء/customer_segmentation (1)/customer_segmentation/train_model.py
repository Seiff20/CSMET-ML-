"""Train the K-Means customer segmentation model.

Usage:  python train_model.py [path_to_csv]
Steps: load data -> scale features -> choose K (elbow + silhouette)
       -> fit K-Means -> name clusters -> save model + charts.
"""
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/Mall_Customers.csv"
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
K = 5

df = pd.read_csv(CSV)
X = df[FEATURES].values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# ---- 1. Choose K: elbow (inertia) + silhouette ----
ks = list(range(2, 11))
inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xs, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(ks, inertias, "o-"); ax[0].set_title("Elbow Method")
ax[0].set_xlabel("K"); ax[0].set_ylabel("Inertia")
ax[1].plot(ks, sils, "o-", color="green"); ax[1].set_title("Silhouette Score")
ax[1].set_xlabel("K"); ax[1].set_ylabel("Score")
plt.tight_layout(); plt.savefig("static/elbow.png", dpi=110); plt.close()

# ---- 2. Final model ----
model = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
df["Cluster"] = model.labels_
final_sil = silhouette_score(Xs, model.labels_)

# ---- 3. Name each cluster from its centre (original units) ----
centers = scaler.inverse_transform(model.cluster_centers_)
inc_mid, sp_mid = np.median(X[:, 0]), np.median(X[:, 1])
names = {}
for i, (inc, sp) in enumerate(centers):
    hi_inc, hi_sp = inc > inc_mid * 1.2, sp > sp_mid * 1.2
    lo_inc, lo_sp = inc < inc_mid * 0.8, sp < sp_mid * 0.8
    if hi_inc and hi_sp:   n = ("عملاء مميزون (VIP)", "دخل مرتفع وإنفاق مرتفع - استهدفهم بعروض حصرية",
                                "VIP Customers", "High income, high spending - target with exclusive offers")
    elif hi_inc and lo_sp: n = ("أثرياء حذرون", "دخل مرتفع وإنفاق منخفض - فرصة لزيادة المبيعات بحملات مخصصة",
                                "Careful Wealthy", "High income, low spending - opportunity for targeted campaigns")
    elif lo_inc and hi_sp: n = ("منفقون متحمسون", "دخل منخفض وإنفاق مرتفع - يحبون العروض والخصومات",
                                "Enthusiastic Spenders", "Low income, high spending - love deals and discounts")
    elif lo_inc and lo_sp: n = ("عملاء اقتصاديون", "دخل منخفض وإنفاق منخفض - حساسون للسعر",
                                "Budget Customers", "Low income, low spending - price sensitive")
    else:                  n = ("عملاء عاديون", "دخل وإنفاق متوسطان - الشريحة الأكبر والأكثر استقرارًا",
                                "Average Customers", "Medium income and spending - the largest, most stable segment")
    names[str(i)] = {"name": n[0], "desc": n[1], "name_en": n[2], "desc_en": n[3],
                     "income": round(float(inc), 1), "spending": round(float(sp), 1),
                     "size": int((model.labels_ == i).sum())}

# ---- 4. Cluster scatter plot ----
colors = plt.cm.tab10(np.arange(K))
plt.figure(figsize=(7, 5))
for i in range(K):
    m = df["Cluster"] == i
    plt.scatter(df.loc[m, FEATURES[0]], df.loc[m, FEATURES[1]], s=35, color=colors[i],
                label=f"Cluster {i}")
plt.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=200, label="Centroids")
plt.xlabel(FEATURES[0]); plt.ylabel(FEATURES[1]); plt.title("Customer Segments (K-Means)")
plt.legend(); plt.tight_layout(); plt.savefig("static/clusters.png", dpi=110); plt.close()

# ---- 5. Save ----
joblib.dump({"model": model, "scaler": scaler}, "model/kmeans.joblib")
meta = {"k": K, "silhouette": round(float(final_sil), 3), "n_customers": int(len(df)),
        "inertia": round(float(model.inertia_), 2), "clusters": names,
        "silhouette_by_k": {str(k): round(float(s), 3) for k, s in zip(ks, sils)}}
with open("model/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(f"Trained K-Means with K={K} on {len(df)} customers")
print(f"Silhouette Score: {final_sil:.3f}")
for i, c in names.items():
    print(f"  Cluster {i}: {c['name']} (n={c['size']}, income={c['income']}, spending={c['spending']})")
