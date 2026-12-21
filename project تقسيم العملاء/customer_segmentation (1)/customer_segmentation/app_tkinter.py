"""Desktop UI (pure Python / Tkinter) for the Customer Segmentation model.
Run:  python train_model.py   (once)   then   python app_tkinter.py
"""
import json
import tkinter as tk
from tkinter import ttk, messagebox

import joblib

bundle = joblib.load("model/kmeans.joblib")
model, scaler = bundle["model"], bundle["scaler"]
with open("model/meta.json", encoding="utf-8") as f:
    meta = json.load(f)


def predict_segment(income, spending):
    """Return (cluster_id, info_dict) for a new customer."""
    cid = int(model.predict(scaler.transform([[income, spending]]))[0])
    return cid, meta["clusters"][str(cid)]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Customer Segmentation - K-Means")
        self.geometry("760x640")

        tk.Label(self, text="Customer Segmentation using K-Means",
                 font=("Arial", 18, "bold"), fg="#4f46e5").pack(pady=10)

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=10, pady=5)

        # ---- Tab 1: prediction ----
        t1 = ttk.Frame(tabs, padding=20)
        tabs.add(t1, text="Predict Segment")
        ttk.Label(t1, text="Annual Income (k$):").grid(row=0, column=0, sticky="w", pady=8)
        self.income = ttk.Entry(t1, width=20); self.income.grid(row=0, column=1, padx=10)
        ttk.Label(t1, text="Spending Score (1-100):").grid(row=1, column=0, sticky="w", pady=8)
        self.spending = ttk.Entry(t1, width=20); self.spending.grid(row=1, column=1, padx=10)
        ttk.Button(t1, text="Find Segment", command=self.on_predict).grid(row=2, column=0, columnspan=2, pady=15)
        self.result_title = tk.Label(t1, text="", font=("Arial", 15, "bold"), fg="#4f46e5")
        self.result_title.grid(row=3, column=0, columnspan=2, pady=5)
        self.result_desc = tk.Label(t1, text="", wraplength=500, font=("Arial", 11))
        self.result_desc.grid(row=4, column=0, columnspan=2)

        stats = (f"Clusters (K): {meta['k']}    |    Silhouette Score: {meta['silhouette']}"
                 f"    |    Customers: {meta['n_customers']}")
        ttk.Label(t1, text=stats).grid(row=5, column=0, columnspan=2, pady=25)

        # ---- Tab 2: cluster chart ----
        self.img_clusters = tk.PhotoImage(file="static/clusters.png").subsample(2, 2)
        t2 = ttk.Frame(tabs); tabs.add(t2, text="Clusters Chart")
        ttk.Label(t2, image=self.img_clusters).pack(pady=10)

        # ---- Tab 3: elbow chart ----
        self.img_elbow = tk.PhotoImage(file="static/elbow.png").subsample(2, 2)
        t3 = ttk.Frame(tabs); tabs.add(t3, text="Choosing K")
        ttk.Label(t3, image=self.img_elbow).pack(pady=10)

        # ---- Tab 4: summary table ----
        t4 = ttk.Frame(tabs, padding=10); tabs.add(t4, text="Segments Summary")
        cols = ("id", "name", "income", "spending", "size")
        tree = ttk.Treeview(t4, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (60, 200, 130, 130, 80)):
            tree.heading(c, text=c.capitalize()); tree.column(c, width=w, anchor="center")
        for cid, c in meta["clusters"].items():
            tree.insert("", "end", values=(cid, c["name_en"], c["income"], c["spending"], c["size"]))
        tree.pack(fill="x")

    def on_predict(self):
        try:
            income, spending = float(self.income.get()), float(self.spending.get())
            if not (0 < income <= 500) or not (1 <= spending <= 100):
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid input",
                                 "Income must be between 1 and 500, and spending score between 1 and 100.")
            return
        cid, info = predict_segment(income, spending)
        self.result_title.config(text=f"{info['name_en']} (Cluster {cid})")
        self.result_desc.config(text=info["desc_en"])


if __name__ == "__main__":
    App().mainloop()
