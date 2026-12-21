"""Flask web UI for the Customer Segmentation model.
Run:  python app.py   then open http://127.0.0.1:5000"""
import json

import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

bundle = joblib.load("model/kmeans.joblib")
model, scaler = bundle["model"], bundle["scaler"]
with open("model/meta.json", encoding="utf-8") as f:
    meta = json.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, form = None, None, {"income": "", "spending": ""}
    if request.method == "POST":
        form = {"income": request.form.get("income", ""),
                "spending": request.form.get("spending", "")}
        try:
            income, spending = float(form["income"]), float(form["spending"])
            if not (0 < income <= 500) or not (1 <= spending <= 100):
                raise ValueError
            cid = int(model.predict(scaler.transform([[income, spending]]))[0])
            result = {"cluster": cid, **meta["clusters"][str(cid)]}
        except ValueError:
            error = "من فضلك أدخل دخلًا سنويًا بين 1 و 500 ونقاط إنفاق بين 1 و 100."
    return render_template("index.html", result=result, error=error, form=form, meta=meta)


if __name__ == "__main__":
    app.run(debug=True)
