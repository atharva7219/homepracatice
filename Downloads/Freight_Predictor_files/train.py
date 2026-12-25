import json

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    params = yaml.safe_load(f)
with open("data/freight.csv.dvc") as f:
    data_id = yaml.safe_load(f)["outs"][0]["md5"]

data = pd.read_csv("data/freight.csv")
X = data[["distance_nm", "cargo_tonnes", "bunker_price"]].to_numpy()
y = data["freight_usd_per_tonne"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

if params["model"] == "linear":
    model = LinearRegression()
elif params["model"] == "forest":
    model = RandomForestRegressor(n_estimators=100, random_state=42)
else:
    raise SystemExit("model in params.yaml must be linear or forest")

model.fit(X_train, y_train)
mae = round(float(mean_absolute_error(y_test, model.predict(X_test))), 3)

joblib.dump({"model": model, "version": params["version"], "mae": mae}, "model.pkl", compress=3)
with open("metrics.json", "w") as f:
    json.dump({"mae": mae}, f)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("freight")
with mlflow.start_run(run_name=f"version-{params['version']}"):
    mlflow.log_params({**params, "rows": len(data), "data_id": data_id})
    mlflow.log_metric("mae", mae)
    mlflow.log_artifact("model.pkl")

print(f"Version {params['version']}: {params['model']} on {len(data)} rows, MAE {mae}")
