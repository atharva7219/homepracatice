import sys
from pathlib import Path

import joblib
from flask import Flask, render_template_string, request

# Inside the EXE the model sits in the unpacked folder.
BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
bundle = joblib.load(BASE / "model.pkl")

app = Flask(__name__)

PAGE = """
<!doctype html>
<title>Freight Predictor</title>
<style>
  body { font-family: Arial; max-width: 360px; margin: 40px auto; }
  input, button { width: 100%; padding: 10px; margin: 6px 0; box-sizing: border-box; }
  button { background: green; color: white; border: 0; }
</style>
<h2>Freight Predictor</h2>
<p>Version {{ version }} · average error {{ mae }} USD/t</p>
<form method="post">
  <input name="distance" type="number" min="1000" max="12000" placeholder="Distance (nm), 1000-12000" required>
  <input name="cargo" type="number" min="30000" max="180000" placeholder="Cargo (tonnes), 30000-180000" required>
  <input name="bunker" type="number" min="400" max="800" placeholder="Bunker price (USD/t), 400-800" required>
  <button>Predict freight</button>
</form>
{% if result %}<h3>Result: {{ result }} USD/t</h3>{% endif %}
<p><small>Practice model trained on made-up data. Not for real fixtures.</small></p>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        row = [float(request.form[name]) for name in ("distance", "cargo", "bunker")]
        result = f"{bundle['model'].predict([row])[0]:.2f}"
    return render_template_string(PAGE, result=result, version=bundle["version"], mae=bundle["mae"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
