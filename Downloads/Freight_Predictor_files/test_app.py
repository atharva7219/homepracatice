from APP import app, bundle

page = app.test_client().post("/", data={"distance": "5000", "cargo": "75000", "bunker": "600"})
result = float(page.get_data(as_text=True).split("Result: ")[1].split()[0])

assert 8 < result < 18, f"Prediction {result} is not sensible"
assert bundle["mae"] < 4, f"Model error {bundle['mae']} is too high"
print(f"Tests passed: prediction {result}, MAE {bundle['mae']}")
