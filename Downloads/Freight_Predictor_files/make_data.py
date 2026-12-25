"""Creates practice data. These are made-up numbers, not market data."""
import csv
import random
import sys
from pathlib import Path

rows = int(sys.argv[1])
random.seed(42)
Path("data").mkdir(exist_ok=True)

with open("data/freight.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["distance_nm", "cargo_tonnes", "bunker_price", "freight_usd_per_tonne"])
    for _ in range(rows):
        distance = random.randint(1000, 12000)
        cargo = random.randint(30000, 180000)
        bunker = random.randint(400, 800)
        freight = 3 + distance * bunker / 300000 * (75000 / cargo) ** 0.5 + random.gauss(0, 0.8)
        writer.writerow([distance, cargo, bunker, round(freight, 2)])

print(f"Wrote {rows} rows to data/freight.csv")
