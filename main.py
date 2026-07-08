import pandas as pd
from pathlib import Path

base = Path("bod_rr_bli_outputs")

sens = pd.read_csv(base / "outputs/sensitivity/sensitivity_all_results.csv")

main = sens[sens["gamma_theta"] == 1.0].copy()
main = main.drop(columns=["gamma_theta"])

out_dir = base / "outputs/frontier_layers"
out_dir.mkdir(parents=True, exist_ok=True)

main.to_csv(out_dir / "frontier_layer_results_gamma1.csv", index=False, encoding="utf-8-sig")

print("Saved:", out_dir / "frontier_layer_results_gamma1.csv")