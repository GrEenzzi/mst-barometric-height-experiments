#!/usr/bin/env python3
"""Evaluate the frozen and execution-amended convergence comparisons."""

import pandas as pd
import numpy as np

from gum_common import HERE


def comparison(raw: pd.DataFrame, lower: int, upper: int, label: str) -> pd.DataFrame:
    wide = raw.pivot(index=["window_id","fold_index","horizon_s","source"], columns="mc_samples", values=["u_in_m","q025_m","q975_m"])
    rows=[]
    for index,row in wide.iterrows():
        ulo,uhi=row[("u_in_m",lower)],row[("u_in_m",upper)]
        rel=abs(uhi-ulo)/max(abs(uhi),1e-12)
        qlo=abs(row[("q025_m",upper)]-row[("q025_m",lower)])
        qhi=abs(row[("q975_m",upper)]-row[("q975_m",lower)])
        rows.append(dict(zip(["window_id","fold_index","horizon_s","source"],index)) | {
            "comparison":label,"u_rel_change":rel,"q025_abs_change_m":qlo,"q975_abs_change_m":qhi,
            "u_pass_2pct":rel<=.02,"q025_pass_0p5mm":qlo<=.0005,"q975_pass_0p5mm":qhi<=.0005,
        })
    return pd.DataFrame(rows)


def main() -> int:
    original = pd.read_csv(HERE / "mc_convergence_raw.csv")
    frozen = comparison(original, 5000, 10000, "original_5k_to_10k")
    pieces = [frozen]
    extended_path = HERE / "mc_convergence_extended_raw.csv"
    if extended_path.exists():
        extended = pd.read_csv(extended_path)
        pieces.append(comparison(extended, 5000, 10000, "corrected_5k_to_10k"))
        pieces.append(comparison(extended, 20000, 50000, "extended_20k_to_50k"))
    out = pd.concat(pieces, ignore_index=True)
    out.to_csv(HERE / "mc_convergence.csv", index=False)
    rates = out.groupby("comparison")[["u_pass_2pct","q025_pass_0p5mm","q975_pass_0p5mm"]].mean()
    print(rates.to_string())
    return 0


if __name__=="__main__": raise SystemExit(main())
