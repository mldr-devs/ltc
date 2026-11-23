"""Distill DCF stations into a symbolic policy over the raw TX/CS/IDLE actions.

Input is the ``ltc.symbolic.history2csv`` dataset of a run with ``--n_drl 0``, so
every row is a DCF decision. TX is rare (DCF transmits only when its hidden backoff
reaches zero), so CS/IDLE rows are subsampled per action and carry inverse-probability
weights; the weighted squared loss on simplex codes still has E[y|x] as its minimizer.
"""

import argparse
import pickle

import numpy as np
import pandas as pd

from ltc.sim.constants import Actions
from ltc.symbolic.split import train_frame
from ltc.symbolic.sr import fit_sr
from ltc.symbolic.util import SimplexCode


def importance_subsample(df: pd.DataFrame, max_rows: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Water-fill ``max_rows`` over the actions (rare ones kept whole); weight 1 / keep probability."""
    counts = df["action"].value_counts().sort_values()
    quota, left = {}, max_rows
    for i, (a, n) in enumerate(counts.items()):
        quota[a] = min(n, left // (len(counts) - i))
        left -= quota[a]
    keep_p = df["action"].map({a: quota[a] / counts[a] for a in counts.index}).to_numpy()
    keep = np.random.default_rng(seed).random(len(df)) < keep_p
    return df[keep], (1.0 / keep_p[keep]).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit a symbolic TX/CS/IDLE policy to DCF decisions.")
    parser.add_argument("--file", type=str, required=True, help="history2csv dataset of a DCF-only run")
    parser.add_argument("--split", type=str, default=None, help="Split .json (default <prefix>.split.json)")
    parser.add_argument("--output", type=str, default=None, help="Output prefix; writes <prefix>.dcf_sr.pkl")
    parser.add_argument("--max_rows", type=int, default=20000, help="Approximate rows passed to PySR")
    parser.add_argument("--n_iterations", type=int, default=100)
    parser.add_argument("--n_populations", type=int, default=10)
    parser.add_argument("--pysr_output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_prefix = args.output or args.file.removesuffix(".csv")
    df = train_frame(pd.read_csv(args.file), args.split or f"{out_prefix}.split.json")
    sub, weights = importance_subsample(df, args.max_rows, args.seed)
    print(f"Train rows {len(df)} -> {len(sub)}; actions {sub['action'].value_counts().to_dict()}")

    model = fit_sr(
        sub,
        label_codes=SimplexCode(T=len(Actions)),
        n_iterations=args.n_iterations,
        n_populations=args.n_populations,
        output_directory=args.pysr_output_dir,
        weights=weights,
    )
    path = f"{out_prefix}.dcf_sr.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved: {path}")
    print(model)
