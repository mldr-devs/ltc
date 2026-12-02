"""Symbolic model distilled from the train half of the agents.

The random-forest counterpart lives in ltc.symbolic.forest_split; the two read
the same split file but are fit independently, so either can be rerun on its own.
"""

import argparse
import pickle

from ltc.symbolic.sr import fit_sr
from ltc.symbolic.split import train_frame
from ltc.symbolic.util import SimplexCode
from ltc.sim.constants import MAX_MACRO_DURATION

import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit a symbolic model on the train half of the agents, "
        "leaving the other half as a held-out evaluation set."
    )
    parser.add_argument("--file", type=str, required=True, help="Path to .csv file")
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split .json from ltc.symbolic.split. Defaults to <prefix>.split.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path prefix; the model is saved as <prefix>.split_sr.pkl",
    )
    parser.add_argument("--n_iterations", type=int, default=100, help="PySR iterations")
    parser.add_argument(
        "--n_populations", type=int, default=10, help="PySR populations"
    )
    parser.add_argument(
        "--pysr_output_dir",
        type=str,
        default=None,
        help="Directory for PySR equation files (default: system temp)",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        default=False,
        help="Class-balance the sample weights. Off by default; see ltc.symbolic.sr.fit_sr "
        "for why the unweighted fit is what the simplex decoder needs.",
    )
    parser.add_argument(
        "--logit",
        action="store_true",
        default=False,
        help="Fit each simplex code coordinate, rescaled onto [0, 1], through a logit link with the logistic loss.",
    )
    parser.add_argument(
        "--max_tx_ratio",
        type=float,
        default=0.0,
        help="Drop train agents whose TX share exceeds this multiple of the median train "
        "agent's before fitting (0 = keep all). Every DDQN station has its own network and a "
        "few of them can learn a degenerate always-transmit policy: on low N=15 (V1->V2 "
        "branch) two of the seven train stations transmitted in 69-95%% of their decisions, "
        "the rest in about 0.1%%, and those two supplied 95%% of the TX labels. One shared "
        "formula fit to that pool hands the outliers' rate to every station. A TX is any "
        "action below MAX_MACRO_DURATION (txcs_duration_set).",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.file)
    out_prefix = args.output or args.file.removesuffix(".csv")
    df_train = train_frame(df, args.split or f"{out_prefix}.split.json")
    if args.max_tx_ratio > 0:
        tx_share = df_train.groupby("agent")["action"].apply(lambda a: (a < MAX_MACRO_DURATION).mean())
        limit = args.max_tx_ratio * tx_share.median()
        # A zero median (most stations never TX in the window, e.g. low load at N=35) makes
        # the limit 0 and would drop every station that transmits at all: skip the filter.
        outliers = tx_share[tx_share > limit] if limit > 0 else tx_share.iloc[:0]
        if len(outliers):
            print(f"Dropping {len(outliers)} train agent(s) with TX share above "
                  f"{limit:.4g} ({args.max_tx_ratio:g}x the median {tx_share.median():.4g}): "
                  + ", ".join(f"{a} ({v:.3g})" for a, v in outliers.items()))
            df_train = df_train[~df_train["agent"].isin(outliers.index)]

    print("Fitting symbolic regression on the train half...")
    sr_model = fit_sr(
        df_train,
        label_codes=SimplexCode(T=2 * MAX_MACRO_DURATION),
        n_iterations=args.n_iterations,
        n_populations=args.n_populations,
        output_directory=args.pysr_output_dir,
        balanced=args.balanced,
        logit=args.logit,
    )

    sr_path = f"{out_prefix}.split_sr.pkl"
    with open(sr_path, "wb") as f:
        pickle.dump(sr_model, f)
    print(f"Saved: {sr_path}")
    print(sr_model)
