"""Symbolic model distilled from the train half of the agents.

The random-forest counterpart lives in ltc.symbolic.forest_split; the two read
the same split file but are fit independently, so either can be rerun on its own.

With several --file / --split pairs the train halves are pooled into one model (SR-Ą). Each row can be
tagged with its network size (``n_stations``) and offered load (``rho``) as extra inputs, and every file
can contribute the same number of rows so the large networks do not outweigh the small ones.
"""

import argparse
import pickle

from ltc.symbolic.sr import fit_sr
from ltc.symbolic.split import load_split, train_frame
from ltc.symbolic.util import SimplexCode
from ltc.sim.constants import Actions

import pandas as pd

KEYS = ["agent", "action", "weight"]
CATEGORICAL = ["channel", "action_tx", "action_cs"]
# Newest-step values that define each case; ltc.run picks the per-case model whose values match.
# After CS the channel reads 0 (free), 1 (one transmitter) or -1 (collision).
CASES = {"tx": {"action_tx": 1.0}, "cs_free": {"action_cs": 1.0, "channel": 0.0},
         "cs_one": {"action_cs": 1.0, "channel": 1.0}, "cs_collision": {"action_cs": 1.0, "channel": -1.0}}


def newest(df: pd.DataFrame, name: str) -> str:
    return max((c for c in df.columns if c.rsplit("_", 1)[0] == name), key=lambda c: int(c.rsplit("_", 1)[1]))


def pooled_frame(files: list[str], splits: list[str], rows_per_n: int = 0, seed: int = 0, keep_tx: bool = False,
                 rhos: list[float] | None = None, case: str | None = None) -> pd.DataFrame:
    """``keep_tx`` keeps every TX row and subsamples only the rest, weighting the sampled rows by their inverse
    sampling rate so the fit still targets the teacher's conditional probabilities. Weights sum to the row
    count within each file, so every file counts the same."""
    frames = []
    for i, (file, split) in enumerate(zip(files, splits)):
        df = train_frame(pd.read_csv(file), split)
        if case:
            df = df[(df[[newest(df, k) for k in CASES[case]]] == list(CASES[case].values())).all(axis=1)]
        n = sum(map(len, load_split(split)))
        if 0 < rows_per_n < len(df):
            if keep_tx:
                tx = df["action"] == Actions.TX.value
                rest = df[~tx].sample(max(rows_per_n - int(tx.sum()), 1), random_state=seed)
                df = pd.concat([df[tx].assign(weight=1.0), rest.assign(weight=(~tx).sum() / len(rest))]).sort_index()
                df["weight"] *= len(df) / df["weight"].sum()
            else:
                df = df.sample(rows_per_n, random_state=seed).sort_index()
        df.insert(df.columns.get_loc("agent"), "n_stations", float(n))
        if rhos is not None:
            df.insert(df.columns.get_loc("agent"), "rho", float(rhos[i]))
        if len(files) > 1:
            print(f"N={n}" + ("" if rhos is None else f", rho={rhos[i]}") + f": {len(df)} rows "
                  f"({int((df['action'] == Actions.TX.value).sum())} TX) from {file}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if "weight" in df:
        df["weight"] = df["weight"].fillna(1.0)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit a symbolic model on the train half of the agents, "
        "leaving the other half as a held-out evaluation set."
    )
    parser.add_argument("--file", type=str, nargs="+", required=True, help="Path to .csv file; several are pooled.")
    parser.add_argument(
        "--split",
        type=str,
        nargs="+",
        default=None,
        help="Split .json from ltc.symbolic.split, one per --file. Defaults to <prefix>.split.json",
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
    parser.add_argument("--rows_per_n", type=int, default=0, help="Train rows sampled per file (0 = all).")
    parser.add_argument("--keep_tx", action="store_true", default=False, help="Keep every TX row; subsample the rest with inverse-probability weights.")
    parser.add_argument("--rho", nargs="+", type=float, help="Offered load of each file, same order; tags rows with a rho column.")
    parser.add_argument("--extras", nargs="*", default=[], choices=["n_stations", "rho"], help="Tag columns given to the fit, in this order; ltc.run appends them to the observation.")
    parser.add_argument("--last_steps", type=int, default=0, help="Fit on the features of the newest K window steps (and the extras) only (0 = all).")
    parser.add_argument("--batch_size", type=int, default=0, help="PySR minibatch size (0 = full-data loss).")
    parser.add_argument("--case", choices=list(CASES), help="Fit only the rows of this case, without the categorical inputs.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.output is None and len(args.file) > 1:
        parser.error("--output is required with several --file.")
    out_prefix = args.output or args.file[0].removesuffix(".csv")
    splits = args.split or ([f"{out_prefix}.split.json"] if len(args.file) == 1 else [])
    if len(splits) != len(args.file) or (args.rho and len(args.rho) != len(args.file)):
        parser.error("--file, --split and --rho must pair up.")
    if "rho" in args.extras and not args.rho:
        parser.error("--extras rho needs --rho.")

    df = pooled_frame(args.file, splits, args.rows_per_n, args.seed, args.keep_tx, args.rho, args.case)
    tags = ["n_stations"] + (["rho"] if args.rho else [])
    keys = [k for k in KEYS if k in df]
    obs = [c for c in df.columns if c not in tags + keys]
    inputs = obs + args.extras
    if args.last_steps > 0:
        window = max(int(c.rsplit("_", 1)[1]) for c in obs) + 1
        used = [c for c in obs if int(c.rsplit("_", 1)[1]) >= window - args.last_steps] + args.extras
    else:
        used = inputs
    if args.case:
        used = [c for c in used if c.rsplit("_", 1)[0] not in CATEGORICAL]
    df_train = df[used + keys]

    print("Fitting symbolic regression on the train half...")
    sr_model = fit_sr(
        df_train,
        # Every label up to the largest seen; a case subset may lack some actions.
        label_codes=SimplexCode(T=max(2, int(df["action"].max()) + 1)),
        n_iterations=args.n_iterations,
        n_populations=args.n_populations,
        output_directory=args.pysr_output_dir,
        balanced=args.balanced,
        logit=args.logit,
        **({"batching": True, "batch_size": args.batch_size} if args.batch_size > 0 else {}),
    )
    # The agent hands the model the full observation row plus the extras; these are the columns the fit used.
    sr_model.ltc_columns = [inputs.index(c) for c in used]
    sr_model.ltc_n_inputs = len(inputs)
    sr_model.ltc_extras = args.extras
    if args.case:
        sr_model.ltc_case = {inputs.index(newest(df, k)): v for k, v in CASES[args.case].items()}

    sr_path = f"{out_prefix}.split_sr.pkl"
    with open(sr_path, "wb") as f:
        pickle.dump(sr_model, f)
    print(f"Saved: {sr_path}")
    print(sr_model)
