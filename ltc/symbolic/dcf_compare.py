"""How close is a distilled symbolic policy to DCF?

In observation space DCF is three rules plus one hidden variable:

    R1  buffer empty                   -> IDLE
    R2  buffer non-empty, channel != 0 -> CS   (busy, or not sensed after TX/IDLE)
    R3  buffer non-empty, channel == 0 -> TX iff backoff == 0, else CS

The backoff is not observed, so the best an observation-only policy can do in R3 is a
TX probability. For a backoff drawn uniformly from [0, W) the share of idle-channel
decisions that transmit is 2 / (W + 1) (Bianchi's tau), with W = 16 * 2**max(r - 1, 0)
at retry counter r in this simulator's DCF.

Offline: every front equation is scored on the held-out agents against
  * the DCF actions (accuracy, NLL),
  * the rules (R1-R3 probabilities, R3 per retry counter),
  * the "rule model": R1-R3 with the per-retry TX rate taken from the train agents,
    i.e. the observable part of DCF written down by hand.
The simplest equation within --tolerance of the best train-agent NLL is selected and
written to <sr_pkl without .pkl>.eq.json, which ltc.run --legacy_type sr reads.

Closed loop (optional): steady-state metrics of the DCF run vs. the SR replay.
"""

import argparse
import json
import pickle
import re

import cloudpickle
import lz4.frame
import numpy as np
import pandas as pd

from ltc.agents.dcf import DCF
from ltc.agents.sr_jax import capped_indices, fronts
from ltc.sim.constants import Actions, MAX_RETRANSMISSION
from ltc.symbolic.split import load_split
from ltc.symbolic.util import SimplexCode
from ltc.utils.check_replay import collision_share
from ltc.utils.history import unpack_history
from ltc.utils.metrics import steady_state_metrics

TX, CS, IDLE = Actions.TX.value, Actions.CS.value, Actions.IDLE.value
EPS = 1e-6


def last_step(df: pd.DataFrame) -> int:
    return max(int(c.rsplit("_", 1)[1]) for c in df.columns if c.startswith("buffer_occupancy_pct_"))


def regions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    t = last_step(df)
    buf = df[f"buffer_occupancy_pct_{t}"].to_numpy() > 0
    busy = df[f"channel_last_cs_busy_{t}"].to_numpy() != 0
    retry = np.rint(df[f"status_retry_counter_{t}"].to_numpy() * MAX_RETRANSMISSION).astype(int)
    return {"empty": ~buf, "busy": buf & busy, "idle": buf & ~busy, "retry": retry}


def bianchi_tau(retry: np.ndarray) -> np.ndarray:
    w = np.minimum(DCF.CW_MIN * 2.0 ** np.maximum(retry - 1, 0), DCF.CW_MAX)
    return 2.0 / (w + 1.0)


def rule_model(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """R1-R3 with the per-retry TX rate estimated on the train agents."""
    tr, te = regions(train), regions(test)
    a = train["action"].to_numpy()
    rates = pd.Series(a[tr["idle"]] == TX).groupby(tr["retry"][tr["idle"]]).mean()
    # Retry counts the train agents never reached fall back to Bianchi's tau.
    p_tx = pd.Series(te["retry"]).map(rates).fillna(pd.Series(bianchi_tau(te["retry"]))).to_numpy()
    probs = np.zeros((len(test), len(Actions)))
    probs[te["empty"], IDLE] = 1.0
    probs[te["busy"], CS] = 1.0
    probs[te["idle"], TX] = p_tx[te["idle"]]
    probs[te["idle"], CS] = 1.0 - p_tx[te["idle"]]
    return probs


def sr_probs(model, df: pd.DataFrame, cap: int) -> np.ndarray:
    X = df[list(model.feature_names_in_)].astype(np.float32)
    index = capped_indices(model, cap)
    codes = model.predict(X, index=index)
    codes = np.asarray(codes, dtype=np.float32).reshape(len(df), -1)
    return np.asarray(SimplexCode(T=len(Actions)).probs(codes))


def score(probs: np.ndarray, df: pd.DataFrame) -> dict:
    a = df["action"].to_numpy()
    r = regions(df)
    p_act = probs[np.arange(len(a)), a]
    out = {
        "accuracy": float((probs.argmax(1) == a).mean()),
        "nll": float(-np.log(np.clip(p_act, EPS, 1.0)).mean()),
        "R1_p_idle_if_empty": float(probs[r["empty"], IDLE].mean()) if r["empty"].any() else None,
        "R1_p_idle_if_nonempty": float(probs[~r["empty"], IDLE].mean()),
        "R2_p_tx_if_channel_not_idle": float(probs[r["busy"], TX].mean()),
        "R3_p_tx_if_channel_idle": float(probs[r["idle"], TX].mean()),
    }
    idle = r["idle"]
    out["R3_by_retry"] = {
        int(k): {"n": int(m.sum()), "dcf": float((a[idle][m] == TX).mean()),
                 "model": float(probs[idle, TX][m].mean()), "bianchi": float(bianchi_tau(np.array([k]))[0])}
        for k in np.unique(r["retry"][idle]) for m in [r["retry"][idle] == k]
    }
    return out


def features_used(equation: str) -> list[str]:
    return sorted(set(re.findall(r"[a-z_]+_\d+", equation)))


def front_caps(model) -> list[int]:
    return sorted({int(c) for f in fronts(model) for c in f["complexity"]})


def equation_at(model, cap: int) -> list[str]:
    index = capped_indices(model, cap)
    index = index if isinstance(index, list) else [index]
    return [str(f.iloc[i]["equation"]) for f, i in zip(fronts(model), index)]


def closed_loop(path: str) -> dict:
    with lz4.frame.open(path, "rb") as f:
        _, history, meta = unpack_history(cloudpickle.load(f))
    throughput, fairness = steady_state_metrics(history, tx_slots=meta["tx_slots"])
    decisions = np.asarray(history.decisions).astype(bool)
    actions = np.asarray(history.actions)
    tail = slice(int(decisions.shape[1] * 0.8), None)
    d, a = decisions[:, tail].reshape(-1), actions[:, tail].reshape(-1)
    shares = {name: float((a[d] == v).mean()) for name, v in (("tx", TX), ("cs", CS), ("idle", IDLE))}
    return {"throughput": throughput, "fairness": fairness,
            "collision_share": collision_share(history), "decision_shares": shares}


def report(res: dict) -> str:
    lines = [f"# DCF recovery: {res['csv']}", "", "## Front (held-out agents)", "",
             "| cap | train NLL | test NLL | test acc | P(IDLE\\|empty) | P(TX\\|ch!=0) | P(TX\\|ch=0) | features |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    for c in res["front"]:
        s = c["test"]
        mark = " **(sel)**" if c["cap"] == res["selected"] else ""
        lines.append(f"| {c['cap']}{mark} | {c['train_nll']:.4f} | {s['nll']:.4f} | {s['accuracy']:.4f} | "
                     f"{fmt(s['R1_p_idle_if_empty'])} | {fmt(s['R2_p_tx_if_channel_not_idle'])} | "
                     f"{fmt(s['R3_p_tx_if_channel_idle'])} | {', '.join(c['features'])} |")
    rm, dcf = res["rule_model"], res["dcf_empirical"]
    lines += ["", f"Rule model (observable DCF): test NLL {rm['nll']:.4f}, acc {rm['accuracy']:.4f}. "
              f"DCF empirical P(TX|ch=0) = {dcf['R3_p_tx_if_channel_idle']:.4f}.", "",
              "## Selected equation", ""]
    lines += [f"- output {k}: `{e}`" for k, e in enumerate(res["selected_equation"])]
    sel = next(c for c in res["front"] if c["cap"] == res["selected"])["test"]["R3_by_retry"]
    lines += ["", "## R3: P(TX | buffer>0, channel idle) by retry counter", "",
              "| retry | n | DCF | SR | rule model | Bianchi 2/(W+1) |", "|---|---|---|---|---|---|"]
    for k, v in sel.items():
        lines.append(f"| {k} | {v['n']} | {v['dcf']:.4f} | {v['model']:.4f} | "
                     f"{rm['R3_by_retry'][k]['model']:.4f} | {v['bianchi']:.4f} |")
    if "closed_loop" in res:
        lines += ["", "## Closed loop", "", "| run | throughput | Jain | collisions | TX | CS | IDLE |",
                  "|---|---|---|---|---|---|---|"]
        for name, m in res["closed_loop"].items():
            s = m["decision_shares"]
            lines.append(f"| {name} | {m['throughput']:.4f} | {m['fairness']:.3f} | {m['collision_share']:.4f} | "
                         f"{s['tx']:.4f} | {s['cs']:.4f} | {s['idle']:.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a symbolic policy against DCF.")
    parser.add_argument("--file", required=True, help="history2csv dataset of the DCF-only run")
    parser.add_argument("--sr_pkl", required=True, help="Model from ltc.symbolic.dcf_distill")
    parser.add_argument("--split", default=None, help="Split .json (default <csv prefix>.split.json)")
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="Relative train-NLL window in which the simplest equation wins.")
    parser.add_argument("--dcf_history", default=None, help="DCF run history, for the closed-loop table")
    parser.add_argument("--sr_history", default=None, help="Replay with --legacy_type sr")
    parser.add_argument("--output", default=None, help="Output prefix (default <sr_pkl without .pkl>)")
    args = parser.parse_args()

    df = pd.read_csv(args.file)
    train_agents, test_agents = load_split(args.split or f"{args.file.removesuffix('.csv')}.split.json")
    train, test = df[df["agent"].isin(train_agents)], df[df["agent"].isin(test_agents)]
    with open(args.sr_pkl, "rb") as f:
        model = pickle.load(f)

    front = []
    for cap in front_caps(model):
        eqs = equation_at(model, cap)
        front.append({"cap": cap, "equations": eqs, "features": features_used(" ".join(eqs)),
                      "train_nll": score(sr_probs(model, train, cap), train)["nll"],
                      "test": score(sr_probs(model, test, cap), test)})
        print(f"cap {cap:2d}: train NLL {front[-1]['train_nll']:.4f}, test acc {front[-1]['test']['accuracy']:.4f}")

    best = min(c["train_nll"] for c in front)
    selected = min(c["cap"] for c in front if c["train_nll"] <= best * (1 + args.tolerance))
    empirical = np.eye(len(Actions))[test["action"].to_numpy()]
    res = {"csv": args.file, "selected": selected, "selected_equation": equation_at(model, selected),
           "front": front, "rule_model": score(rule_model(train, test), test),
           "dcf_empirical": score(empirical, test)}
    if args.dcf_history and args.sr_history:
        res["closed_loop"] = {"DCF": closed_loop(args.dcf_history), "SR": closed_loop(args.sr_history)}

    prefix = args.output or args.sr_pkl.removesuffix(".pkl")
    if "closed_loop" not in res:  # the replay was run with this pick; leave it (and make) alone
        with open(f"{prefix}.eq.json", "w") as f:
            json.dump({"index": selected, "equation": res["selected_equation"]}, f, indent=2)
    with open(f"{prefix}.eval.json", "w") as f:
        json.dump(res, f, indent=2)
    text = report(res)
    with open(f"{prefix}.eval.md", "w") as f:
        f.write(text)
    print(text)
