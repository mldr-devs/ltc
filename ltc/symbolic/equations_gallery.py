"""One-page gallery of the SR policy, per action and per combination of discrete inputs.

Rows: discrete inputs (column headers), then the actions tx_1..cs_5 with their decoded
scores rho_a. Columns: every valid combination of discrete inputs; equal adjacent cells
are merged. A cell is a number (no continuous input), a line (1), a heatmap (2) or the
formula (3+). Typeset with LaTeX + pgfplots on one large page.

    python -m ltc.symbolic.equations_gallery model.sympy.pkl [-o out.pdf]

Needs lualatex with pgfplots, adjustbox and standalone.
"""
import argparse
import itertools
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sympy as sp

from ltc.symbolic.util import simplex_code

# Discrete inputs (domains from build_observation_entry/normalize_obs, ltc sr-a3):
# symbol -> (description, {level: substitution}). One-hot action columns form one input.
FACTORS = {
    'b': ('last CS busy', {str(v): {'channel_last_cs_busy_19': v} for v in (-1, 0, 1)}),
    'p': ('previous action', {'TX': {'action_tx_19': 1, 'action_cs_19': 0},
                              'CS': {'action_tx_19': 0, 'action_cs_19': 1}}),
    'c': ('TX collided with other type', {str(v): {'channel_last_tx_collision_other_19': v} for v in (-1, 0, 1)}),
    'd': ('previous duration [slots]', {str(k): {'action_duration_19': sp.Rational(k, 5)} for k in range(1, 6)}),
}
# Continuous inputs: symbol, description, plotted range (sentinel -1 not drawn).
CONTINUOUS = {
    'buffer_oldest_age_norm_19': ('a', 'oldest packet age (norm.)', (0.0, 1.0)),
    'channel_sensed_busy_pct_window_19': ('s', 'sensed busy fraction (window)', (0.0, 1.0)),
    'status_unique_ltc_tx_window_19': ('u', 'unique LTC transmitters / 10', (0.0, 4.0)),
}
ACTIONS = [f'tx_{k}' for k in range(1, 6)] + [f'cs_{k}' for k in range(1, 6)]
SIG = sp.Function('sigma')
W = 4.2  # column width [cm]
TIKZ = r'\begin{tikzpicture}[baseline=(current bounding box.center)]'


def valid(s):
    """Reject combinations the simulator cannot produce."""
    busy, coll = s['channel_last_cs_busy_19'], s['channel_last_tx_collision_other_19']
    return (busy != -1) == (s['action_cs_19'] == 1) and (coll == -1 or s['action_tx_19'] == 1)


def simplest(e):
    """Shortest of several simplified forms; integral floats become integers."""
    cands = [f(e).evalf() for f in (lambda x: x, sp.simplify, sp.expand, sp.factor_terms)]
    cands = [c.xreplace({n: sp.Integer(int(n)) for n in c.atoms(sp.Float) if n == int(n)}) for c in cands]
    return min(cands, key=lambda c: (sp.count_ops(c), str(c)))


def scores(ys):
    """rho_a of SimplexCode.probs(from_logits(y)), before clipping at 0."""
    C = np.asarray(simplex_code(len(ys) + 1), dtype=np.float64)
    lo, hi = C.min(1), C.max(1)
    sig = [SIG(y) if y.free_symbols else sp.Float(1 / (1 + np.exp(-float(y)))) for y in ys]
    T = C.shape[1]
    return [sp.Float((T - 1) / T * C[:, a] @ lo + 1 / T) + sum(
        sp.Float((T - 1) / T * C[i, a] * (hi[i] - lo[i])) * sig[i] for i in range(len(ys)) if C[i, a] != 0)
        for a in range(T)]


def rnd(e, digits=3):
    """Round floats for display; drop round-off noise, integral floats become integers."""
    e = e.xreplace({n: sp.Float(n, digits) if abs(n) > 1e-9 else sp.Integer(0) for n in e.atoms(sp.Float)})
    return e.xreplace({n: sp.Integer(round(float(n))) for n in e.atoms(sp.Float) if abs(float(n) - round(float(n))) < 1e-3})


def tex(e):
    """Formula as a left-aligned array, one additive term per line."""
    terms = sorted(sp.Add.make_args(rnd(e)), key=lambda t: (bool(t.free_symbols), sp.default_sort_key(t)))
    lines = []
    for k, t in enumerate(terms):
        neg = t.could_extract_minus_sign()
        s = sp.latex(-t if neg else t)
        lines.append(('-' if neg else ('+' if k else '')) + s)
    return r'\begin{array}{@{}l@{}} \rho=' + r' \\ '.join(lines) + r' \end{array}'


def sym(e):
    """Free symbols sorted by name, so plot axes do not depend on set order."""
    return sorted(e.free_symbols, key=lambda s: s.name)


def evaluate(e, n):
    v = sym(e)
    f = sp.lambdify(v, e, modules=[{'sigma': lambda x: 1 / (1 + np.exp(-x))}, 'numpy'])
    rng = {s: next(r for c, _, r in CONTINUOUS.values() if c == s.name) for s in v}
    grid = np.meshgrid(*(np.linspace(*rng[s], n) for s in v), indexing='xy')
    with np.errstate(all='ignore'):
        return grid, np.broadcast_to(np.asarray(f(*grid), float), grid[0].shape)


def runs(values):
    """(start, length) of runs of equal adjacent values."""
    out, i = [], 0
    for _, g in itertools.groupby(values):
        k = len(list(g))
        out.append((i, k))
        i += k
    return out


def cell(e, ab, build, name):
    """LaTeX for one cell; ab = shared (min, max) of the row."""
    v = sym(e)
    if not v:
        return f'${float(e):.4g}$'
    if len(v) > 2:
        return rf'\adjustbox{{max width={W - 0.2}cm, valign=c}}{{\scriptsize ${tex(e)}$}}'
    lo, hi = ab
    rng = [next(r for c, _, r in CONTINUOUS.values() if c == s.name) for s in v]
    opts = (rf'scale only axis, width={W - 1.6}cm, height=2.2cm, tick label style={{font=\tiny}},'
            rf' xtick={{{rng[0][0]:g},{sum(rng[0]) / 2:g},{rng[0][1]:g}}},'
            rf' label style={{font=\scriptsize}}, title style={{font=\tiny, text width={W - 0.5}cm, align=center}},'
            rf' title={{${tex(e)}$}}, xlabel={{${v[0].name}$}}')
    if len(v) == 1:
        (x,), z = evaluate(e, 101)
        np.savetxt(build / f'{name}.dat', np.c_[x, z], fmt='%.6g')
        pad = 0.05 * (hi - lo)
        return (TIKZ + rf'\begin{{axis}}[{opts}, ymin={lo - pad:.4g}, ymax={hi + pad:.4g},'
                rf' ylabel={{$\rho$}}]\addplot[thick, blue!70!black] table {{{name}.dat}};'
                r'\end{axis}\end{tikzpicture}')
    (x, y), z = evaluate(e, 41)
    np.savetxt(build / f'{name}.dat', np.c_[x.ravel(), y.ravel(), z.ravel()], fmt='%.6g')
    return (TIKZ + rf'\begin{{axis}}[{opts}, ylabel={{${v[1].name}$}}, enlargelimits=false,'
            rf' colormap name=viridis, point meta min={lo:.4g}, point meta max={hi:.4g}]'
            rf'\addplot[matrix plot*, mesh/cols=41, point meta=explicit] table[meta index=2] {{{name}.dat}};'
            r'\end{axis}\end{tikzpicture}')


def colorbar(ab):
    return (TIKZ + rf'\begin{{axis}}[hide axis, scale only axis, width=1pt, height=1pt,'
            rf' colormap name=viridis, point meta min={ab[0]:.4g}, point meta max={ab[1]:.4g}, colorbar,'
            r' colorbar style={height=3cm, width=0.25cm, tick label style={font=\tiny}}]'
            r'\addplot[draw=none] coordinates {(0,0)};\end{axis}\end{tikzpicture}')


def columns(eqs):
    """(levels, substitution, rho per action) for every valid combination of discrete inputs."""
    rename = {sp.Symbol(k): sp.Symbol(c) for k, (c, _, _) in CONTINUOUS.items()}
    keys = list(FACTORS)
    known = {n for k in keys for lv in FACTORS[k][1].values() for n in lv} | set(CONTINUOUS)
    assert {s.name for e in eqs for s in e.free_symbols} <= known

    cols = []
    for labels in itertools.product(*(FACTORS[k][1] for k in keys)):
        subs = {n: v for k, l in zip(keys, labels) for n, v in FACTORS[k][1][l].items()}
        if valid(subs):
            ys = [simplest(e.subs({sp.Symbol(n): v for n, v in subs.items()}).evalf()).xreplace(rename)
                  for e in eqs]
            cols.append((labels, subs, scores(ys)))
    return cols


def document(model, build):
    keys = list(FACTORS)
    cols = [(labels, rho) for labels, _, rho in columns(model['equations'])]
    n = len(cols)
    out = [r'\begin{tabular}{|l|' + 'c|' * n + 'c}', r'\hline']
    for r, k in enumerate(keys):  # header rows, merged over equal prefixes
        prefixes = [c[0][:r + 1] for c in cols]
        row = [rf'${k}$: {FACTORS[k][0]}']
        row += [rf'\multicolumn{{{m}}}{{c|}}{{\textbf{{{prefixes[i][-1]}}}}}' for i, m in runs(prefixes)]
        out.append(' & '.join(row) + r' & \\ \hline')
    for a, act in enumerate(ACTIONS):
        exprs = [c[1][a] for c in cols]
        vals = [z[np.isfinite(z)] for e in exprs if 0 < len(sym(e)) <= 2 for z in [evaluate(e, 41)[1]]]
        ab = (float(np.min(np.concatenate(vals))), float(np.max(np.concatenate(vals)))) if vals else (0, 1)
        row = [r'\texttt{' + act.replace('_', r'\_') + '}']
        for i, m in runs(exprs):
            body = cell(exprs[i], ab, build, f'{act}_{i}')
            row.append(rf'\multicolumn{{{m}}}{{c|}}{{\rule{{0pt}}{{2.5ex}}{body}}}')
        row.append(colorbar(ab) if any(len(sym(e)) == 2 for e in exprs) else '')
        out.append(' & '.join(row) + r' \\ \hline')
    out.append(r'\end{tabular}')

    legend = ', '.join(rf'${c}$: {d}' for c, d, _ in CONTINUOUS.values())
    head = (r'\documentclass[border=8mm]{standalone}' '\n'
            r'\usepackage{amsmath,adjustbox,pgfplots}\pgfplotsset{compat=1.18}' '\n'
            r'\begin{document}\begin{minipage}{' + f'{n * W + 10}cm' + r'}' '\n'
            r'{\Large SR policy, cap ' + str(model['cap']) + r': action scores '
            r'$\rho_a = \tfrac{1}{10} + \tfrac{9}{10}\sum_i C_{ia}\,(\ell_i + (h_i-\ell_i)\,\sigma(y_i))$, '
            r'$p_a \propto \max(\rho_a, 0)$}\\[2mm]' '\n'
            r'Continuous inputs: ' + legend + r'. Discrete inputs are the header rows; '
            r'merged cells do not depend on the inputs they span.\\[4mm]' '\n')
    return head + '\n'.join(out) + '\n' + r'\end{minipage}\end{document}' + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pkl', help='*.sympy.pkl with equations, features and cap')
    p.add_argument('-o', '--out')
    args = p.parse_args()
    out = Path(args.out or Path(args.pkl).with_suffix('.gallery.pdf')).resolve()

    with open(args.pkl, 'rb') as f:
        model = pickle.load(f)

    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        (build / 'gallery.tex').write_text(document(model, build))
        r = subprocess.run(['lualatex', '-interaction=nonstopmode', '-halt-on-error', 'gallery.tex'],
                           cwd=build, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stdout[-3000:])
        shutil.copy(build / 'gallery.pdf', out)
        shutil.copy(build / 'gallery.tex', out.with_suffix('.tex'))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
