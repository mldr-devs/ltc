"""equations_gallery cells must reproduce the SR agent's decoder (SimplexCode on from_logits)."""
import importlib.util
import os
import pickle
import unittest

import numpy as np

HAS_SYMPY = importlib.util.find_spec('sympy') is not None
if HAS_SYMPY:
    import jax.numpy as jnp
    import sympy as sp

    from ltc.symbolic import equations_gallery as g
    from ltc.symbolic.util import SimplexCode

# Optional real model: LTC_SR_SYMPY_PKL=*.cap12.sympy.pkl, LTC_SR_MODEL_PKL=*.split_sr.pkl
SYMPY_PKL = os.environ.get('LTC_SR_SYMPY_PKL')
MODEL_PKL = os.environ.get('LTC_SR_MODEL_PKL')
SIGMA = {'sigma': lambda z: 1 / (1 + np.exp(-z))}


def synthetic_equations(seed=0):
    """Nine outputs that mix every discrete and continuous input of the gallery."""
    rng = np.random.default_rng(seed)
    x = {n: sp.Symbol(n) for f in g.FACTORS.values() for lv in f[1].values() for n in lv}
    a, s, u = (sp.Symbol(n) for n in g.CONTINUOUS)
    terms = [a, s, u, sp.exp(-a), a * s, u / (a + 1.5),
             x['channel_last_cs_busy_19'], sp.exp(x['channel_last_cs_busy_19'] + s),
             x['action_cs_19'] / (x['action_duration_19'] + 0.3), x['action_tx_19'] * x['action_duration_19'],
             sp.exp(x['channel_last_tx_collision_other_19']) * x['action_duration_19']]
    return [sum(sp.Float(rng.normal()) * t for t in rng.choice(terms, 4, replace=False)) for _ in range(9)]


@unittest.skipUnless(HAS_SYMPY, 'needs sympy (pip install .[symbolic])')
class TestEquationsGallery(unittest.TestCase):

    def check_decoder(self, eqs, n_points=20, seed=1):
        """rho, probabilities and argmax of every cell vs SimplexCode at random inputs."""
        code = SimplexCode(T=len(eqs) + 1)
        rng = np.random.default_rng(seed)
        short = [sp.Symbol(c) for c, _, _ in g.CONTINUOUS.values()]
        for labels, subs, rho in g.columns(eqs):
            cells = sp.lambdify(short, rho, [SIGMA, 'numpy'])
            for _ in range(n_points):
                cont = {k: rng.uniform(*r) for k, (_, _, r) in g.CONTINUOUS.items()}
                point = {sp.Symbol(k): v for k, v in {**cont, **subs}.items()}
                y = np.array([float(e.subs(point)) for e in eqs], dtype=np.float32)
                codes = code.from_logits(jnp.asarray(y[None]))
                T = code.T
                want = np.asarray((T - 1) / T * (codes @ code.codes) + 1 / T)[0]
                got = np.array(cells(*cont.values()), dtype=np.float64)
                np.testing.assert_allclose(got, want, atol=1e-5, err_msg=str(labels))
                p = np.clip(got, 0, None) / np.clip(got, 0, None).sum()
                np.testing.assert_allclose(p, np.asarray(code.probs(codes))[0], atol=1e-5, err_msg=str(labels))
                self.assertEqual(int(np.argmax(got)), int(code.decode(codes)[0]), labels)

    def test_synthetic_matches_decoder(self):
        self.check_decoder(synthetic_equations())

    def test_columns_respect_simulator(self):
        for _, subs, _ in g.columns(synthetic_equations()):
            self.assertEqual(subs['action_tx_19'] + subs['action_cs_19'], 1)
            self.assertEqual(subs['channel_last_cs_busy_19'] != -1, subs['action_cs_19'] == 1)
            if subs['channel_last_tx_collision_other_19'] != -1:
                self.assertEqual(subs['action_tx_19'], 1)

    def test_display_rounding(self):
        e = sp.Float(1.39e-17) + sp.Float(0.99997) * g.SIG(sp.Symbol('a')) + sp.Float(0.123456)
        self.assertEqual(str(g.rnd(e)), 'sigma(a) + 0.123')

    @unittest.skipUnless(SYMPY_PKL, 'set LTC_SR_SYMPY_PKL to a *.sympy.pkl')
    def test_model_matches_decoder(self):
        with open(SYMPY_PKL, 'rb') as f:
            self.check_decoder(pickle.load(f)['equations'], n_points=50)

    @unittest.skipUnless(SYMPY_PKL and MODEL_PKL, 'set LTC_SR_SYMPY_PKL and LTC_SR_MODEL_PKL')
    def test_sympy_pkl_matches_pysr(self):
        """The exported equations are the ones SRJaxAgent runs (jax callables at the same cap)."""
        from ltc.agents.sr_jax import capped_indices
        with open(SYMPY_PKL, 'rb') as f:
            d = pickle.load(f)
        with open(MODEL_PKL, 'rb') as f:
            sr = pickle.load(f)
        names = list(sr.feature_names_in_)
        X = np.random.default_rng(2).uniform(-1, 1.5, size=(200, len(names)))
        col = dict(zip(names, X.T))
        for e, eq in zip(sr.jax(capped_indices(sr, d['cap'])), d['equations']):
            want = np.broadcast_to(sp.lambdify([sp.Symbol(n) for n in d['features']], eq, 'numpy')(
                *(col[n] for n in d['features'])), 200)
            got = np.asarray(e['callable'](jnp.asarray(X, jnp.float32), e['parameters']))
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
