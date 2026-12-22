import unittest

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal

from ltc.sim.constants import TAU, TRAFFIC_LEVELS
from ltc.sim.traffic import _ss_step, aggregate_loc, cox_traffic, design, InitialStateConf


class TrafficTestCase(unittest.TestCase):
    def test_ss(self):
        dt = 1e-3
        fs = 1 / dt  # Sampling frequency in Hz
        cutoff = 1 / (10 * dt)  # Desired 3dB cutoff frequency in Hz
        order = 2  # Filter order

        nyquist = fs / 2
        normalized_cutoff = cutoff / nyquist

        b, a = signal.butter(order, normalized_cutoff, btype="low", analog=False)

        A, B, C, D = signal.tf2ss(b, a)
        A, B, C, D = jax.tree.map(jnp.squeeze, (A, B, C, D))

        u = np.random.randn(6)
        y, _ = signal.lfilter(b, a, u, zi=np.zeros((order,)))

        x = np.zeros((A.shape[0],))

        def step(x, u):
            y, x = _ss_step(x, u, A, B, C, D)
            return x, y.squeeze()

        _, yjax = jax.lax.scan(step, x, u)

        self.assertTrue(np.allclose(y, yjax))

    def test_cycle(self):
        model = cox_traffic(f3dB=1 / (10 * TAU))
        state = model.init(jax.random.key(4))
        state, frames = model.sample(state, key=jax.random.key(44))

    def test_stats(self):
        model = cox_traffic(f3dB=1 / (10 * TAU), loc=0.1, scale=0.75)
        state = model.init(jax.random.key(4))
        stats = model.stats()


        keys = jax.random.split(jax.random.PRNGKey(44), 100000)
        _, yjax = jax.lax.scan(model.sample, state, keys)

        # import matplotlib.pyplot as plt
        #
        # l,c,_,_ = plt.acorr(yjax-yjax.mean(),maxlags=4)
        # plt.show()
        # estimated_acf = c[5]
        #
        estimated_acf=np.corrcoef(yjax[:-1]-yjax.mean(), yjax[1:]-yjax.mean())[1,0]


        self.assertAlmostEqual(yjax.mean(), stats.mean, places=3)
        self.assertAlmostEqual(yjax.var(), stats.variance, places=1)
        self.assertAlmostEqual(estimated_acf, stats.acf_lag1, places=2)
        ...

    def test_aggregate_loc(self):
        for rho in TRAFFIC_LEVELS.values():
            for n in (5, 40):
                model = cox_traffic(f3dB=1.0, loc=aggregate_loc(rho, n), scale=0.0)
                states = jax.vmap(model.init)(jax.random.split(jax.random.key(0), n))
                sample = lambda s, k: jax.vmap(model.sample)(s, jax.random.split(k, n))
                _, frames = jax.lax.scan(sample, states, jax.random.split(jax.random.key(1), 200_000))
                load = n * jnp.mean(frames[1000:] > 0)
                self.assertAlmostEqual(float(load), rho, delta=0.02 * rho)

    def test_aggregate_loc_bursty(self):
        for scale, f3dB in ((2.779202598899199, 9.11743253099927), (8.263366447564541, 0.9117432530999271)):
            for rho, n in ((0.1, 5), (1.0, 40)):
                model = cox_traffic(f3dB=f3dB, loc=aggregate_loc(rho, n, scale, f3dB), scale=scale,
                                    initial_state=InitialStateConf.NORMAL)
                states = jax.vmap(model.init)(jax.random.split(jax.random.key(0), 400))
                sample = lambda s, k: jax.vmap(model.sample)(s, jax.random.split(k, 400))
                _, frames = jax.lax.scan(sample, states, jax.random.split(jax.random.key(1), 50_000))
                load = n * jnp.mean(frames > 0)
                self.assertAlmostEqual(float(load), rho, delta=0.05 * rho)

    def test_rate_acf(self):
        for k, order in ((10, 1), (30, 3)):
            f3dB, loc, scale = 1 / (k * TAU), 0.1, 0.75
            stats = cox_traffic(f3dB=f3dB, order=order, loc=loc, scale=scale).stats()

            # Simulate the rate directly; the model only exposes counts.
            b, a = signal.butter(order, 2 * TAU * f3dB, btype="low")
            u = loc + scale * np.random.default_rng(0).standard_normal(2_000_000)
            rate = np.exp(signal.lfilter(b, a, u)[10_000:])
            estimated_acf = np.corrcoef(rate[:-1], rate[1:])[1, 0]

            self.assertAlmostEqual(estimated_acf, stats.rate_acf_lag1, places=2)
            # Poisson noise only adds variance, so counts correlate less than the rate.
            self.assertLess(stats.acf_lag1, stats.rate_acf_lag1)

    def test_burn_in(self):
        params = dict(f3dB=1 / (10 * TAU), loc=3.0, scale=0.5, initial_state=InitialStateConf.NORMAL)
        keys = jax.random.split(jax.random.key(0), 20_000)
        x0 = jax.vmap(cox_traffic(**params, burn_in=0).init)(keys).x
        x = jax.vmap(cox_traffic(**params).init)(keys).x
        # Steady-state mean of the state: (I - A)^-1 B loc.
        b, a = signal.butter(1, 2 * TAU * params['f3dB'])
        A, B, _, _ = signal.tf2ss(b, a)
        x_ss = np.linalg.solve(np.eye(A.shape[0]) - A, B * params['loc']).item()
        self.assertAlmostEqual(float(x0.mean()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(x.mean()), x_ss, delta=0.02 * x_ss)

    def test_design(self):
        for q25, q75, k, order in ((0.5, 2.0, 10, 1), (0.05, 0.3, 50, 2)):
            params = design(q25, q75, time_scale=k * TAU, order=order)

            # Simulate the log rate directly to check its quartiles.
            b, a = signal.butter(order, params['f3dB'] * 2 * TAU, btype="low")
            u = params['loc'] + params['scale'] * np.random.default_rng(0).standard_normal(1_000_000)
            rate = np.exp(signal.lfilter(b, a, u)[10_000:])
            e25, e75 = np.quantile(rate, [0.25, 0.75])
            self.assertAlmostEqual(e25, q25, delta=0.03 * q25)
            self.assertAlmostEqual(e75, q75, delta=0.03 * q75)

            # The model itself runs with these parameters.
            model = cox_traffic(**params)
            model.sample(model.init(jax.random.key(0)), jax.random.key(1))


if __name__ == "__main__":
    unittest.main()
