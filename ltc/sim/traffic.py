from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.signal as signal
from scipy.stats import norm
from jax import tree

from ltc.sim.constants import TAU


@jax.tree_util.register_dataclass
@dataclass
class ModelState:
    x: jax.Array


@jax.tree_util.register_dataclass
@dataclass
class ModelStats:
    mean: float
    variance: float
    acf_lag1: float
    rate_mean: float
    rate_variance: float
    rate_acf_lag1: float

    @property
    def fano_factor(self) -> float:
        """https://en.wikipedia.org/wiki/Fano_factor"""
        return self.variance / self.mean if self.mean != 0 else np.inf


class TrafficModel(NamedTuple):
    init: Callable[[jax.Array], ModelState]
    sample: Callable[[ModelState, jax.Array], Tuple[ModelState, jax.Array]]
    stats: Callable[[], ModelStats]


def _ss_step(
    x: jax.Array, u: jax.Array, A: jax.Array, B: jax.Array, C: jax.Array, D: jax.Array
) -> tuple[jax.Array, jax.Array]:
    x_next = A @ x + B * u
    y = C @ x + D * u
    return y.squeeze(), x_next


class InitialStateConf(Enum):
    ZERO = 0
    NORMAL = 1


def aggregate_loc(
    rho: float, n_stations: int, tx_slots: int,
    scale: float = 0.0, f3dB: float = 1.0, order: int = 1,
) -> float:
    """`loc` giving an aggregate offered load of `rho` packets per frame-time.

    One TX subframe delivers one packet and occupies `tx_slots` mini-slots, so the
    channel serves one packet per frame-time and the offered load is

        rho = n_stations * E[frames per station per mini-slot] * tx_slots

    Counts are Poisson with a log-normal rate, E[n] = exp(loc + var_y / 2), and the
    Butterworth filter has unit DC gain, which gives the inversion below. Note this
    is a rate, unlike the v1 fit, which matched a binarised arrival probability
    because v1's buffer held a single frame.
    """
    fs = 1 / TAU
    normalized_cutoff = f3dB / (fs / 2)
    b, a = signal.butter(order, normalized_cutoff, btype="low", analog=False)
    _, (h,) = signal.dimpulse(system=(b, a, 1), n=int(fs / normalized_cutoff))
    var_y = scale ** 2 * float(np.sum(np.square(h)))
    return float(np.log(rho / (n_stations * tx_slots)) - 0.5 * var_y)


def cox_traffic(
    f3dB: float,
    order: int = 1,
    loc: float = 0.0,
    scale: float = 1.0,
    initial_state=InitialStateConf.ZERO,
    burn_in: int = 100,
) -> TrafficModel:
    """
    Model factory.

    This function creates a pair of functions used to initialize and sample form traffic model.
    The model is a Cox process.
    For each TXOP the number of frames is drawn from Poisson distribution whose rate parameter is controlled by the filtered white noise.

    For filtration, we use Butterworth filter. The :param f3dB: controls the rage of autocompletion in a traffic pattern (lower f results in longer dependence).

    :param f3dB: Cutoff frequency in Hz; `1/(k TAU)` gives a time scale of `k` TXOPs (needs `k > 2`). The log-rate ACF falls to 1/e after about `k/(2 pi)` TXOPs (order 1) to `k/3` (order 3-4).
    :param order: Filter order
    :param loc: Noise location
    :param scale: Noise scale
    :param initial_state: How initial state is constructed
    :param burn_in: Steps run after a NORMAL init to reach steady state
    :return: Model
    """

    fs = 1 / TAU
    nyquist = fs / 2
    normalized_cutoff = f3dB / nyquist
    b, a = signal.butter(order, normalized_cutoff, btype="low", analog=False)

    A, B, C, D = tree.map(jnp.asarray, signal.tf2ss(b, a))
    n_states = A.shape[0]

    # for scalar signals
    B, C, D = tree.map(lambda x: x.flatten(), (B, C, D))

    def init(key: jax.Array) -> ModelState:
        match initial_state:
            case InitialStateConf.ZERO:
                return ModelState(x=jnp.zeros((n_states,)))
            case InitialStateConf.NORMAL:
                x_key, burn_key = jax.random.split(key)
                state = ModelState(x=jax.random.normal(x_key, (n_states,)))
                state, _ = jax.lax.scan(step, state, jax.random.split(burn_key, burn_in))
                return state
            case _:
                raise Exception(f"Unknown initial_state {initial_state}")

    def step(state: ModelState, key: jax.Array) -> tuple[ModelState, jax.Array]:
        state_key, obs_key = jax.random.split(key)
        u = loc + scale * jax.random.normal(state_key)
        y, x = _ss_step(state.x, u, A, B, C, D)
        n = jax.random.poisson(obs_key, lam=jnp.exp(y))
        return ModelState(x=x), n

    def stats() -> ModelStats:
        n = int(fs / normalized_cutoff)  # time to reach steady state
        #Numerator (`b`) and denominator (`a`)
        t, (y,) = signal.dimpulse(system=(b,a,1),n=n)

        log_rate_loc = loc*y.sum()
        log_rate_var = np.sum(np.square(scale)*np.square(y))
        # https://en.wikipedia.org/wiki/Log-normal_distribution
        rate_loc = np.exp(log_rate_loc+0.5*log_rate_var)
        rate_var = (np.exp(log_rate_var)-1)*np.exp(2*log_rate_loc+log_rate_var)

        # https://en.wikipedia.org/wiki/Law_of_total_expectation
        # https://en.wikipedia.org/wiki/Law_of_total_variance

        count_mean = rate_loc
        count_var = rate_loc + rate_var


        log_rate_lag_1_acv = scale**2 * np.dot(y[:-1,0],y[1:,0])
        rate_acv = np.exp(2*log_rate_loc + log_rate_var)*(np.exp(log_rate_lag_1_acv)-1)
        count_lag_1_acv = rate_acv
        count_lag_1_acf = count_lag_1_acv/count_var
        rate_lag_1_acf = rate_acv/rate_var if rate_var > 0 else np.nan

        return ModelStats(mean=count_mean, variance=count_var, acf_lag1=count_lag_1_acf,
                          rate_mean=rate_loc, rate_variance=rate_var, rate_acf_lag1=rate_lag_1_acf)

    return TrafficModel(init, step, stats)

def design(rate_q25: float, rate_q75: float, time_scale: float, order: int = 1) -> dict:
    """
    Cox model parameters whose stationary rate has the given quartiles.

    The rate is log-normal, so its quartiles fix the log-rate mean and std;
    `loc` and `scale` are rescaled by the filter's DC gain and noise gain.

    :param rate_q25: First quartile of the rate
    :param rate_q75: Third quartile of the rate
    :param time_scale: `1/f3dB` in seconds; pass `k * TAU` for `k` TXOPs
    :param order: Filter order
    :return: Keyword arguments for `cox_traffic`
    """
    if not 0 < rate_q25 < rate_q75:
        raise ValueError("Require 0 < rate_q25 < rate_q75")

    f3dB = 1 / time_scale
    # Unit-input stats give the filter gains: log rate ~ N(gain, noise_gain).
    unit = cox_traffic(f3dB=f3dB, order=order, loc=1.0, scale=1.0).stats()
    noise_gain = np.log1p(unit.rate_variance / unit.rate_mean**2)
    gain = np.log(unit.rate_mean) - 0.5 * noise_gain

    z = norm.ppf(0.75)
    mu = 0.5 * (np.log(rate_q25) + np.log(rate_q75))
    sigma = (np.log(rate_q75) - np.log(rate_q25)) / (2 * z)

    return {'f3dB': f3dB, 'order': order, 'loc': float(mu / gain), 'scale': float(sigma / np.sqrt(noise_gain))}
