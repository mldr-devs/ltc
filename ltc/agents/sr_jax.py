from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from chex import dataclass, PRNGKey, Array
from reinforced_lib.agents import BaseAgent, AgentState

from ltc.sim.constants import Features
from ltc.sim.features import select_features
from ltc.symbolic.util import LOGIT_LOSS, LOGIT_LOSS_WEIGHTED, SimplexCode


def fronts(sr_model) -> list:
    """Every output's front; a list of per-case models contributes all of its outputs in order."""
    if isinstance(sr_model, (list, tuple)):
        return [f for m in sr_model for f in fronts(m)]
    equations = sr_model.equations_
    return equations if isinstance(equations, list) else [equations]


def capped_indices(sr_model, complexity_cap: int | None):
    """Per output, the most complex front equation within ``complexity_cap``; None defers to PySR."""
    if complexity_cap is None:
        return None
    indices = [max(np.flatnonzero(f['complexity'].to_numpy() <= complexity_cap), default=0) for f in fronts(sr_model)]
    indices = [int(i) for i in indices]
    return indices if len(indices) > 1 else indices[0]


@dataclass
class SRJaxState(AgentState):
    parameters: Any


class SRJaxAgent(BaseAgent):
    FEATURES = tuple(Features)

    def __init__(
        self, sr_model, complexity_cap: int | None = None, n_actions: int = 2, n_features: int | None = None,
        stochastic: bool = False, temperature: float = 1.0,
    ):
        # A list of models is one model per case (ltc.symbolic.sr_split --case); each row uses the first whose case matches.
        models = list(sr_model) if isinstance(sr_model, (list, tuple)) else [sr_model]
        first = models[0]
        feature_names = getattr(first, 'feature_names_in_', None)
        # Full input width (the SR-Ą fit may use only some of these columns).
        n_inputs = getattr(first, 'ltc_n_inputs', getattr(first, 'n_features_in_', None if feature_names is None else len(feature_names)))
        # SR-Ą models take extra inputs (n_stations, rho) after the observation; ltc.run appends them in this order.
        default = ['n_stations'] if n_features is not None and n_inputs == n_features + 1 else []
        self.extras = tuple(getattr(first, 'ltc_extras', default)) if n_features is not None else ()
        if n_features is not None and n_inputs is not None and n_inputs != n_features + len(self.extras):
            raise ValueError(
                f'The symbolic model was fitted on {n_inputs} features but the simulation supplies '
                f'{n_features} + {list(self.extras)}. Match --window_size to the history the model was distilled from.'
            )
        if len(models) > 1 and not all(hasattr(m, 'ltc_case') and m.ltc_n_inputs == n_inputs for m in models):
            raise ValueError('Per-case models need ltc_case and the same input width.')

        simplex = SimplexCode(T=n_actions)
        callables, parameters, columns = [], [], []
        for m in models:
            index = capped_indices(m, complexity_cap)
            rows = m.get_best(index=index)
            for k, row in enumerate(rows if isinstance(rows, list) else [rows]):
                print(f'SR {getattr(m, "ltc_case", "")} output {k}: complexity {row["complexity"]}, loss {row["loss"]:.5g}: {row["equation"]}')
            jaxeqs = m.jax(index)
            jaxeqs = jaxeqs if isinstance(jaxeqs, list) else [jaxeqs]
            if len(jaxeqs) != simplex.T - 1:
                raise ValueError(f'The model has {len(jaxeqs)} outputs, {n_actions} actions need {simplex.T - 1}.')
            callables.append(tuple(jax.jit(eq['callable']) for eq in jaxeqs))
            parameters.append([eq['parameters'] for eq in jaxeqs])
            cols = getattr(m, 'ltc_columns', None)
            columns.append(None if cols is None else tuple(cols))
        cases = tuple(tuple(sorted(m.ltc_case.items())) for m in models) if len(models) > 1 else None

        self.init = jax.jit(partial(self.init, parameters=parameters))
        self.update = jax.jit(self.update)
        self.sample = jax.jit(partial(
            self.sample, callables=tuple(callables), simplex=simplex, stochastic=stochastic, temperature=temperature,
            logit=first.elementwise_loss in (LOGIT_LOSS, LOGIT_LOSS_WEIGHTED), n_inputs=n_inputs,
            columns=tuple(columns), cases=cases,
        ))

    @staticmethod
    def init(key: PRNGKey, parameters: Any) -> SRJaxState:
        return SRJaxState(parameters=parameters)

    @staticmethod
    def update(state: SRJaxState, key: PRNGKey, env_state: Array, action: Array, reward: Array, terminal: Array) -> SRJaxState:
        return state

    @staticmethod
    def sample(
        state: SRJaxState, key: PRNGKey, env_state: Array, callables, simplex: SimplexCode,
        stochastic: bool, temperature: float, logit: bool, n_inputs: int | None = None, columns: tuple = (None,),
        cases: tuple | None = None,
    ) -> Array:
        if env_state.ndim == 2:
            # A [window, features] observation; a flat row already holds the selected features and the extras.
            env_state = select_features(env_state, SRJaxAgent.FEATURES)
        x = env_state.reshape(1, -1).astype(jnp.float32)
        if n_inputs is not None and x.shape[1] != n_inputs:
            raise ValueError(f'The SR model takes {n_inputs} inputs, the agent got {x.shape[1]}.')
        codes = jnp.stack([
            jnp.stack([f(x if c is None else x[:, jnp.asarray(c)], p).reshape(()) for f, p in zip(fs, ps)])
            for fs, ps, c in zip(callables, state.parameters, columns)
        ])
        if cases is not None:
            # shortcut: a row matching no case (IDLE, never in the teacher data) uses the first model.
            match = jnp.array([jnp.all(jnp.array([x[0, i] == v for i, v in case])) for case in cases])
            codes = codes[jnp.argmax(match)]
        codes = codes.reshape(1, -1)
        if logit:
            codes = simplex.from_logits(codes)
        if stochastic:
            logits = jnp.log(jnp.clip(simplex.probs(codes)[0], 1e-12)) / temperature
            return jax.random.categorical(key, logits)
        return simplex.decode(codes)[0]
