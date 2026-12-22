import os
# setdefault, not assignment: a plain assignment here silently overrode whatever
# the caller had exported, so no amount of tuning from the outside could reach
# JAX. Preallocation off is the right default on a shared workstation, but it is
# also what fragments the BFC pool on a busy GPU -- a large contiguous allocation
# then fails with free memory still on the card. Export
# XLA_PYTHON_CLIENT_PREALLOCATE=true (optionally with
# XLA_PYTHON_CLIENT_MEM_FRACTION) to get the single up-front arena back.
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
# Appended rather than assigned, so exported XLA_FLAGS survive.
os.environ['XLA_FLAGS'] = (
    os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_enable_triton_gemm=false'
).strip()

import argparse
import pickle
from functools import partial

import cloudpickle
import jax
import jax.numpy as jnp
import lz4.frame
import optax
from tqdm import trange
from reinforced_lib.agents.deep.ddqn import DDQN
from reinforced_lib.agents.deep.expected_sarsa import ExpectedSarsa

from ltc.agents import Forester, QNetwork, SRJaxAgent
from ltc.baselines import (
    ALOHAQTF, DCF, DLMANetwork, DOS, EBALOHA, FWALOHA, Idle_sense, QALOHA, StatelessQLearning, TDMA,
    dlma_reward, stateless_q_reward
)
from ltc.sim import (
    InitialStateConf, aggregate_loc, apply_empty_buffer_constraint, apply_lbt_constraint, cox_traffic,
    get_successful_station_id, hidden_station_observation, normalize_obs, process_output, simulate,
    transmission_outcome
)
from ltc.sim.constants import INITIAL_CAPACITY, TRAFFIC_LEVELS, Actions, Features
from ltc.sim.features import select_features
from ltc.utils.history import build_history_filename, ensure_clean_git_worktree, get_short_commit_hash
from ltc.utils.scan_states import Carry, Output
from ltc.utils.plots import plot_all, plot_first



def _sr_eq(args):
    """--sr_eq, else the complexity cap ltc.symbolic.sr_select replayed its way to, else None.

    None hands the choice back to PySR's own model_selection. That is what
    sr_select itself runs with an explicit --sr_eq to avoid, so the sidecar it is
    about to write can never feed back into the replays that produce it.
    """
    if args.sr_eq is not None:
        return args.sr_eq

    sidecar = f"{args.sr_pkl.removesuffix('.pkl')}.eq.json"

    if not os.path.exists(sidecar):
        return None

    import json

    with open(sidecar) as f:
        cap = int(json.load(f)['index'])

    print(f'SR complexity cap {cap} selected by ltc.symbolic.sr_select ({sidecar})')
    return cap


def nominal_rho(traffic_type, rho=None):
    """Offered load fed to SR models that take rho; saturated gets 2.0, above every finite level."""
    if traffic_type == 'custom' and rho is not None:
        return rho
    if traffic_type == 'saturated':
        return 2.0
    if traffic_type in TRAFFIC_LEVELS:
        return TRAFFIC_LEVELS[traffic_type]
    raise ValueError(f'The SR model takes rho, but {traffic_type} traffic has no nominal load; use --traffic_type custom --rho.')


def init_agents(agent, key, n, node_ids=None, force_idle_on_empty_buffer=False):
    keys = jax.random.split(key, n)
    states = jax.vmap(agent.init)(keys) if node_ids is None else jax.vmap(agent.init)(keys, node_ids[:n])
    step = replay_agent_step if hasattr(states, 'replay_buffer') else agent_step
    step_fn = jax.vmap(partial(step, agent, force_idle_on_empty_buffer=force_idle_on_empty_buffer))
    return states, step_fn


def is_idle(active, terminal, buffer_state, force_idle_on_empty_buffer):
    idle = jnp.logical_or(~active, terminal)
    if force_idle_on_empty_buffer:
        idle = jnp.logical_or(idle, buffer_state == 0)
    return idle


def replay_agent_step(agent, state, key, obs, action, reward, terminal, active, 
                      aux, buffer_state, force_idle_on_empty_buffer=False):
    update_key, sample_key = jax.random.split(key)
    idle = is_idle(active, terminal, buffer_state, force_idle_on_empty_buffer)
    keep = lambda new, old: jnp.where(idle, old, new)
    buffer = state.replay_buffer
    row = lambda x: x[buffer.ptr]

    new_state = agent.update(
        state.replace(prev_env_state=keep(state.prev_env_state, row(buffer.states))), update_key,
        keep(obs, row(buffer.next_states)), keep(action, row(buffer.actions)[0]),
        keep(reward, row(buffer.rewards)[0]), keep(terminal, row(buffer.terminals)[0]),
    )
    new_action = jnp.squeeze(agent.sample(new_state, sample_key, obs))

    new_buffer = new_state.replay_buffer.replace(
        size=keep(new_state.replay_buffer.size, buffer.size),
        ptr=keep(new_state.replay_buffer.ptr, buffer.ptr),
    )
    state = jax.tree.map(keep, new_state.replace(replay_buffer=None), state.replace(replay_buffer=None))
    return state.replace(replay_buffer=new_buffer), keep(new_action, Actions.IDLE.value)


def agent_step(agent, state, key, obs, action, reward, terminal, active, aux, buffer_state,
               force_idle_on_empty_buffer=False):
    update_key, sample_key = jax.random.split(key)
    uses_aux = getattr(agent, 'USES_AUX', False)

    def power_on(state, update_key, sample_key, obs, action, reward, terminal, aux):
        extra = aux if uses_aux else ()
        state = agent.update(state, update_key, obs, action, reward, terminal, *extra)
        action = jnp.squeeze(agent.sample(state, sample_key, obs))
        return state, action

    def power_off(state, update_key, sample_key, obs, action, reward, terminal, aux):
        return state, Actions.IDLE.value

    return jax.lax.cond(
        is_idle(active, terminal, buffer_state, force_idle_on_empty_buffer), power_off, power_on,
        state, update_key, sample_key, obs, action, reward, terminal, aux
    )


def init_traffic(traffic, key, n):
    keys = jax.random.split(key, n)
    states = jax.vmap(traffic.init)(keys)
    step_fn = jax.vmap(traffic.sample)
    return states, step_fn


def schedule_active_stations(
    active,
    step,
    *,
    one_shot_step=None,
    one_shot_target=None,
    station_change_interval=None,
    station_change_delta=0,
    station_change_start_step=0,
    station_change_stop_step=None,
    station_change_target=None,
):
    n = active.shape[0]
    next_active = active

    if one_shot_step is not None and one_shot_target is not None:
        target = jnp.asarray(one_shot_target, dtype=jnp.int32)
        one_shot_active = jnp.arange(n) < target
        next_active = jnp.where(step == one_shot_step, one_shot_active, next_active)

    if station_change_interval is not None and station_change_delta != 0:
        should_change = step >= station_change_start_step
        if station_change_stop_step is not None:
            should_change = jnp.logical_and(should_change, step <= station_change_stop_step)
        should_change = jnp.logical_and(
            should_change, (step - station_change_start_step) % station_change_interval == 0
        )

        current_count = jnp.sum(next_active.astype(jnp.int32))
        updated_count = jnp.clip(current_count + station_change_delta, 0, n)
        if station_change_target is not None:
            target = jnp.asarray(station_change_target, dtype=jnp.int32)
            updated_count = jnp.where(
                station_change_delta > 0,
                jnp.minimum(updated_count, target),
                jnp.maximum(updated_count, target),
            )

        changed_active = jnp.arange(n) < updated_count
        next_active = jnp.where(should_change, changed_active, next_active)

    return next_active


def rl_step(
    drl_step, legacy_step, traffic_step, n, n_drl, phy_error_prob, n_bins=50,
    one_shot_step=None, one_shot_target=None, station_change_interval=None, station_change_delta=0,
    station_change_start_step=0, station_change_stop_step=None, station_change_target=None, noise_dims=0, zero_obs=False,
    use_raw_obs=False, compute_hist=True, perfect_channel_obs=False, lbt=False, force_cs_on_empty_buffer=False,
    visibility_matrix=None, reward_fn=None, extras=(), n_random_interval=0, rho=0.0, rho_fixed=False,
    rho_random_interval=0, rho_noise=0.0, extras_seed=0, traffic_step_final=None, rho_switch_step=0, rho_final=0.0,
):
    def rl_step_coroutine(c, step):
        active = schedule_active_stations(
            c.active,
            step,
            one_shot_step=one_shot_step,
            one_shot_target=one_shot_target,
            station_change_interval=station_change_interval,
            station_change_delta=station_change_delta,
            station_change_start_step=station_change_start_step,
            station_change_stop_step=station_change_stop_step,
            station_change_target=station_change_target,
        )

        key, drl_keys, legacy_keys, traffic_key, reward_key, sim_key, noise_key = jax.random.split(c.key, 7)
        drl_keys = jax.random.split(drl_keys, n_drl)
        legacy_keys = jax.random.split(legacy_keys, n - n_drl)
        traffic_keys = jax.random.split(traffic_key, n)

        obs_norm = normalize_obs(c.obs)
        # Distilled policies were fitted on the raw observation, so they get it whatever --noise_dims is.
        if use_raw_obs:
            obs_drl = c.obs[:n_drl].astype(jnp.float32)
        elif noise_dims > 0:
            noise = jax.random.normal(noise_key, (n_drl, obs_norm.shape[1], noise_dims))
            obs_drl = noise if zero_obs else jnp.concatenate([obs_norm[:n_drl], noise], axis=-1)
        else:
            obs_drl = obs_norm[:n_drl]
        if extras:
            seen = []
            for name in extras:
                if name == 'n_stations':
                    value = jnp.sum(active)
                    if n_random_interval:
                        block_key = jax.random.fold_in(jax.random.key(extras_seed), step // n_random_interval)
                        value = jax.random.randint(block_key, (), 5, 41)
                else:
                    # Offered load of the active stations; saturated keeps its fixed tag.
                    value = jnp.where(step >= rho_switch_step, rho_final, rho) if rho_switch_step else rho
                    value = value if rho_fixed else value * jnp.sum(active) / n
                    if rho_random_interval or rho_noise:
                        interval = rho_random_interval or 1000
                        block_key = jax.random.fold_in(jax.random.fold_in(jax.random.key(extras_seed), 1), step // interval)
                        if rho_random_interval:
                            value = jax.random.uniform(block_key, (), minval=0.1, maxval=2.0)
                        else:
                            value = value * jnp.exp(rho_noise * jax.random.normal(block_key))
                seen.append(jnp.full((n_drl, 1), value, jnp.float32))
            # Flat rows: the window's features as the SR CSV orders them, then the extras.
            obs_drl = jnp.concatenate([select_features(obs_drl, tuple(Features)).reshape(n_drl, -1), *seen], axis=1)
        # Simulator verdicts on the previous slot, handed to agents that ask for them so they
        # never have to infer the outcome from the sign of their reward.
        aux = (
            jnp.full(n, get_successful_station_id(c.actions, c.channel_state)),
            transmission_outcome(c.actions, c.channel_state),
        )
        drl_states, drl_actions = yield drl_step(
            c.drl_states, drl_keys, obs_drl, c.actions[:n_drl], c.rewards[:n_drl], c.terminals[:n_drl], active[:n_drl],
            jax.tree.map(lambda x: x[:n_drl], aux), c.buffer_states[:n_drl]
        )
        legacy_states, legacy_actions = legacy_step(
            c.legacy_states, legacy_keys, obs_norm[n_drl:], c.actions[n_drl:], c.rewards[n_drl:], c.terminals[n_drl:], active[n_drl:],
            jax.tree.map(lambda x: x[n_drl:], aux), c.buffer_states[n_drl:]
        )
        actions = jnp.concatenate([drl_actions, legacy_actions])
        if lbt:
            actions = apply_lbt_constraint(actions, c.actions, c.obs)
        if force_cs_on_empty_buffer:
            actions = apply_empty_buffer_constraint(actions, c.buffer_states)

        if traffic_step_final is None:
            traffic_states, new_frames = traffic_step(c.traffic_states, traffic_keys)
        else:
            traffic_states, new_frames = jax.lax.cond(
                step >= rho_switch_step, traffic_step_final, traffic_step, c.traffic_states, traffic_keys)
        buffer_states, channel_state, phy_error = simulate(c.buffer_states, new_frames, actions, sim_key, error_probability=phy_error_prob)
        observed_channel_states = hidden_station_observation(visibility_matrix, channel_state, actions)

        obs, rewards, powers = process_output(
            c.buffer_states, buffer_states, c.power_states, channel_state, c.obs, actions, c.terminals, reward_key,
            observed_channel_states=observed_channel_states, perfect_channel_obs=perfect_channel_obs,
            reward_fn=reward_fn
        )
        terminals = jnp.logical_or(c.terminals, powers < 0)

        if n_drl > 0 and compute_hist:
            params = c.drl_states.params['model'] if 'model' in c.drl_states.params else c.drl_states.params
            flat_params, _ = jax.tree.flatten(params)
            flat_params = jax.tree.map(lambda x: x.reshape(n_drl, -1), flat_params)
            flat_params = jnp.hstack(flat_params)
            hist, bin_edges = jax.vmap(jnp.histogram, in_axes=(0, None))(flat_params, n_bins)
        else:
            hist, bin_edges = None, None

        c = Carry(
            drl_states, legacy_states, traffic_states, buffer_states, powers,
            channel_state, key, obs, actions, rewards, terminals, active
        )
        o = Output(
            legacy_states, obs, actions, rewards, terminals, buffer_states, powers,
            (new_frames > 0).astype(int), channel_state, active, hist, bin_edges, phy_error
        )
        yield c, o

    def rl_step_fn(*args, **kwargs):
        gen = rl_step_coroutine(*args, **kwargs)
        intercepted = next(gen)
        return gen.send(intercepted)

    def pre_rl_fn(*args, **kwargs):
        gen = rl_step_coroutine(*args, **kwargs)
        intercepted = next(gen)
        return intercepted

    def post_rl_fn(intermediate, *args, **kwargs):
        gen = rl_step_coroutine(*args, **kwargs)
        # Unused computations will be DCE-ed
        _ = next(gen)
        return gen.send(intermediate)

    return rl_step_fn, pre_rl_fn, post_rl_fn


class _ConfigParser(argparse.ArgumentParser):
    """@file arguments, one flag per line with '#' comments.

    argparse otherwise takes a whole line as a single argument, so '--n 10' would
    arrive unsplit.
    """

    def convert_arg_line_to_args(self, line):
        return line.split('#', 1)[0].split()


def setup_args():
    parser = _ConfigParser(description="Run the RL network simulation with configurable parameters.", fromfile_prefix_chars='@')
    parser.add_argument('--n', type=int, default=10, help='Initial number of agents in the simulation.')
    parser.add_argument('--n_drl', type=int, help='Number of stations running the learning agent. Defaults to all of them.')
    parser.add_argument('--n_final', type=int, help='Final number of agents in the simulation.')
    parser.add_argument('--n_epochs', type=int, default=30, help='Number of training epochs to run.')
    parser.add_argument('--n_steps', type=int, default=1000, help='Number of steps per epoch.')
    parser.add_argument('--window_size', type=int, default=20, help='Size of the observation window for each agent.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    parser.add_argument('--save_plots', action='store_true', default=False, help='Whether to save the generated plots.')
    parser.add_argument('--loc', type=float, default=5.0, help='loc traffic generator parameter.')
    parser.add_argument('--scale', type=float, default=0.0, help='scale traffic generator parameter')
    parser.add_argument('--f3dB', type=float, default=1.0, help='f3dB traffic generator parameter')
    parser.add_argument('--station_change_interval', type=int, help='Apply periodic station-count changes every N global steps.')
    parser.add_argument('--station_change_delta', type=int, default=0, help='Stations to add/remove per interval tick. Negative values remove stations.')
    parser.add_argument('--station_change_start_step', type=int, help='Global step when periodic station changes start. Defaults to interval.')
    parser.add_argument('--station_change_stop_step', type=int, help='Global step when periodic station changes stop.')
    parser.add_argument('--traffic_type', type=str, default='saturated', choices=['constant', 'saturated', 'bursty', 'custom', *TRAFFIC_LEVELS],help="Traffic model to use: 'constant', 'saturated', 'bursty', 'custom', or a level ('low', 'mid') whose aggregate offered load, the summed per-slot probability of a new frame, is 0.1 or 0.3 for the run's number of stations.")
    parser.add_argument('--legacy_type', type=str, default='dcf', choices=['dcf', 'q-aloha', 'eb-aloha', 'fw-aloha', 'tdma', 'idle-sense', 'dos'], help="Agent run by the stations not covered by --n_drl.")
    parser.add_argument('--agent_type', type=str, default='ddqn', choices=['ddqn', 'expected-sarsa', 'sr-jax', 'forester', 'aloha-qtf', 'dlma', 'stateless-q'], help='Agent run by the stations covered by --n_drl.')
    parser.add_argument('--n_slots', type=int, default=5, help='Frame length in slots (used by --agent_type stateless-q).')
    parser.add_argument('--tdma_slots', type=int, default=10, help='TDMA frame length in slots (used by --legacy_type tdma).')
    parser.add_argument('--tdma_assigned', type=int, default=5, help='Slots per TDMA station. The default pairs with --tdma_slots 10 for the DLMA benchmark; lower it when several TDMA stations share the channel.')
    parser.add_argument('--eb_aloha_window_size', type=int, default=8, help='EB-ALOHA minimum contention window.')
    parser.add_argument('--eb_aloha_max_backoff', type=int, default=4, help='EB-ALOHA maximum backoff exponent.')
    parser.add_argument('--idle_sense_eps', type=float, default=0.001, help='Idle Sense AIMD additive increase on the attempt probability.')
    parser.add_argument('--idle_sense_inv_alpha', type=float, default=1.2, help='Idle Sense AIMD multiplicative factor, the paper\'s 1/alpha. CW is multiplied by it below the idle-slot target.')
    parser.add_argument('--idle_sense_update_interval', type=int, default=50, help='Transmissions Idle Sense averages before adjusting CW (the paper\'s maxtrans).')
    parser.add_argument('--sr_pkl', type=str, help='Path to the fitted symbolic regression model (required by --agent_type sr-jax).')
    parser.add_argument('--forest_pkl', type=str, help='Path to the fitted random forest, as saved by ltc.symbolic.forest_split (required by --agent_type forester).')
    parser.add_argument('--stochastic_policy', action=argparse.BooleanOptionalAction, default=True, help='Sample the action from the distilled policy instead of taking its argmax (--agent_type sr-jax and forester).')
    parser.add_argument('--policy_temperature', type=float, default=1.0, help='Temperature of --stochastic_policy. Below 1.0 sharpens towards the argmax, above 1.0 flattens towards uniform.')
    parser.add_argument('--sr_eq', type=int, help='Complexity cap of the SR equations: each output uses its best front equation of at most this complexity. Defaults to the cap ltc.symbolic.sr_select recorded in <sr_pkl without .pkl>.eq.json, else PySR\'s own pick. PySR ranks the front by fit, which does not predict whether the decoded expression is a working policy.')
    parser.add_argument('--n_random_interval', type=int, default=0, help='SR: feed a uniform random N in [5, 40], redrawn every this many steps, instead of the true active count.')
    parser.add_argument('--rho', type=float, help='Custom traffic: aggregate offered load; sets loc via aggregate_loc (overrides --loc).')
    parser.add_argument('--rho_final', type=float, help='Custom traffic: switch the offered load to this rho at half of the run.')
    parser.add_argument('--f3dB_final', type=float, help='With --rho_final: f3dB of the traffic after the switch (default: --f3dB).')
    parser.add_argument('--scale_final', type=float, help='With --rho_final: scale of the traffic after the switch (default: --scale).')
    parser.add_argument('--rho_random_interval', type=int, default=0, help='SR: feed a uniform random rho in [0.1, 2.0], redrawn every this many steps, instead of the true load.')
    parser.add_argument('--rho_noise', type=float, default=0.0, help='SR: multiply the fed rho by lognormal(0, this), redrawn every 1000 steps.')
    parser.add_argument('--skip_git_check', action='store_true', default=False, help='Skip clean git worktree check.')
    parser.add_argument('--replay_buffer_size', type=int, default=30000, help='Experience replay buffer of --agent_type ddqn, per agent. The buffer is allocated whole at init and vmapped over the stations, which makes it the largest single allocation of a training run: two [n, size, window_size, n_features] float32 arrays, 141 MiB at n=10 and 706 MiB at n=50 with the default. Lower it when the GPU runs out of memory at init -- it changes what the agent learns, so try the allocator first (export XLA_PYTHON_CLIENT_PREALLOCATE=true).')
    parser.add_argument('--weight_hist', action='store_true', default=False, help='Record the per-step network weight histogram. Costs ~2 GB of history at n=50 over 100k steps.')
    parser.add_argument('--phy_error_prob', type=float, default=0.0, help='Probability of error in phy channel.')
    parser.add_argument('--noise_dims', type=int, default=2, help='Gaussian noise dimensions appended to the observation.')
    parser.add_argument('--zero_obs', action='store_true', default=False, help='Replace real observations with pure noise (discard real obs).')
    parser.add_argument('--perfect_channel_obs', action='store_true', default=False, help='Let every station observe the true channel state, not only when it senses.')
    parser.add_argument('--stations_density', type=float, default=1.0, help='Probability that a station hears any given other station. 1.0 means every station is visible to every other.')
    parser.add_argument('--lbt', action='store_true', default=False, help='Enforce listen-before-talk: transmit only after sensing an idle channel.')
    parser.add_argument('--force_cs_on_empty_buffer', action='store_true', default=False, help='Suppress transmissions from stations with an empty buffer.')
    parser.add_argument('--force_idle_on_empty_buffer', action='store_true', default=False, help='Hold a station idle, and freeze its agent, while its buffer is empty. Implied by --agent_type dlma, which is how its source simulator behaved.')
    args = parser.parse_args()

    # Zero temperature divides by zero in both categorical samplers, and a negative
    # one favours the least likely action.
    if args.policy_temperature <= 0:
        parser.error('--policy_temperature must be positive.')
    return args


if __name__ == '__main__':
    args = setup_args()
    if not args.skip_git_check:
        ensure_clean_git_worktree()
    commit_hash = get_short_commit_hash()

    n_init = args.n
    has_n_final = args.n_final is not None
    n_final = args.n_final if has_n_final else n_init
    n = max(n_init, n_final)
    n_epochs = args.n_epochs
    n_steps = args.n_steps
    total_steps = n_epochs * n_steps
    window_size = args.window_size
    noise_dims = args.noise_dims
    zero_obs = args.zero_obs
    seed = args.seed
    traffic_type = args.traffic_type
    agent_type = args.agent_type
    legacy_type = args.legacy_type
    n_drl = args.n_drl if args.n_drl is not None else n
    phy_error_prob = args.phy_error_prob

    if not 0 <= n_drl <= n:
        raise ValueError(f'--n_drl must be between 0 and {n}.')

    loc = args.loc
    scale = args.scale
    f3dB = args.f3dB
    station_change_interval = args.station_change_interval
    station_change_delta = args.station_change_delta
    station_change_start_step = args.station_change_start_step
    station_change_stop_step = args.station_change_stop_step

    if station_change_interval is not None and station_change_interval <= 0:
        raise ValueError('--station_change_interval must be positive.')
    if station_change_interval is None:
        if station_change_start_step is not None or station_change_stop_step is not None:
            raise ValueError('--station_change_start_step/--station_change_stop_step require --station_change_interval.')
    else:
        if station_change_delta == 0:
            raise ValueError('--station_change_delta must be non-zero when --station_change_interval is used.')
        if station_change_start_step is None:
            station_change_start_step = station_change_interval

    one_shot_step = None
    one_shot_target = None
    station_change_target = n_final if has_n_final else None
    if station_change_interval is None and n_final != n_init:
        one_shot_step = total_steps // 2
        one_shot_target = n_final

    key = jax.random.key(seed)
    num_actions = 2
    actions = jnp.zeros(n, dtype=int)
    buffer_states = jnp.zeros(n, dtype=int)
    power_states = jnp.full(n, INITIAL_CAPACITY, dtype=int)
    channel_state = 0
    obs = jnp.zeros((n, window_size, len(Features)), dtype=int)
    rewards = jnp.zeros(n)
    terminals = jnp.full(n, False, dtype=bool)
    active = jnp.ones(n, dtype=bool).at[n_init:].set(False)

    key, visibility_key = jax.random.split(key)
    visibility_matrix = jnp.triu(jax.random.bernoulli(visibility_key, args.stations_density, (n, n)).astype(int), 1)
    visibility_matrix = visibility_matrix + visibility_matrix.T
    visibility_matrix = visibility_matrix.at[jnp.diag_indices(n)].set(1)

    warmup_steps = int(0.02 * total_steps)
    decay_end_steps = int(0.75 * total_steps)
    peak_lr = 5e-5
    lr_schedule = optax.join_schedules([
        optax.linear_schedule(0.0, peak_lr, warmup_steps),
        optax.cosine_decay_schedule(peak_lr, decay_steps=decay_end_steps - warmup_steps, alpha=0.01),
        optax.constant_schedule(peak_lr * 0.01),
    ], boundaries=[warmup_steps, decay_end_steps])
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(lr_schedule),
    )

    use_raw_obs = agent_type in ('sr-jax', 'forester')
    compute_hist = agent_type in ('ddqn', 'expected-sarsa') and args.weight_hist
    node_ids = None
    reward_fn = {'dlma': dlma_reward, 'stateless-q': stateless_q_reward}.get(agent_type)
    force_idle_on_empty_buffer = args.force_idle_on_empty_buffer or agent_type == 'dlma'

    if zero_obs and noise_dims > 0:
        obs_space_shape = (window_size, noise_dims)
    elif noise_dims > 0:
        obs_space_shape = (window_size, len(Features) + noise_dims)
    else:
        obs_space_shape = (window_size, len(Features))

    if agent_type == 'ddqn':
        drl = DDQN(
            q_network=QNetwork(num_actions, dim=64, num_layers=2),
            obs_space_shape=obs_space_shape,
            act_space_size=num_actions,
            optimizer=optimizer,
            experience_replay_buffer_size=args.replay_buffer_size,
            experience_replay_batch_size=128,
            experience_replay_steps=5,
            discount=0.95,
            epsilon=1.0,
            epsilon_decay=0.9997,
            epsilon_min=0.0,
            tau=0.01
        )
    elif agent_type == 'expected-sarsa':
        drl = ExpectedSarsa(
            q_network=QNetwork(num_actions, dim=64, num_layers=2),
            obs_space_shape=obs_space_shape,
            act_space_size=num_actions,
            optimizer=optimizer,
            experience_replay_buffer_size=512,
            experience_replay_batch_size=128,
            experience_replay_steps=5,
            discount=0.95,
            tau=0.1
        )
    elif agent_type == 'sr-jax':
        if args.sr_pkl is None:
            raise ValueError('--sr_pkl is required when --agent_type is sr-jax.')
        with open(args.sr_pkl, 'rb') as f:
            sr_model = pickle.load(f)
        # Write the resolved cap back, so the history records the equations that
        # actually ran instead of the 'best' placeholder.
        args.sr_eq = _sr_eq(args)
        drl = SRJaxAgent(
            sr_model, complexity_cap=args.sr_eq, n_actions=num_actions,
            n_features=window_size * len(Features),
            stochastic=args.stochastic_policy, temperature=args.policy_temperature,
        )
    elif agent_type == 'forester':
        if args.forest_pkl is None:
            raise ValueError('--forest_pkl is required when --agent_type is forester.')
        import joblib  # ships with scikit-learn, part of the optional symbolic extra
        forest = joblib.load(args.forest_pkl)
        drl = Forester(
            forest, n_actions=num_actions,
            stochastic=args.stochastic_policy, temperature=args.policy_temperature,
        )

    elif agent_type == 'aloha-qtf':
        drl = ALOHAQTF()
        node_ids = jnp.arange(n, dtype=jnp.int32)
    elif agent_type == 'dlma':
        drl = DDQN(
            q_network=DLMANetwork(num_actions),
            obs_space_shape=(window_size, len(Features)),
            act_space_size=num_actions,
            optimizer=optax.rmsprop(1e-2),
            experience_replay_buffer_size=500,
            experience_replay_batch_size=32,
            experience_replay_steps=1,
            discount=0.9,
            epsilon=0.1,
            epsilon_decay=0.9999,
            epsilon_min=0.005,
            tau=0.02
        )
    elif agent_type == 'stateless-q':
        drl = StatelessQLearning(n_slots=args.n_slots)
    else:
        raise ValueError(f'Unknown agent type: {agent_type}')

    key, init_key = jax.random.split(key)
    drl_states, drl_step = init_agents(drl, init_key, n_drl, node_ids, force_idle_on_empty_buffer)

    if legacy_type == 'dcf':
        legacy = DCF()
    elif legacy_type == 'q-aloha':
        legacy = QALOHA(q=0.5)
    elif legacy_type == 'eb-aloha':
        legacy = EBALOHA(window_size=args.eb_aloha_window_size, max_backoff=args.eb_aloha_max_backoff)
    elif legacy_type == 'fw-aloha':
        legacy = FWALOHA(window_size=4)
    elif legacy_type == 'tdma':
        legacy = TDMA(state_size=args.tdma_slots, assigned_slots=args.tdma_assigned)
    elif legacy_type == 'idle-sense':
        legacy = Idle_sense(
            eps=args.idle_sense_eps,
            inv_alpha=args.idle_sense_inv_alpha,
            update_interval=args.idle_sense_update_interval,
        )
    elif legacy_type == 'dos':
        legacy = DOS()
    else:
        raise ValueError(f'Unknown legacy type: {legacy_type}')

    key, init_key = jax.random.split(key)
    legacy_states, legacy_step = init_agents(legacy, init_key, n - n_drl, force_idle_on_empty_buffer=force_idle_on_empty_buffer)

    key, init_key = jax.random.split(key)

    if traffic_type == 'constant':
        traffic = cox_traffic(f3dB=1.0, loc=-1.0, scale=0.0, initial_state=InitialStateConf.ZERO)
    elif traffic_type == 'saturated':
        traffic = cox_traffic(f3dB=1.0, loc=5.0, scale=0.0, initial_state=InitialStateConf.ZERO)
    elif traffic_type == 'bursty':
        traffic = cox_traffic(f3dB=0.1, loc=-5.0, scale=5.0, initial_state=InitialStateConf.ZERO)
    elif traffic_type == 'custom':
        if args.rho is not None:
            loc = args.loc = aggregate_loc(args.rho, n, scale, f3dB)
        traffic = cox_traffic(f3dB=f3dB, loc=loc, scale=scale, initial_state=InitialStateConf.ZERO)
    elif traffic_type in TRAFFIC_LEVELS:
        args.loc = aggregate_loc(TRAFFIC_LEVELS[traffic_type], n)
        traffic = cox_traffic(f3dB=1.0, loc=args.loc, scale=0.0, initial_state=InitialStateConf.ZERO)
    else:
        raise ValueError(f'Unknown traffic type: {traffic_type}')

    traffic_states, traffic_step = init_traffic(traffic, init_key, n)
    traffic_step_final, rho_switch_step = None, 0
    if args.rho_final is not None:
        if traffic_type != 'custom' or args.rho is None:
            raise ValueError('--rho_final needs --traffic_type custom and --rho.')
        # Both are order-1 filters, so they share the state shape and the switch keeps the current state.
        f3dB_final = f3dB if args.f3dB_final is None else args.f3dB_final
        scale_final = scale if args.scale_final is None else args.scale_final
        traffic_step_final = jax.vmap(cox_traffic(
            f3dB=f3dB_final, loc=aggregate_loc(args.rho_final, n, scale_final, f3dB_final), scale=scale_final,
            initial_state=InitialStateConf.ZERO).sample)
        rho_switch_step = total_steps // 2

    extras = drl.extras if agent_type == 'sr-jax' else ()
    rl_step_fn, _, _ = rl_step(
        drl_step,
        legacy_step,
        traffic_step,
        n,
        n_drl,
        phy_error_prob,
        one_shot_step=one_shot_step,
        one_shot_target=one_shot_target,
        station_change_interval=station_change_interval,
        station_change_delta=station_change_delta,
        station_change_start_step=station_change_start_step,
        station_change_stop_step=station_change_stop_step,
        station_change_target=station_change_target,
        noise_dims=noise_dims,
        zero_obs=zero_obs,
        use_raw_obs=use_raw_obs,
        compute_hist=compute_hist,
        perfect_channel_obs=args.perfect_channel_obs,
        lbt=args.lbt,
        force_cs_on_empty_buffer=args.force_cs_on_empty_buffer,
        visibility_matrix=visibility_matrix,
        reward_fn=reward_fn,
        extras=extras,
        n_random_interval=args.n_random_interval,
        rho=nominal_rho(traffic_type, args.rho) if 'rho' in extras else 0.0,
        rho_fixed=traffic_type == 'saturated',
        rho_random_interval=args.rho_random_interval,
        rho_noise=args.rho_noise,
        extras_seed=seed,
        traffic_step_final=traffic_step_final,
        rho_switch_step=rho_switch_step,
        rho_final=args.rho_final or 0.0,
    )
    run_epoch = jax.jit(partial(jax.lax.scan, rl_step_fn), donate_argnums=0)
    carry = Carry(
        drl_states, legacy_states, traffic_states, buffer_states, power_states,
        channel_state, key, obs, actions, rewards, terminals, active
    )
    all_outputs = []

    for epoch in trange(n_epochs):
        global_steps = jnp.arange(epoch * n_steps, (epoch + 1) * n_steps, dtype=jnp.int32)
        carry, output = run_epoch(carry, global_steps)
        all_outputs.append(jax.device_put(output, jax.devices('cpu')[0]))

    all_outputs = jax.tree.map(lambda *x: jnp.stack(x), *all_outputs)
    filename = build_history_filename(n_init, n_final, seed, commit_hash)

    if hasattr(drl_states, 'replay_buffer'):
        drl_states = carry.drl_states.replace(replay_buffer=None)
    else:
        drl_states = carry.drl_states

    with lz4.frame.open(filename, 'wb') as f:
        cloudpickle.dump((drl_states, all_outputs, vars(args)), f)

    if args.save_plots:
        plot_all(filename)
