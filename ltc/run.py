import os
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_FLAGS'] = '--xla_gpu_enable_triton_gemm=false'
os.environ['JAX_ENABLE_X64'] = 'true'

import argparse
import json
import pickle
from dataclasses import dataclass, replace
from functools import partial

import cloudpickle
import jax
import jax.numpy as jnp
import numpy as np
import lz4.frame
import optax
from tqdm import trange

from ltc.agents import AsymmetricExplorationDDQN, DCF, Forester, QNetwork, SRJaxAgent, time_uniform_prior
from ltc.sim import InitialStateConf, aggregate_loc, cox_traffic, normalize_obs, process_output, simulate, channel_state_selector, hidden_station_observation
from ltc.sim.constants import *
from ltc.utils.history import build_history_filename, ensure_clean_git_worktree, get_short_commit_hash
from ltc.utils.structs import *


def _sr_eq(args):
    if args.sr_eq is not None:
        return args.sr_eq
    sidecar = f"{args.sr_pkl.removesuffix('.pkl')}.eq.json"
    if not os.path.exists(sidecar):
        return None
    with open(sidecar) as f:
        cap = int(json.load(f)['index'])
    print(f'SR complexity cap {cap} selected by ltc.symbolic.sr_select ({sidecar})')
    return cap


@dataclass(frozen=True)
class StationScheduleConfig:
    one_shot_step: int | None = None
    one_shot_target: int | None = None
    station_change_interval: int | None = None
    station_change_delta: int = 0
    station_change_start_step: int = 0
    station_change_stop_step: int | None = None
    station_change_target: int | None = None


@dataclass(frozen=True)
class RLStepConfig:
    n_bins: int = 50
    schedule: StationScheduleConfig = StationScheduleConfig()
    obs_enable_cs_tx_same_type: bool = False
    obs_enable_tx_collision_other: bool = False
    action_space_variant: str = 'txcs_duration_set'
    max_duration: int = 5
    legacy_tx_duration: int = 5
    tx_slots: int = TX_SLOTS
    phy_error_prob: float = 0.0
    extras: tuple = ()
    n_random_interval: int = 0
    n_random_seed: int = 0
    rho: float = 0.0
    rho_fixed: bool = False
    rho_random_interval: int = 0
    rho_noise: float = 0.0
    rho_final: float = 0.0
    rho_switch_step: int = 0


def init_agents(agent, key, n, post_init=lambda state: state):
    keys = jax.random.split(key, n)
    return jax.jit(jax.vmap(lambda k: post_init(agent.init(k))))(keys)


def float32_buffers(state):
    return state.replace(
        prev_env_state=state.prev_env_state.astype(jnp.float32),
        replay_buffer=state.replay_buffer.replace(
            states=state.replay_buffer.states.astype(jnp.float32),
            next_states=state.replay_buffer.next_states.astype(jnp.float32),
        ),
    )


def agent_step(agent, state, key, obs, action, reward, terminal, active):
    update_key, sample_key = jax.random.split(key)

    def power_on(state, update_key, sample_key, obs, action, reward, terminal):
        state = agent.update(state, update_key, obs, action, reward, terminal)
        action = agent.sample(state, sample_key, obs)
        return state, action

    def power_off(state, update_key, sample_key, obs, action, reward, terminal):
        return state, Actions.IDLE.value

    return jax.lax.cond(
        jnp.logical_or(~active, terminal), power_off, power_on,
        state, update_key, sample_key, obs, action, reward, terminal
    )


def ddqn_step(agent, state, key, obs, action, reward, terminal, active):
    # agent_step without the cond, which under vmap becomes a select copying every replay buffer on every
    # step. Inactive stations re-append the transition at the buffer pointer, so their buffer is unchanged.
    
    update_key, sample_key = jax.random.split(key)
    off = jnp.logical_or(~active, terminal)
    buffer = state.replay_buffer
    keep = lambda new, old: jnp.where(off, old, new)
    row = lambda x: x[buffer.ptr]

    new_state = agent.update(
        state.replace(prev_env_state=keep(state.prev_env_state, row(buffer.states))), update_key,
        keep(obs, row(buffer.next_states)), keep(action, row(buffer.actions)[0]),
        keep(reward, row(buffer.rewards)[0]), keep(False, row(buffer.terminals)[0]),
    )
    new_action = agent.sample(new_state, sample_key, obs)

    new_buffer = new_state.replay_buffer.replace(
        size=keep(new_state.replay_buffer.size, buffer.size),
        ptr=keep(new_state.replay_buffer.ptr, buffer.ptr),
    )
    state = jax.tree.map(keep, new_state.replace(replay_buffer=None), state.replace(replay_buffer=None))
    return state.replace(replay_buffer=new_buffer), keep(new_action, Actions.IDLE.value)


def init_traffic(traffic, key, n):
    keys = jax.random.split(key, n)
    return jax.vmap(traffic.init)(keys)


def schedule_active_stations(active, step, schedule):
    n = active.shape[0]
    next_active = active

    if schedule.one_shot_step is not None and schedule.one_shot_target is not None:
        target = jnp.asarray(schedule.one_shot_target, dtype=jnp.int32)
        one_shot_active = jnp.arange(n) < target
        next_active = jnp.where(step == schedule.one_shot_step, one_shot_active, next_active)

    if schedule.station_change_interval is not None and schedule.station_change_delta != 0:
        should_change = step >= schedule.station_change_start_step
        if schedule.station_change_stop_step is not None:
            should_change = jnp.logical_and(should_change, step <= schedule.station_change_stop_step)
        should_change = jnp.logical_and(
            should_change,
            (step - schedule.station_change_start_step) % schedule.station_change_interval == 0,
        )

        current_count = jnp.sum(next_active.astype(jnp.int32))
        updated_count = jnp.clip(current_count + schedule.station_change_delta, 0, n)
        if schedule.station_change_target is not None:
            target = jnp.asarray(schedule.station_change_target, dtype=jnp.int32)
            updated_count = jnp.where(
                schedule.station_change_delta > 0,
                jnp.minimum(updated_count, target),
                jnp.maximum(updated_count, target),
            )

        changed_active = jnp.arange(n) < updated_count
        next_active = jnp.where(should_change, changed_active, next_active)

    return next_active


def action_space_size(action_space_variant, max_duration):
    if action_space_variant == 'txcs_duration_set':
        return 2 * max_duration
    if action_space_variant == 'tx_stage_commit':
        return 3
    raise ValueError(f'Unknown action-space variant: {action_space_variant}')


def decode_drl_actions(raw_actions, staged_tx, action_space_variant, max_duration):
    raw_actions = raw_actions.astype(jnp.int32)

    if action_space_variant == 'txcs_duration_set':
        is_tx = raw_actions < max_duration
        duration_idx = jnp.where(is_tx, raw_actions, raw_actions - max_duration)
        action_type = jnp.where(is_tx, Actions.TX.value, Actions.CS.value)
        duration = duration_idx + 1
        return action_type.astype(jnp.int32), duration.astype(jnp.int32), staged_tx

    if action_space_variant == 'tx_stage_commit':
        is_stage = raw_actions == 1
        is_commit = raw_actions == 2
        staged_next = jnp.where(is_stage, staged_tx + 1, staged_tx)
        commit_duration = jnp.clip(staged_tx, 1, max_duration)
        has_stage = staged_tx > 0
        action_type = jnp.where(is_commit & has_stage, Actions.TX.value, Actions.CS.value).astype(jnp.int32)
        duration = jnp.where(is_commit & has_stage, commit_duration, 1).astype(jnp.int32)
        staged_next = jnp.where(is_commit, 0, staged_next).astype(jnp.int32)
        return action_type, duration, staged_next

    raise ValueError(f'Unknown action-space variant: {action_space_variant}')


def decode_legacy_actions(raw_actions, legacy_tx_duration, buffer_states):
    raw_actions = raw_actions.astype(jnp.int32)
    action_type = jnp.where(
        raw_actions == Actions.TX.value,
        Actions.TX.value,
        jnp.where(raw_actions == Actions.CS.value, Actions.CS.value, Actions.IDLE.value),
    ).astype(jnp.int32)
    occupancy = jnp.sum(buffer_states != EMPTY_PACKET_ID, axis=1)
    duration = jnp.where(
        raw_actions == Actions.TX.value,
        jnp.clip(occupancy, 1, legacy_tx_duration),
        1,
    ).astype(jnp.int32)
    return action_type, duration


def window_mean(hist, axis=None):
    valid = hist >= 0.0
    count = jnp.sum(valid, axis=axis)
    return jnp.where(count > 0, jnp.sum(jnp.where(valid, hist, 0.0), axis=axis) / count, -1.0)


def roll_append(arr, val):
    return jnp.roll(arr, -1, axis=-1).at[..., -1].set(val)


def update_packet_tracking(
    macro, slot_executing, slot_actions, macro_remaining,
    tx_collision_other_now, agent_ready_now, ret_c, buffer_states, tx_slots,
):
    tx_executing_pre = slot_actions == Actions.TX.value
    channel_state_prelim = channel_state_selector(slot_actions)

    sub_window_start = (macro_remaining % tx_slots == 0) & slot_executing & tx_executing_pre
    sub_collision_flag = jnp.where(sub_window_start, False, macro.sub_collision_flag)
    sub_collision_flag = jnp.where(
        tx_executing_pre & (channel_state_prelim == -1), True, sub_collision_flag,
    )
    sub_collision_other_flag = jnp.where(sub_window_start, False, macro.sub_collision_other_flag)
    sub_collision_other_flag = jnp.where(
        tx_executing_pre & (channel_state_prelim == -1) & (tx_collision_other_now > 0.5),
        True, sub_collision_other_flag,
    )
    tx_packet_mask = ((macro_remaining - 1) % tx_slots == 0) & slot_executing & tx_executing_pre
    tx_success_mask = tx_packet_mask & ~sub_collision_flag

    collision_with_other = tx_collision_other_now > 0.5
    is_first_tx_slot = agent_ready_now & tx_executing_pre
    header_collision = jnp.where(is_first_tx_slot, channel_state_prelim == -1, macro.header_collision)
    header_collision_other = jnp.where(
        is_first_tx_slot, (channel_state_prelim == -1) & collision_with_other, macro.header_collision_other,
    )
    done_now = jnp.logical_and(slot_executing, macro_remaining == 1)
    ack_collision_now = done_now & tx_executing_pre & (channel_state_prelim == -1)
    ack_collision_other_now = ack_collision_now & collision_with_other

    initial_ret_c = jnp.where(is_first_tx_slot, ret_c, macro.initial_ret_c)
    tx_start_occupancy = jnp.where(
        is_first_tx_slot,
        jnp.sum((buffer_states != EMPTY_PACKET_ID).astype(jnp.int32), axis=1, dtype=jnp.int32),
        macro.tx_start_occupancy,
    )

    return (
        sub_collision_flag, sub_collision_other_flag,
        tx_packet_mask, tx_success_mask,
        header_collision, header_collision_other,
        done_now, ack_collision_now, ack_collision_other_now,
        initial_ret_c, tx_start_occupancy,
    )


def scale_tx_durations(action_types, durations, tx_slots):
    return jnp.where(
        action_types == Actions.TX.value,
        durations * tx_slots,
        durations,
    )


def compute_obs_features(
    obs_tracker, tx_hist, n_drl,
    new_frames, planned_packets, successful_packets, channel_state, slot_actions,
    cs_tx_same_type_now, tx_collision_other_now,
):
    n = obs_tracker.arrival_hist.shape[0]

    arrival_hist = roll_append(obs_tracker.arrival_hist, new_frames.astype(jnp.float32))
    planned_tx_hist = roll_append(obs_tracker.planned_tx_hist, planned_packets.astype(jnp.float32))
    success_tx_hist = roll_append(obs_tracker.success_tx_hist, successful_packets.astype(jnp.float32))
    sensed_busy_hist = roll_append(
        obs_tracker.sensed_busy_hist,
        jnp.where(slot_actions == Actions.CS.value, (channel_state != 0).astype(jnp.float32), -1.0),
    )
    tx_hist = jnp.roll(tx_hist, -1, axis=0).at[-1].set((successful_packets > 0).astype(jnp.int32))

    planned_valid = planned_tx_hist >= 0.0
    planned_sum = jnp.sum(jnp.where(planned_valid, planned_tx_hist, 0.0), axis=1)
    success_sum = jnp.sum(jnp.where(planned_valid, success_tx_hist, 0.0), axis=1)
    back_pct = jnp.where(planned_sum > 0, success_sum / planned_sum, -1.0)

    tx_valid_rows = tx_hist[:, 0] >= 0
    unique_ltc_tx_window = jnp.where(
        jnp.any(tx_valid_rows),
        jnp.sum(jnp.any(jnp.where(tx_valid_rows[:, None], tx_hist[:, :n_drl], 0) > 0, axis=0).astype(jnp.float32)),
        -1.0,
    )

    features = ObsFeatureInputs(
        traffic_mean_arrival_rate=window_mean(arrival_hist, axis=1),
        sensed_busy_pct_window=window_mean(sensed_busy_hist, axis=1),
        back_pct=back_pct,
        unique_ltc_tx_window=jnp.broadcast_to(unique_ltc_tx_window, (n,)),
        cs_tx_same_type_now=cs_tx_same_type_now,
        tx_collision_other_now=tx_collision_other_now,
    )

    return (arrival_hist, planned_tx_hist, success_tx_hist, sensed_busy_hist, tx_hist), features


def update_macro_state_from_ready_agents(
    macro_state, obs_tracker, ready_drl, ready_legacy,
    decoded_actions, n_drl, tx_slots
):
    macro_action_types = macro_state.action_types
    macro_remaining = macro_state.remaining
    macro_durations = macro_state.durations
    staged_tx = obs_tracker.staged_tx

    macro_action_types = macro_action_types.at[:n_drl].set(
        jnp.where(ready_drl, decoded_actions.drl_action_types, macro_state.action_types[:n_drl])
    )
    drl_scaled_durations = scale_tx_durations(decoded_actions.drl_action_types, decoded_actions.drl_durations, tx_slots)
    macro_remaining = macro_remaining.at[:n_drl].set(
        jnp.where(ready_drl, drl_scaled_durations, macro_state.remaining[:n_drl])
    )
    macro_durations = macro_durations.at[:n_drl].set(
        jnp.where(ready_drl, decoded_actions.drl_durations, macro_state.durations[:n_drl])
    )
    staged_tx = staged_tx.at[:n_drl].set(
        jnp.where(ready_drl, decoded_actions.drl_staged_next, obs_tracker.staged_tx[:n_drl])
    )

    macro_action_types = macro_action_types.at[n_drl:].set(
        jnp.where(ready_legacy, decoded_actions.legacy_action_types, macro_state.action_types[n_drl:])
    )
    legacy_scaled_durations = scale_tx_durations(
        decoded_actions.legacy_action_types, decoded_actions.legacy_durations, tx_slots
    )
    macro_remaining = macro_remaining.at[n_drl:].set(
        jnp.where(ready_legacy, legacy_scaled_durations, macro_state.remaining[n_drl:])
    )
    macro_durations = macro_durations.at[n_drl:].set(
        jnp.where(ready_legacy, decoded_actions.legacy_durations, macro_state.durations[n_drl:])
    )

    return macro_action_types, macro_remaining, macro_durations, staged_tx


def nominal_rho(traffic_type, rho=None):
    """Offered load tag of a traffic type for SR inputs; saturated gets 2.0, above every finite level."""
    if traffic_type == 'custom':
        return 0.0 if rho is None else rho
    return 2.0 if traffic_type == 'saturated' else TRAFFIC_LEVELS[traffic_type]['rho']


def build_traffic(traffic_type, f3dB, loc, scale, n_stations, tx_slots, rho=None):
    if traffic_type == 'custom':
        if rho is not None:
            loc = aggregate_loc(rho, n_stations, tx_slots, scale, f3dB)
        params = {'f3dB': f3dB, 'loc': loc, 'scale': scale}
    elif traffic_type == 'saturated':
        params = {'f3dB': 1.0, 'loc': SATURATED_LOC, 'scale': 0.0}
    else:
        level = TRAFFIC_LEVELS[traffic_type]
        params = {
            'f3dB': level['f3dB'],
            'scale': level['scale'],
            'loc': aggregate_loc(level['rho'], n_stations, tx_slots, level['scale'], level['f3dB']),
        }
    return cox_traffic(initial_state=InitialStateConf.ZERO, **params)


def rl_step(drl_step, legacy_step, traffic_step, n, n_drl, visibility_matrix, config=RLStepConfig()):
    def rl_step_fn(c, step):
        active = schedule_active_stations(c.active, step, config.schedule)

        key, drl_keys, legacy_keys, traffic_key, reward_key = jax.random.split(c.key, 5)
        drl_keys = jax.random.split(drl_keys, n_drl)
        legacy_keys = jax.random.split(legacy_keys, n - n_drl)
        traffic_keys = jax.random.split(traffic_key, n)

        ready = c.macro.remaining == 0
        drl_ready = jnp.logical_and(active[:n_drl], ready[:n_drl])
        legacy_ready = jnp.logical_and(active[n_drl:], ready[n_drl:])

        obs_norm = normalize_obs(c.obs, queue_size=c.buffer_states.shape[1], tx_slots=config.tx_slots)
        drl_obs = obs_norm[:n_drl]
        if config.extras:
            seen = []
            for name in config.extras:
                if name == 'n_stations':
                    value = jnp.sum(active)
                    if config.n_random_interval:
                        block_key = jax.random.fold_in(jax.random.key(config.n_random_seed), step // config.n_random_interval)
                        value = jax.random.randint(block_key, (), 5, 41)  # the evaluated N range
                else:
                    # Offered load of the active stations; saturated keeps its fixed tag.
                    value = jnp.where(step >= config.rho_switch_step, config.rho_final, config.rho) if config.rho_switch_step else config.rho
                    value = value if config.rho_fixed else value * jnp.sum(active) / n
                    if config.rho_random_interval or config.rho_noise:
                        interval = config.rho_random_interval or 1000
                        rho_key = jax.random.fold_in(jax.random.key(config.n_random_seed), 1)
                        block_key = jax.random.fold_in(rho_key, step // interval)
                        if config.rho_random_interval:
                            value = jax.random.uniform(block_key, (), minval=0.1, maxval=2.0)  # the trained rho range
                        else:
                            value = value * jnp.exp(config.rho_noise * jax.random.normal(block_key))
                seen.append(jnp.full((n_drl, 1), value, drl_obs.dtype))
            drl_obs = jnp.concatenate([drl_obs.reshape(n_drl, -1), *seen], axis=1)
        drl_states, drl_actions_raw = drl_step(
            c.drl_states, drl_keys, drl_obs, c.actions[:n_drl], c.rewards[:n_drl], c.terminals[:n_drl], drl_ready
        )
        legacy_states, legacy_actions_raw = legacy_step(
            c.legacy_states, legacy_keys, obs_norm[n_drl:], c.actions[n_drl:], c.rewards[n_drl:], c.terminals[n_drl:], legacy_ready
        )

        raw_actions = c.actions
        raw_actions = raw_actions.at[:n_drl].set(jnp.where(drl_ready, drl_actions_raw, c.actions[:n_drl]))
        raw_actions = raw_actions.at[n_drl:].set(jnp.where(legacy_ready, legacy_actions_raw, c.actions[n_drl:]))

        drl_action_types, drl_durations, drl_staged_next = decode_drl_actions(
            raw_actions[:n_drl], c.obs_tracker.staged_tx[:n_drl], config.action_space_variant, config.max_duration
        )
        legacy_action_types, legacy_durations = decode_legacy_actions(
            raw_actions[n_drl:], config.legacy_tx_duration, c.buffer_states[n_drl:]
        )

        decoded_actions = ActionDecodingResults(
            drl_action_types=drl_action_types,
            drl_durations=drl_durations,
            drl_staged_next=drl_staged_next,
            legacy_action_types=legacy_action_types,
            legacy_durations=legacy_durations,
        )

        macro_action_types, macro_remaining, macro_durations, staged_tx = update_macro_state_from_ready_agents(
            c.macro, c.obs_tracker, drl_ready, legacy_ready,
            decoded_actions, n_drl, config.tx_slots
        )

        slot_executing = jnp.logical_and(active, macro_remaining > 0)
        slot_actions = jnp.where(slot_executing, macro_action_types, Actions.IDLE.value)
        tx_mask = slot_actions == Actions.TX.value

        is_ltc = jnp.arange(n) < n_drl
        tx_idx = jnp.argmax(tx_mask.astype(jnp.int32))
        cs_tx_same_type_now = (is_ltc[tx_idx] == is_ltc).astype(jnp.float32)
        diff_type = is_ltc[:, None] != is_ltc[None, :]
        tx_collision_other_now = jnp.any(diff_type & tx_mask[None, :], axis=1).astype(jnp.float32)

        agent_ready_now = jnp.concatenate([drl_ready, legacy_ready])
        ret_c = c.obs[:, -1, ObsIdx.STATUS_RETRY_COUNTER].astype(jnp.int32)
        (
            sub_collision_flag, sub_collision_other_flag,
            tx_packet_mask, tx_success_mask,
            header_collision, header_collision_other,
            done_now, ack_collision_now, ack_collision_other_now,
            initial_ret_c, tx_start_occupancy,
        ) = update_packet_tracking(
            c.macro, slot_executing, slot_actions, macro_remaining,
            tx_collision_other_now, agent_ready_now, ret_c, c.buffer_states, config.tx_slots,
        )
        phy_error = jax.random.bernoulli(jax.random.fold_in(traffic_key, 1), config.phy_error_prob, (n,))
        sub_collision_flag = sub_collision_flag | (tx_packet_mask & phy_error)
        tx_success_mask = tx_packet_mask & ~sub_collision_flag

        # A macro TX settles as a whole: a header or ACK collision voids every subframe, so the
        # queue is only touched when the macro ends, with the same count the reward is built from.
        k_tx_accum = c.macro.tx_success_accum + tx_success_mask.astype(jnp.float32)
        k_tx_planned = c.macro.tx_planned_accum + tx_packet_mask.astype(jnp.float32)
        hdr_ack = header_collision | ack_collision_now
        tx_done = done_now & (slot_actions == Actions.TX.value)
        delivered = jnp.minimum(
            jnp.where(tx_done & ~hdr_ack, k_tx_accum, 0.0).astype(jnp.int32), tx_start_occupancy
        )
        tx_macro_success = tx_done & (delivered > 0)
        tx_macro_failed = tx_done & (delivered == 0) & (tx_start_occupancy > 0)
        retry_exhausted = tx_macro_failed & (initial_ret_c >= MAX_RETRANSMISSION)

        traffic_states, new_frames = traffic_step(c.traffic_states, traffic_keys, step)
        (
            buffer_states,
            buffer_birth_steps,
            channel_state,
            packet_seqs,
            planned_packets,
            successful_packets,
        ) = simulate(c.buffer_states, c.obs_tracker.buffer_birth_steps, new_frames, slot_actions, c.packet_seqs, step,
                     tx_packet_mask=tx_packet_mask, dequeue_count=delivered,
                     drop_count=retry_exhausted.astype(jnp.int32), active=active)
        sensed_state = hidden_station_observation(visibility_matrix, channel_state, slot_actions)

        (arrival_hist, planned_tx_hist, success_tx_hist, sensed_busy_hist, tx_hist), obs_features = \
            compute_obs_features(
                c.obs_tracker, c.tx_hist, n_drl,
                new_frames, planned_packets, successful_packets, sensed_state, slot_actions,
                cs_tx_same_type_now, tx_collision_other_now,
            )

        packet_collided = tx_packet_mask & sub_collision_flag
        k_coll_ltc = c.macro.k_coll_ltc + jnp.where(packet_collided & ~sub_collision_other_flag, 1.0, 0.0)
        k_coll_coex = c.macro.k_coll_coex + jnp.where(packet_collided & sub_collision_other_flag, 1.0, 0.0)

        obs_config = ObsFeatureConfig(
            enable_cs_tx_same_type=config.obs_enable_cs_tx_same_type,
            enable_tx_collision_other=config.obs_enable_tx_collision_other,
        )
        tx_run = jnp.where(c.macro.idle_run >= TX_RUN_GAP, 0.0, c.macro.tx_run)
        obs, rewards, powers = process_output(
            c.buffer_states, buffer_states, buffer_birth_steps, c.power_states, sensed_state, c.obs, slot_actions,
            c.terminals, reward_key, step, obs_features, obs_config,
            action_durations=jnp.where(slot_executing, macro_durations, 0),
            roll_obs=agent_ready_now,
            done_now=done_now,
            k_tx=successful_packets.astype(jnp.float32),
            k_tx_planned=k_tx_planned,
            k_coll_ltc=k_coll_ltc,
            k_coll_coex=k_coll_coex,
            header_collision=header_collision,
            header_collision_other=header_collision_other,
            ack_collision=ack_collision_now,
            ack_collision_other=ack_collision_other_now,
            initial_ret_c=initial_ret_c,
            tx_started_empty=tx_start_occupancy == 0,
            tx_macro_success=tx_macro_success,
            tx_macro_failed=tx_macro_failed,
            retry_exhausted=retry_exhausted,
            own_rate=jnp.sum(jnp.maximum(c.obs_tracker.success_tx_hist, 0.0), axis=1)
                     * config.tx_slots / c.obs_tracker.success_tx_hist.shape[1],
            k_tx_run=tx_run + k_tx_planned,
            tx_slots=config.tx_slots,
        )
        tx_run = jnp.where(tx_done, tx_run + k_tx_planned, tx_run)
        idle_run = jnp.where(done_now, jnp.where(tx_done, 0, c.macro.idle_run + macro_durations), c.macro.idle_run)

        # Reset per-macro accumulators when action completes
        k_tx_accum = jnp.where(done_now, 0.0, k_tx_accum)
        k_tx_planned = jnp.where(done_now, 0.0, k_tx_planned)
        k_coll_ltc = jnp.where(done_now, 0.0, k_coll_ltc)
        k_coll_coex = jnp.where(done_now, 0.0, k_coll_coex)
        macro_remaining = jnp.where(slot_executing, macro_remaining - 1, macro_remaining)
        terminals = jnp.logical_or(c.terminals, powers < 0)

        if n_drl > 0 and hasattr(c.drl_states, 'params'):
            params = c.drl_states.params['model'] if 'model' in c.drl_states.params else c.drl_states.params
            flat_params, _ = jax.tree.flatten(params)
            flat_params = jax.tree.map(lambda x: x.reshape(n_drl, -1), flat_params)
            flat_params = jnp.hstack(flat_params)
            hist, bin_edges = jax.vmap(jnp.histogram, in_axes=(0, None))(flat_params, config.n_bins)
        else:
            hist, bin_edges = None, None

        macro_state = MacroActionState(
            remaining=macro_remaining,
            action_types=macro_action_types,
            durations=macro_durations,
            tx_success_accum=k_tx_accum,
            tx_planned_accum=k_tx_planned,
            k_coll_ltc=k_coll_ltc,
            k_coll_coex=k_coll_coex,
            sub_collision_flag=sub_collision_flag,
            sub_collision_other_flag=sub_collision_other_flag,
            header_collision=header_collision,
            header_collision_other=header_collision_other,
            initial_ret_c=initial_ret_c,
            tx_start_occupancy=tx_start_occupancy,
            tx_run=tx_run,
            idle_run=idle_run,
        )
        obs_tracker_state = ObsTrackerState(
            buffer_birth_steps=buffer_birth_steps,
            arrival_hist=arrival_hist,
            planned_tx_hist=planned_tx_hist,
            success_tx_hist=success_tx_hist,
            sensed_busy_hist=sensed_busy_hist,
            staged_tx=staged_tx,
        )
        c = Carry(
            drl_states, legacy_states, traffic_states, packet_seqs, buffer_states,
            tx_hist, powers, channel_state, key, obs, raw_actions, rewards, terminals, active,
            macro_state, obs_tracker_state
        )
        o = Output(
            legacy_states, obs, raw_actions, rewards, terminals, buffer_states, powers,
            new_frames, channel_state, active, hist, bin_edges, successful_packets, agent_ready_now
        )
        return c, o

    return rl_step_fn


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the RL network simulation with configurable parameters.")
    parser.add_argument('--n', type=int, default=5, help='Initial number of agents in the simulation.')
    parser.add_argument('--n_drl', type=int, help='Number of stations running the learning agent. Defaults to all of them.')
    parser.add_argument('--n_final', type=int, help='Final number of agents in the simulation.')
    parser.add_argument('--n_epochs', type=int, default=100, help='Number of training epochs to run.')
    parser.add_argument('--n_steps', type=int, default=3000, help='Number of steps per epoch.')
    parser.add_argument('--window_size', type=int, default=20, help='Size of the observation window for each agent.')
    parser.add_argument('--tx_slots', type=int, default=TX_SLOTS, help='Mini-slots occupied by one TX subframe.')
    parser.add_argument('--queue_size', type=int, default=16, help='Fixed packet-queue length for each station.')
    parser.add_argument('--obs_stats_window', type=int, default=1000, help='Window length for rolling observation statistics.')
    parser.add_argument('--obs_enable_cs_tx_same_type', action='store_true', default=False, help='Enable CS me-vs-other transmitter feature.')
    parser.add_argument('--obs_enable_tx_collision_other', action='store_true', default=False, help='Enable TX collision-involves-other feature.')
    parser.add_argument('--action_space_variant', type=str, default='txcs_duration_set', choices=['txcs_duration_set', 'tx_stage_commit'], help='Macro action-space variant.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    parser.add_argument('--n_seeds', type=int, default=1, help='Run seeds seed, ..., seed + n_seeds - 1 in parallel, one history file each.')
    parser.add_argument('--loc', type=float, default=5.0, help='loc traffic generator parameter.')
    parser.add_argument('--scale', type=float, default=0.0, help='scale traffic generator parameter')
    parser.add_argument('--f3dB', type=float, default=1.0, help='f3dB traffic generator parameter')
    parser.add_argument('--station_change_interval', type=int, help='Apply periodic station-count changes every N global steps.')
    parser.add_argument('--n_random_interval', type=int, default=0, help='SR: feed a uniform random N in [5, 40], redrawn every this many steps, instead of the true active count.')
    parser.add_argument('--rho', type=float, help='Custom traffic: aggregate offered load; sets loc via aggregate_loc (overrides --loc).')
    parser.add_argument('--rho_final', type=float, help='Custom traffic: switch the offered load to this rho at half of the run.')
    parser.add_argument('--f3dB_final', type=float, help='With --rho_final: f3dB of the traffic after the switch (default: --f3dB).')
    parser.add_argument('--scale_final', type=float, help='With --rho_final: scale of the traffic after the switch (default: --scale).')
    parser.add_argument('--rho_random_interval', type=int, default=0, help='SR: feed a uniform random rho in [0.1, 2.0], redrawn every this many steps, instead of the true load.')
    parser.add_argument('--rho_noise', type=float, default=0.0, help='SR: multiply the fed rho by lognormal(0, this), redrawn every 1000 steps.')
    parser.add_argument('--station_change_delta', type=int, default=0, help='Stations to add/remove per interval tick. Negative values remove stations.')
    parser.add_argument('--station_change_start_step', type=int, help='Global step when periodic station changes start. Defaults to interval.')
    parser.add_argument('--station_change_stop_step', type=int, help='Global step when periodic station changes stop.')
    parser.add_argument('--traffic_type', type=str, default='saturated', choices=['custom', 'saturated'] + sorted(TRAFFIC_LEVELS), help="Traffic model.")
    parser.add_argument('--legacy_type', type=str, default='dcf', choices=['dcf'], help='Agent run by the stations not covered by --n_drl.')
    parser.add_argument('--stations_density', type=float, default=1.0, help='Probability that two stations hear each other (hidden stations below 1).')
    parser.add_argument('--phy_error_prob', type=float, default=0.0, help='Probability that a transmitted subframe is lost to a channel error.')
    parser.add_argument('--agent_type', type=str, default='ddqn', choices=['ddqn', 'sr-jax', 'forester'], help='Agent run by the stations covered by --n_drl.')
    parser.add_argument('--forest_pkl', type=str, help='Path to the fitted random forest (required by --agent_type forester).')
    parser.add_argument('--sr_pkl', type=str, help='Path to the fitted symbolic regression model (required by --agent_type sr-jax).')
    parser.add_argument('--sr_eq', type=int, help='Complexity cap of the SR equations: each output uses its best front equation of at most this complexity. Defaults to the cap ltc.symbolic.sr_select recorded in <sr_pkl without .pkl>.eq.json, else PySR\'s own pick.')
    parser.add_argument('--stochastic_policy', action=argparse.BooleanOptionalAction, default=True, help='Sample the action from the distilled policy instead of taking its argmax.')
    parser.add_argument('--policy_temperature', type=float, default=1.0, help='Temperature of --stochastic_policy.')
    parser.add_argument('--full_history', action='store_true', default=False, help='Store buffer contents, observations, weight histograms and replay buffers in the history.')
    parser.add_argument('--keep_obs_epochs', type=int, default=1, help='Without --full_history, keep the observations of the last K epochs.')
    parser.add_argument('--skip_git_check', action='store_true', default=False, help='Skip clean git worktree check.')
    args = parser.parse_args()
    
    if args.policy_temperature <= 0:
        parser.error('--policy_temperature must be positive.')
    if args.agent_type == 'sr-jax' and args.sr_pkl is None:
        parser.error('--sr_pkl is required when --agent_type is sr-jax.')
    if args.agent_type == 'forester' and args.forest_pkl is None:
        parser.error('--forest_pkl is required when --agent_type is forester.')

    if not args.skip_git_check:
        ensure_clean_git_worktree()
    commit_hash = get_short_commit_hash()

    n_init = args.n
    n_final = args.n_final if args.n_final is not None else n_init
    n = max(n_init, n_final)
    total_steps = args.n_epochs * args.n_steps

    n_drl = args.n_drl if args.n_drl is not None else n
    if not 0 <= n_drl <= n:
        raise ValueError(f'--n_drl must be between 0 and {n}.')

    if args.queue_size <= 0:
        raise ValueError('--queue_size must be positive.')
    if args.obs_stats_window <= 0:
        raise ValueError('--obs_stats_window must be positive.')

    station_change_start_step = args.station_change_start_step
    if args.station_change_interval is not None and args.station_change_interval <= 0:
        raise ValueError('--station_change_interval must be positive.')
    if args.station_change_interval is None:
        if args.station_change_start_step is not None or args.station_change_stop_step is not None:
            raise ValueError('--station_change_start_step/--station_change_stop_step require --station_change_interval.')
    else:
        if args.station_change_delta == 0:
            raise ValueError('--station_change_delta must be non-zero when --station_change_interval is used.')
        if station_change_start_step is None:
            station_change_start_step = args.station_change_interval

    one_shot_step = None
    one_shot_target = None
    station_change_target = n_final if args.n_final is not None else None
    if args.station_change_interval is None and n_final != n_init:
        one_shot_step = total_steps // 2
        one_shot_target = n_final

    num_actions = action_space_size(args.action_space_variant, MAX_MACRO_DURATION)

    warmup_steps, decay_end_steps, peak_lr = int(0.02 * total_steps), int(0.75 * total_steps), 5e-5
    lr_schedule = optax.join_schedules([
        optax.linear_schedule(0.0, peak_lr, warmup_steps),
        optax.cosine_decay_schedule(peak_lr, decay_steps=decay_end_steps - warmup_steps, alpha=0.1),
        optax.constant_schedule(peak_lr * 0.1),
    ], boundaries=[warmup_steps, decay_end_steps])
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_schedule))

    drl = AsymmetricExplorationDDQN(
        q_network=QNetwork(num_actions, dim=64, num_layers=2),
        exploration_prior=time_uniform_prior(MAX_MACRO_DURATION, args.tx_slots),
        obs_space_shape=(args.window_size, OBS_SIZE),
        act_space_size=num_actions,
        optimizer=optimizer,
        experience_replay_buffer_size=30000,
        experience_replay_batch_size=128,
        experience_replay_steps=5,
        discount=0.95,
        epsilon=1.0,
        epsilon_decay=0.9997,
        epsilon_min=0.001,
        tau=0.01
    )
    drl_step, post_init = jax.vmap(partial(ddqn_step, drl)), float32_buffers

    if args.agent_type == 'sr-jax':
        with open(args.sr_pkl, 'rb') as f:
            sr_model = pickle.load(f)
        args.sr_eq = _sr_eq(args)
        drl = SRJaxAgent(
            sr_model, complexity_cap=args.sr_eq, n_actions=num_actions, n_features=args.window_size * OBS_SIZE,
            stochastic=args.stochastic_policy, temperature=args.policy_temperature,
        )
        drl_step, post_init = jax.vmap(partial(agent_step, drl)), lambda state: state
    elif args.agent_type == 'forester':
        import joblib
        drl = Forester(joblib.load(args.forest_pkl), n_actions=num_actions,
                       stochastic=args.stochastic_policy, temperature=args.policy_temperature)
        drl_step, post_init = jax.vmap(partial(agent_step, drl)), lambda state: state

    if args.legacy_type == 'dcf':
        legacy = DCF()
    else:
        raise ValueError(f'Unknown legacy type: {args.legacy_type}')
    legacy_step = jax.vmap(partial(agent_step, legacy))
    traffic = build_traffic(args.traffic_type, args.f3dB, args.loc, args.scale, n, args.tx_slots, args.rho)
    sample = jax.vmap(traffic.sample)
    traffic_step = lambda s, k, step: sample(s, k)
    rho_switch_step = 0
    if args.rho_final is not None:
        if args.traffic_type != 'custom' or args.rho is None:
            raise ValueError('--rho_final needs --traffic_type custom and --rho.')
        # Both are order-1 filters, so they share the state shape and the switch keeps the current state.
        f3dB_final = args.f3dB if args.f3dB_final is None else args.f3dB_final
        scale_final = args.scale if args.scale_final is None else args.scale_final
        sample_final = jax.vmap(build_traffic('custom', f3dB_final, args.loc, scale_final, n, args.tx_slots, args.rho_final).sample)
        rho_switch_step = total_steps // 2
        traffic_step = lambda s, k, step: jax.lax.cond(step >= rho_switch_step, sample_final, sample, s, k)

    step_config = RLStepConfig(
        schedule=StationScheduleConfig(
            one_shot_step=one_shot_step,
            one_shot_target=one_shot_target,
            station_change_interval=args.station_change_interval,
            station_change_delta=args.station_change_delta,
            station_change_start_step=station_change_start_step,
            station_change_stop_step=args.station_change_stop_step,
            station_change_target=station_change_target,
        ),
        obs_enable_cs_tx_same_type=args.obs_enable_cs_tx_same_type,
        obs_enable_tx_collision_other=args.obs_enable_tx_collision_other,
        action_space_variant=args.action_space_variant,
        max_duration=MAX_MACRO_DURATION,
        legacy_tx_duration=LEGACY_TX_DURATION,
        tx_slots=args.tx_slots,
        phy_error_prob=args.phy_error_prob,
        extras=drl.extras if args.agent_type == 'sr-jax' else (),
        n_random_interval=args.n_random_interval,
        n_random_seed=args.seed,
        rho=nominal_rho(args.traffic_type, args.rho),
        rho_fixed=args.traffic_type == 'saturated',
        rho_random_interval=args.rho_random_interval,
        rho_noise=args.rho_noise,
        rho_final=args.rho_final or 0.0,
        rho_switch_step=rho_switch_step,
    )

    def init_visibility(seed):
        visibility = jax.random.bernoulli(jax.random.key(seed + 1_000_003), args.stations_density, (n, n))
        visibility_matrix = jnp.triu(visibility.astype(jnp.int32), 1)
        return (visibility_matrix + visibility_matrix.T).at[jnp.diag_indices(n)].set(1)

    def run_epoch(carry, visibility_matrix, global_steps):
        rl_step_fn = rl_step(drl_step, legacy_step, traffic_step, n, n_drl, visibility_matrix, config=step_config)
        return jax.lax.scan(rl_step_fn, carry, global_steps)

    def init_carry(seed):
        key, drl_key, legacy_key, traffic_key = jax.random.split(jax.random.key(seed), 4)
        return Carry(
            drl_states=init_agents(drl, drl_key, n_drl, post_init),
            legacy_states=init_agents(legacy, legacy_key, n - n_drl),
            traffic_states=init_traffic(traffic, traffic_key, n),
            packet_seqs=jnp.zeros(n, dtype=jnp.int64),
            buffer_states=jnp.full((n, args.queue_size), EMPTY_PACKET_ID, dtype=jnp.int64),
            tx_hist=jnp.full((args.obs_stats_window, n), -1, dtype=jnp.int32),
            power_states=jnp.full(n, INITIAL_CAPACITY, dtype=jnp.int32),
            channel_state=0,
            key=key,
            obs=jnp.zeros((n, args.window_size, OBS_SIZE), dtype=jnp.float32),
            actions=jnp.zeros(n, dtype=jnp.int32),
            rewards=jnp.zeros(n),
            terminals=jnp.full(n, False, dtype=bool),
            active=jnp.ones(n, dtype=bool).at[n_init:].set(False),
            macro=MacroActionState(
                remaining=jnp.zeros(n, dtype=jnp.int32),
                action_types=jnp.full(n, Actions.IDLE.value, dtype=jnp.int32),
                durations=jnp.zeros(n, dtype=jnp.int32),
                tx_success_accum=jnp.zeros(n, dtype=jnp.float32),
                tx_planned_accum=jnp.zeros(n, dtype=jnp.float32),
                k_coll_ltc=jnp.zeros(n, dtype=jnp.float32),
                k_coll_coex=jnp.zeros(n, dtype=jnp.float32),
                sub_collision_flag=jnp.zeros(n, dtype=bool),
                sub_collision_other_flag=jnp.zeros(n, dtype=bool),
                header_collision=jnp.zeros(n, dtype=bool),
                header_collision_other=jnp.zeros(n, dtype=bool),
                initial_ret_c=jnp.zeros(n, dtype=jnp.int32),
                tx_start_occupancy=jnp.zeros(n, dtype=jnp.int32),
                tx_run=jnp.zeros(n, dtype=jnp.float32),
                idle_run=jnp.zeros(n, dtype=jnp.int32),
            ),
            obs_tracker=ObsTrackerState(
                buffer_birth_steps=jnp.full((n, args.queue_size), -1, dtype=jnp.int32),
                arrival_hist=jnp.full((n, args.obs_stats_window), -1.0, dtype=jnp.float32),
                planned_tx_hist=jnp.full((n, args.obs_stats_window), -1.0, dtype=jnp.float32),
                success_tx_hist=jnp.full((n, args.obs_stats_window), -1.0, dtype=jnp.float32),
                sensed_busy_hist=jnp.full((n, args.obs_stats_window), -1.0, dtype=jnp.float32),
                staged_tx=jnp.zeros(n, dtype=jnp.int32),
            ),
        )

    seeds = jnp.arange(args.seed, args.seed + args.n_seeds)
    carry, visibility_matrix = jax.vmap(init_carry)(seeds), jax.vmap(init_visibility)(seeds)
    run_epoch = jax.jit(jax.vmap(run_epoch, in_axes=(0, 0, None)), donate_argnums=0)

    all_outputs, kept_observations = [], []

    for epoch in trange(args.n_epochs):
        global_steps = jnp.arange(epoch * args.n_steps, (epoch + 1) * args.n_steps, dtype=jnp.int32)
        carry, output = run_epoch(carry, visibility_matrix, global_steps)
        
        if not args.full_history:
            if epoch >= args.n_epochs - args.keep_obs_epochs:
                kept_observations.append(jax.device_get(output.observations))
            output = replace(
                output, observations=None, weights_histogram=None, weights_bin_edges=None,
                buffer_states=jnp.sum(output.buffer_states != EMPTY_PACKET_ID, axis=-1, dtype=jnp.int32),
            )
        
        all_outputs.append(jax.device_get(output))

    all_outputs = jax.tree.map(lambda *x: np.stack(x), *all_outputs)
    if not args.full_history:
        all_outputs = replace(all_outputs, observations=np.stack(kept_observations))

    drl_states = carry.drl_states
    if not args.full_history and hasattr(drl_states, 'replay_buffer'):
        drl_states = drl_states.replace(replay_buffer=None)

    for i, seed in enumerate(seeds.tolist()):
        filename = build_history_filename(n_init, n_final, seed, commit_hash, n_drl=n_drl)
        outputs = jax.tree.map(lambda x: x[:, i], all_outputs)
        states = jax.tree.map(lambda x: x[i], drl_states)

        with lz4.frame.open(filename, 'wb') as f:
            cloudpickle.dump((states, outputs, {**vars(args), 'seed': seed}), f)
