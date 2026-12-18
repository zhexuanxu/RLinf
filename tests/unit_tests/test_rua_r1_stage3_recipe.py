# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests locking in the RUA-R1 Stage 3 128-GPU recipe and old-workflow protocol."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from rlinf.agents.rpent.agent_loop import (
    _NORMAL_BUDGET_REASONS,
    compute_rpent_episode_reward,
)

CONFIG_DIR = (
    Path(__file__).resolve().parents[2] / "examples" / "agent" / "rpent" / "config"
)


def test_rua_r1_stage3_128gpu_config_preserves_harness_v2_rl_recipe() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_rua_r1_128gpu"
        )

    assert cfg.cluster.num_nodes == 16
    assert cfg.cluster.component_placement.actor == "0-127"
    assert cfg.cluster.component_placement.rollout == "0-127"
    assert cfg.rollout.tensor_parallel_size == 4
    assert cfg.session_server.enable is True

    assert cfg.runner.max_steps == 140
    assert cfg.runner.save_interval == 5

    # Constant LR = 1e-6 (no cosine decay)
    assert cfg.actor.optim.lr == pytest.approx(1.0e-6)
    assert cfg.actor.lr_sched.lr_decay_style == "constant"
    assert cfg.actor.lr_sched.max_lr == pytest.approx(1.0e-6)

    # Single-tool protocol + 6/2/2 compaction + 3072/0.15 length penalty + old sampling
    assert cfg.agentloop.max_output_retries == 1
    assert cfg.agentloop.protocol_penalty is None
    assert list(cfg.agentloop.process_reward_envs) == ["robodojo", "robolab"]
    assert cfg.agentloop.length_penalty_soft_tokens == 3072
    assert cfg.agentloop.length_penalty_coef == pytest.approx(0.15)
    assert cfg.agentloop.truncation_penalty == pytest.approx(-0.1)
    assert cfg.agentloop.history_compaction.keep_messages == 6
    assert cfg.agentloop.history_compaction.keep_recent_images == 2
    assert cfg.agentloop.history_compaction.keep_recent_thinking == 2
    assert cfg.agentloop.history_compaction.max_tokens == 48000
    assert cfg.agentloop.history_compaction.preserve_opening_images is True

    assert cfg.tools.rpent.max_actions_per_call == 4
    assert cfg.tools.rpent.max_parallel_read_calls == 1

    sp = cfg.algorithm.sampling_params
    assert sp.temperature == pytest.approx(1.0)
    assert sp.top_p == pytest.approx(1.0)
    assert sp.top_k == -1
    assert sp.max_new_tokens == 8192

    # Exact 7 old Stage-3 environments & batch quotas (robouniverse excluded for Zero-Shot eval)
    expected_envs = {
        "robolab",
        "robotwin",
        "robodojo",
        "robopaint",
        "maniskill",
        "libero",
        "metaworld",
    }
    assert set(cfg.env.rpent.keys()) == expected_envs
    assert "robouniverse" not in cfg.env.rpent

    assert dict(cfg.rollout_buffer.min_groups_per_task) == {
        "robolab": 2,
        "robotwin": 10,
        "robodojo": 1,
        "robopaint": 8,
        "maniskill": 8,
        "libero": 12,
        "metaworld": 8,
    }
    assert dict(cfg.rollout_buffer.max_groups_per_task) == {
        "robolab": 36,
        "robotwin": 30,
        "robodojo": 22,
        "robopaint": 24,
        "maniskill": 28,
        "libero": 48,
        "metaworld": 8,
    }
    assert cfg.rollout_buffer.difficulty_sampler.enabled is True
    assert cfg.rollout_buffer.difficulty_sampler.mastered_weight == pytest.approx(0.15)


def test_rua_r1_stage2_128gpu_config_preserves_old_stage2_recipe_and_quotas() -> None:
    import math

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu"
        )
        old_s2 = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu"
        )

    assert cfg.cluster.num_nodes == 16
    assert cfg.cluster.component_placement.actor == "0-127"
    assert cfg.cluster.component_placement.rollout == "0-127"
    assert cfg.rollout.tensor_parallel_size == 4
    assert cfg.rollout.router.max_idle_secs == 3600
    assert cfg.session_server.enable is True

    assert (
        cfg.runner.experiment_name
        == "rpent-qwen3.8-27b-async-grpo-stage2-7env-rua-r1-128gpu-step200"
    )
    assert cfg.runner.max_steps == 200
    assert cfg.runner.save_interval == 10

    # 100% identical recipe & hyperparameters to old Stage 2
    assert cfg.actor.optim.lr == pytest.approx(1.0e-6)
    assert cfg.actor.lr_sched.lr_decay_style == "constant"
    assert cfg.actor.lr_sched.max_lr == pytest.approx(1.0e-6)
    assert cfg.actor.lr_sched.lr_decay_iters == 500
    assert cfg.agentloop.max_output_retries == 1
    assert cfg.agentloop.protocol_penalty is None
    assert cfg.agentloop.length_penalty_soft_tokens == 3072
    assert cfg.agentloop.length_penalty_max_tokens == 8192
    assert cfg.agentloop.length_penalty_coef == pytest.approx(0.15)
    assert cfg.agentloop.history_compaction.keep_messages == 6
    assert cfg.agentloop.history_compaction.keep_recent_images == 2
    assert cfg.agentloop.history_compaction.keep_recent_thinking == 2
    assert cfg.tools.rpent.max_parallel_read_calls == 1
    assert cfg.rollout_buffer.difficulty_sampler.enabled is True
    assert cfg.rollout_buffer.difficulty_sampler.mastered_weight == pytest.approx(0.15)

    # 100% identical dataset paths to old Stage 2 (including full seeds 0..49 libero train + libero_10, robopaint stage1+stage2)
    assert set(cfg.env.rpent.keys()) == set(old_s2.env.rpent.keys())
    for env_name in old_s2.env.rpent.keys():
        assert cfg.env.rpent[env_name].train_data_paths == old_s2.env.rpent[env_name].train_data_paths

    # Active-episode refill mode: max_inflight_groups & max_inflight_per_task must NOT be set
    assert cfg.rollout_buffer.get("max_inflight_groups") is None
    assert cfg.rollout_buffer.get("max_inflight_per_task") is None

    assert cfg.data.rollout_batch_size == 128
    assert cfg.data.sampling_batch_size == 172
    assert cfg.rollout_buffer.max_buffered_groups == 640
    assert cfg.rollout_buffer.max_ready_buffer_factor == pytest.approx(1.3)

    expected_quotas = {
        "robotwin": (20, 47, 160, 352, 132, 384),
        "libero": (20, 43, 160, 384, 132, 480),
        "robolab": (10, 34, 80, 192, 86, 210),
        "maniskill": (4, 10, 32, 128, 40, 288),
        "robopaint": (4, 8, 32, 80, 30, 216),
        "metaworld": (6, 12, 48, 112, 40, 192),
        "robodojo": (2, 14, 16, 128, 46, 160),
    }
    tot_sampling_eps = 0
    tot_min = 0
    tot_max = 0
    tot_buf = 0
    for env_name, (mn, mx, r_ep, s_ep, mbuf, phys_w) in expected_quotas.items():
        assert cfg.rollout_buffer.min_groups_per_task[env_name] == mn
        assert cfg.rollout_buffer.max_groups_per_task[env_name] == mx
        assert cfg.env.rpent[env_name].rollout_episodes == r_ep == mn * 8
        assert cfg.env.rpent[env_name].sampling_episodes == s_ep
        assert s_ep <= phys_w - 18
        inf_g = s_ep // 8
        assert cfg.rollout_buffer.max_buffered_per_task[env_name] == mbuf
        assert mbuf >= math.ceil(1.5 * inf_g) + math.ceil(1.3 * mx)
        tot_sampling_eps += s_ep
        tot_min += mn
        tot_max += mx
        tot_buf += mbuf

    assert tot_sampling_eps == 1376
    assert tot_sampling_eps // 8 == cfg.data.sampling_batch_size == 172
    assert tot_min == 66 <= 128
    assert tot_max == 168 >= 128
    assert tot_buf == 506 <= 640


def test_rua_r1_reward_disables_protocol_penalty_fallback_and_allows_planner_completed() -> None:
    assert "planner_completed" in _NORMAL_BUDGET_REASONS

    # When protocol_penalty is None (rua-r1 default), protocol_failed does NOT inherit -0.1 truncation_penalty
    res = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=False,
        turn_response_lengths=[512],
        environment="libero",
        truncation_penalty=-0.1,
        protocol_failed=True,
        protocol_penalty=None,
    )
    assert res["reward"] == pytest.approx(0.0)
    assert res["task_reward"] == pytest.approx(0.0)

    # Response truncation still receives -0.1
    res_trunc = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=True,
        turn_response_lengths=[8192],
        environment="libero",
        truncation_penalty=-0.1,
        protocol_failed=False,
        protocol_penalty=None,
    )
    assert res_trunc["reward"] == pytest.approx(-0.1)


def test_rua_r1_env_scaling_1env_and_2env_65step_configs_preserve_stage1_recipe() -> None:
    import math
    from rlinf.agents.rpent.simulators import mixed_simulators
    from rlinf.config import _uses_rpent_episode_budgets

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg_1env = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_1env_libero_rua_r1_128gpu"
        )
        cfg_2env = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_2env_libero_robodojo2_rua_r1_128gpu"
        )
        old_s1 = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu"
        )

    for cfg in (cfg_1env, cfg_2env):
        assert cfg.cluster.num_nodes == 16
        assert cfg.cluster.component_placement.actor == "0-127"
        assert cfg.cluster.component_placement.rollout == "0-127"
        assert cfg.cluster.component_placement.agentloop == "0-127"
        assert cfg.cluster.component_placement.reward == "0-127"
        assert cfg.rollout.tensor_parallel_size == 4
        assert cfg.rollout.router.max_idle_secs == 3600
        assert cfg.session_server.enable is True

        # Strictly from Base (no resume), 65 steps, save_interval=13 (13, 26, 39, 52, 65)
        assert cfg.runner.resume_dir is None
        assert cfg.runner.max_steps == 65
        assert cfg.runner.save_interval == 13
        assert cfg.data.rollout_batch_size == 128
        assert cfg.algorithm.group_size == 8

        # 100% identical Stage 1 algorithm, protocol & hyperparameters
        assert cfg.actor.optim.lr == pytest.approx(1.0e-6)
        assert cfg.actor.lr_sched.lr_warmup_iters == 0
        assert cfg.actor.lr_sched.max_lr == pytest.approx(1.0e-6)
        assert cfg.actor.lr_sched.min_lr == pytest.approx(0.0)
        assert cfg.actor.lr_sched.lr_decay_style == "constant"
        assert cfg.actor.lr_sched.lr_decay_iters == 280 == old_s1.actor.lr_sched.lr_decay_iters

        assert cfg.tools.rpent.max_parallel_read_calls == 1
        assert cfg.tools.rpent.max_actions_per_call == 4
        assert cfg.tools.rpent.open_timeout_s == 600
        assert cfg.agentloop.history_compaction.keep_messages == 6
        assert cfg.agentloop.history_compaction.keep_recent_images == 2
        assert cfg.agentloop.history_compaction.keep_recent_thinking == 2
        assert cfg.agentloop.protocol_penalty is None
        assert cfg.agentloop.max_output_retries == 1
        assert cfg.agentloop.length_penalty_soft_tokens == 3072
        assert cfg.agentloop.length_penalty_max_tokens == 8192
        assert cfg.agentloop.length_penalty_coef == pytest.approx(0.15)
        assert cfg.agentloop.truncation_penalty == pytest.approx(-0.1)
        assert list(cfg.agentloop.process_reward_envs) == ["robodojo", "robolab"]
        assert cfg.agentloop.process_reward_cap == pytest.approx(0.5)
        assert cfg.rollout_buffer.difficulty_sampler.enabled is False

        # Active-episode refill high-throughput mode
        assert cfg.rollout_buffer.get("max_inflight_groups") is None
        assert cfg.rollout_buffer.get("max_inflight_per_task") is None
        assert _uses_rpent_episode_budgets(cfg) is True
        assert cfg.rollout_buffer.max_ready_buffer_factor == pytest.approx(1.3)

    # Run A (1-Env LIBERO-only)
    assert (
        cfg_1env.runner.experiment_name
        == "rpent-qwen3.8-27b-async-grpo-stage1-1env-libero-rua-r1-128gpu-step65"
    )
    assert cfg_1env.rollout_buffer.max_buffered_groups == 576
    assert cfg_1env.data.sampling_batch_size == 192
    assert set(cfg_1env.env.rpent.keys()) == {"libero"}
    assert cfg_1env.env.rpent.libero.train_data_paths == old_s1.env.rpent.libero.train_data_paths
    assert cfg_1env.env.rpent.libero.rollout_episodes == 1024 == 128 * 8
    assert cfg_1env.env.rpent.libero.sampling_episodes == 1536 == 192 * 8 <= 1632 - 96
    assert dict(cfg_1env.rollout_buffer.min_groups_per_task) == {"libero": 128}
    assert dict(cfg_1env.rollout_buffer.max_groups_per_task) == {"libero": 128}
    assert dict(cfg_1env.rollout_buffer.max_buffered_per_task) == {"libero": 512}
    assert 512 >= math.ceil(1.5 * 192) + math.ceil(1.3 * 128)
    sims_1env = mixed_simulators(cfg_1env)
    assert set(sims_1env.keys()) == {"libero"}
    assert sims_1env["libero"].rollout_groups == 128
    assert sims_1env["libero"].sampling_groups == 192

    # Run B (2-Env LIBERO + PEAR RoboDojo-2Tasks ~65%:35%, 7+1 layout: 1,170w LIBERO + 336w RoboDojo)
    assert (
        cfg_2env.runner.experiment_name
        == "rpent-qwen3.8-27b-async-grpo-stage1-2env-libero-robodojo2-rua-r1-128gpu-step65"
    )
    assert cfg_2env.rollout_buffer.max_buffered_groups == 640
    assert cfg_2env.data.sampling_batch_size == 160 == (960 + 320) // 8
    assert set(cfg_2env.env.rpent.keys()) == {"libero", "robodojo"}
    assert cfg_2env.env.rpent.libero.train_data_paths == old_s1.env.rpent.libero.train_data_paths
    assert str(cfg_2env.env.rpent.robodojo.train_data_paths).endswith(
        "/robodojo/pear_pickup_align_no_eval_overlap.jsonl"
    )
    assert cfg_2env.env.rpent.libero.rollout_episodes == 512 == 64 * 8
    assert cfg_2env.env.rpent.libero.sampling_episodes == 960 == 120 * 8 <= 1170
    assert cfg_2env.env.rpent.robodojo.rollout_episodes == 304 == 38 * 8
    assert cfg_2env.env.rpent.robodojo.sampling_episodes == 320 == 40 * 8 <= 336 - 16
    assert dict(cfg_2env.rollout_buffer.min_groups_per_task) == {"libero": 64, "robodojo": 38}
    assert dict(cfg_2env.rollout_buffer.max_groups_per_task) == {"libero": 90, "robodojo": 64}
    assert dict(cfg_2env.rollout_buffer.max_buffered_per_task) == {"libero": 320, "robodojo": 224}
    assert 90 + 38 >= 128 and 64 + 64 >= 128
    assert 320 >= math.ceil(1.5 * 120) + math.ceil(1.3 * 90)
    assert 224 >= math.ceil(1.5 * 40) + math.ceil(1.3 * 64)
    assert 320 + 224 == 544 <= 640
    sims_2env = mixed_simulators(cfg_2env)
    assert set(sims_2env.keys()) == {"libero", "robodojo"}
    assert sims_2env["libero"].rollout_groups == 64 and sims_2env["libero"].sampling_groups == 120
    assert sims_2env["robodojo"].rollout_groups == 38 and sims_2env["robodojo"].sampling_groups == 40
