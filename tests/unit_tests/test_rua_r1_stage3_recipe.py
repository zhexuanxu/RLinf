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
