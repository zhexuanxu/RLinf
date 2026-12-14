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

"""Regression tests for lossless stray literal visual token decoupling."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn as nn

from rlinf.hybrid_engines.megatron.multimodal_inputs import (
    _find_literal_visual_tokens,
    _validate_no_literal_visual_tokens,
    sanitize_literal_visual_tokens_context,
)


VISION_START = 248053
IMAGE_PAD = 248056
VIDEO_PAD = 248057


class _FakeCPGroup:
    def __init__(self, size: int = 1, rank: int = 0) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


class _FakeEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_input_ids: list[torch.Tensor] = []

    def forward(self, *, input_ids: torch.Tensor, position_ids=None) -> torch.Tensor:
        self.seen_input_ids.append(input_ids.clone())
        return input_ids.float().unsqueeze(-1)


class _FakeLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = _FakeEmbedding()
        self.seen_lm_input_ids: list[torch.Tensor] = []

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        packed_seq_params=None,
        simulate_mtp: bool = False,
    ) -> torch.Tensor:
        self.seen_lm_input_ids.append(input_ids.clone())
        if simulate_mtp:
            rolled = torch.roll(input_ids, shifts=-1, dims=-1)
            self.embedding(input_ids=rolled, position_ids=None)
        return input_ids


class _FakeQwen3VL(nn.Module):
    def __init__(
        self,
        *,
        cp_size: int = 1,
        cp_rank: int = 0,
        pre_process: bool = True,
    ) -> None:
        super().__init__()
        self.image_token_id = IMAGE_PAD
        self.video_token_id = VIDEO_PAD
        self.vision_start_token_id = VISION_START
        self.pre_process = pre_process
        self.pg_collection = types.SimpleNamespace(cp=_FakeCPGroup(cp_size, cp_rank))
        self.language_model = _FakeLanguageModel()


def _install_fake_bridge_modules(monkeypatch):
    """Install lightweight stand-ins for Megatron-Bridge CP/packing helpers on CPU."""
    qwen_utils = types.ModuleType(
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils"
    )
    packed_utils = types.ModuleType(
        "megatron.bridge.training.utils.packed_seq_utils"
    )

    def preprocess_packed_seqs(input_ids, attention_mask, pre_process=True, pg_collection=None):
        flat = input_ids[attention_mask.bool()].unsqueeze(0)
        return flat, None

    def get_packed_seq_cp_partition_indices(
        packed_seq_params, *, total_tokens, cp_size, cp_rank, device, cp_group=None
    ):
        chunk = total_tokens // (2 * cp_size)
        first = torch.arange(cp_rank * chunk, (cp_rank + 1) * chunk, device=device)
        second = torch.arange(
            (2 * cp_size - cp_rank - 1) * chunk,
            (2 * cp_size - cp_rank) * chunk,
            device=device,
        )
        return torch.cat([first, second])

    def split_data_cp_rank(val, cp_size, seq_dim, cp_rank):
        idx = get_packed_seq_cp_partition_indices(
            None,
            total_tokens=val.shape[seq_dim],
            cp_size=cp_size,
            cp_rank=cp_rank,
            device=val.device,
        )
        return val.index_select(seq_dim, idx).contiguous()

    qwen_utils.preprocess_packed_seqs = preprocess_packed_seqs
    qwen_utils.split_data_cp_rank = split_data_cp_rank
    packed_utils.get_packed_seq_cp_partition_indices = (
        get_packed_seq_cp_partition_indices
    )

    for name in (
        "megatron",
        "megatron.bridge",
        "megatron.bridge.models",
        "megatron.bridge.models.qwen_vl",
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl",
        "megatron.bridge.training",
        "megatron.bridge.training.utils",
    ):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils",
        qwen_utils,
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.bridge.training.utils.packed_seq_utils",
        packed_utils,
    )
    return qwen_utils, packed_utils


def test_clean_batch_takes_zero_hook_fast_path():
    model = _FakeQwen3VL()
    ids = torch.tensor([[10, VISION_START, IMAGE_PAD, IMAGE_PAD, 248054, 42, 43]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    mm_types = torch.tensor([[0, 0, 1, 1, 0, 0, 0]], dtype=torch.uint8)
    inputs = {
        "input_ids": ids,
        "attention_mask": mask,
        "mm_token_type_ids": mm_types,
    }

    assert _find_literal_visual_tokens(ids, mask, mm_types, model) is None
    _validate_no_literal_visual_tokens(ids, mask, mm_types, model)

    with sanitize_literal_visual_tokens_context(model, inputs) as ctx_inputs:
        assert ctx_inputs is inputs
        assert len(model.language_model.embedding._forward_pre_hooks) == 0
        assert len(model.language_model._forward_pre_hooks) == 0


def test_stray_visual_tokens_sanitized_for_geometry_and_restored_for_lm_and_mtp():
    model = _FakeQwen3VL(cp_size=1, cp_rank=0)
    # Real image span at [2, 4), plus stray image_pad (pos 6), video_pad (pos 7),
    # stray vision_start before text (pos 8), and stray vision_start at very last token (pos 10).
    ids = torch.tensor(
        [[10, VISION_START, IMAGE_PAD, IMAGE_PAD, 248054, 42, IMAGE_PAD, VIDEO_PAD, VISION_START, 99, VISION_START]]
    )
    mask = torch.ones_like(ids, dtype=torch.bool)
    mm_types = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.uint8)
    inputs = {
        "input_ids": ids,
        "attention_mask": mask,
        "mm_token_type_ids": mm_types,
    }

    with pytest.raises(ValueError, match="Found literal visual special token"):
        _validate_no_literal_visual_tokens(ids, mask, mm_types, model)

    with sanitize_literal_visual_tokens_context(model, inputs) as geom_inputs:
        sanitized = geom_inputs["input_ids"]
        # Real image span and its vision_start are preserved verbatim.
        assert sanitized[0, 1].item() == VISION_START
        assert sanitized[0, 2:4].tolist() == [IMAGE_PAD, IMAGE_PAD]
        # Stray visual special tokens are scrubbed from geometry input_ids.
        assert sanitized[0, 6].item() == 0
        assert sanitized[0, 7].item() == 0
        assert sanitized[0, 8].item() == 0
        assert sanitized[0, 10].item() == 0
        assert _find_literal_visual_tokens(sanitized, mask, mm_types, model) is None

        # Simulate Qwen3VLModel.forward: embedding sees original_ids; LM sees original_ids;
        # MTP second embedding call sees rolled original_ids (NOT clobbered by embed_tokens).
        model.language_model.embedding(input_ids=sanitized.contiguous(), position_ids=None)
        model.language_model(input_ids=sanitized, packed_seq_params=object(), simulate_mtp=True)

    # Hooks are cleaned up after context exit.
    assert len(model.language_model.embedding._forward_pre_hooks) == 0
    assert len(model.language_model._forward_pre_hooks) == 0

    assert len(model.language_model.embedding.seen_input_ids) == 2
    assert torch.equal(model.language_model.embedding.seen_input_ids[0], ids)
    assert torch.equal(
        model.language_model.embedding.seen_input_ids[1],
        torch.roll(ids, shifts=-1, dims=-1),
    )
    assert len(model.language_model.seen_lm_input_ids) == 1
    assert torch.equal(model.language_model.seen_lm_input_ids[0], ids)


def test_stray_visual_tokens_restored_for_legacy_packed_bshd(monkeypatch):
    qwen_utils, _ = _install_fake_bridge_modules(monkeypatch)
    model = _FakeQwen3VL(cp_size=1, cp_rank=0)
    # B=2 triggers legacy_packed_bshd when packed_seq_params is not None.
    ids = torch.tensor(
        [
            [11, VISION_START, IMAGE_PAD, 248054, 12, 0],
            [21, 22, VISION_START, IMAGE_PAD, 23, 24],
        ]
    )
    mask = torch.tensor(
        [
            [True, True, True, True, True, False],
            [True, True, True, True, True, True],
        ]
    )
    mm_types = torch.tensor(
        [
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.uint8,
    )
    inputs = {
        "input_ids": ids,
        "attention_mask": mask,
        "mm_token_type_ids": mm_types,
    }
    packed_params = object()

    with sanitize_literal_visual_tokens_context(model, inputs) as geom_inputs:
        sanitized = geom_inputs["input_ids"]
        assert sanitized[0, 1:3].tolist() == [VISION_START, IMAGE_PAD]
        assert sanitized[1, 2:4].tolist() == [0, 0]
        model.language_model.embedding(input_ids=sanitized, position_ids=None)
        lm_sanitized = qwen_utils.preprocess_packed_seqs(sanitized, mask)[0]
        model.language_model(input_ids=lm_sanitized, packed_seq_params=packed_params)

    expected_lm = qwen_utils.preprocess_packed_seqs(ids, mask)[0]
    assert torch.equal(model.language_model.embedding.seen_input_ids[0], ids)
    assert torch.equal(model.language_model.seen_lm_input_ids[0], expected_lm)


def test_stray_visual_tokens_restored_for_b1_cp2_packed_and_unpacked(monkeypatch):
    qwen_utils, packed_utils = _install_fake_bridge_modules(monkeypatch)
    # B=1, length=8 (divisible by 2*cp_size=4), cp_size=2, cp_rank=1.
    model = _FakeQwen3VL(cp_size=2, cp_rank=1)
    ids = torch.tensor([[10, VISION_START, IMAGE_PAD, 248054, 50, IMAGE_PAD, VIDEO_PAD, VISION_START]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    mm_types = torch.tensor([[0, 0, 1, 0, 0, 0, 0, 0]], dtype=torch.uint8)
    inputs = {
        "input_ids": ids,
        "attention_mask": mask,
        "mm_token_type_ids": mm_types,
    }
    packed_params = object()

    # Case 1: packed_seq_params is not None (B=1, CP=2 -> packed_cp_index).
    with sanitize_literal_visual_tokens_context(model, inputs) as geom_inputs:
        sanitized = geom_inputs["input_ids"]
        model.language_model.embedding(input_ids=sanitized, position_ids=None)
        cp_idx = packed_utils.get_packed_seq_cp_partition_indices(
            packed_params,
            total_tokens=sanitized.size(1),
            cp_size=2,
            cp_rank=1,
            device=sanitized.device,
        )
        lm_sanitized = sanitized.index_select(1, cp_idx).contiguous()
        model.language_model(input_ids=lm_sanitized, packed_seq_params=packed_params)

    expected_cp = ids.index_select(1, cp_idx).contiguous()
    assert torch.equal(model.language_model.seen_lm_input_ids[-1], expected_cp)

    # Case 2: packed_seq_params is None (BSHD, CP=2 -> split_data_cp_rank).
    with sanitize_literal_visual_tokens_context(model, inputs) as geom_inputs:
        sanitized = geom_inputs["input_ids"]
        model.language_model.embedding(input_ids=sanitized, position_ids=None)
        lm_sanitized = qwen_utils.split_data_cp_rank(sanitized, 2, 1, 1)
        model.language_model(input_ids=lm_sanitized, packed_seq_params=None)

    assert torch.equal(model.language_model.seen_lm_input_ids[-1], expected_cp)
