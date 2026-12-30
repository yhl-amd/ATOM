# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse Spark's verify head: the lossless (sampled) draft's probability-ratio
verify over request-owner row all-to-all without gathering the full vocab on
every rank (`MuseRowA2AVerifyHead`).

On a pure decode verify step of at least two requests under TP > 1 with one
forward DP rank, each rank computes its local-vocab-shard logits of the
scheduled rows (`MuseSparkLMHead.local_logits`) and the fused bf16 softcap
(`logits_kernel.muse_logits_bf16`), exchanges them so every rank holds the
whole vocab of the `ceil(batch_size / tp_size)` requests it owns, and runs
`ratio_verify` on those requests only; the ids and spec status are packed and
all-gathered back to every rank. It runs the same verify on logits within 1
bf16 ULP of the fp32 tanh reference: the same logits values, per-request
parameters, Philox step and noise streams feed the same verify kernels per
request as the full-vocab gather.

Every other step answers None, and `ModelRunner.run_lm_head` computes the
model's logits and verifies by the rejection sampler as usual (a greedy step,
a logprobs or structured-output request, a race verify, or a batch of one).

The scratch of the row exchange is cached per device and request shape, and
the ratio verify's own scratch is sized by `arm_ratio` from the armed
lossless draft's q store width (the arguments
`RejectionSampler.arm_ratio` takes).
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from aiter.dist.parallel_state import get_tp_group

from atom.model_engine.capabilities import forward_dp_size
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    ratio_verify,
    ratio_verify_scratch,
)
from atom.model_ops.verify_head import VerifyHead
from atom.model_ops.verify_ids import VerifyOutput
from atom.models.muse_spark.logits_kernel import muse_logits_bf16
from atom.sampling_params import SAMPLER_EPS
from atom.utils.forward_context import get_forward_context

_ROW_A2A_NUM_WARPS = 4
_ROW_A2A_PACK_DNS = [
    "n_total",
    "ids_len",
    "requests_per_rank",
    "n_valid",
    "anchor_shift",
]
_ROW_A2A_UNPACK_DNS = [
    "batch_size",
    "slots_per_req",
    "requests_per_rank",
    "gathered_stride",
    "ids_len",
    "n_id_blocks",
]


class _RowA2AScratch(NamedTuple):
    """A rank's buffers of one row all-to-all verify shape: the local
    requests' cumulative draft counts, the ratio verify's outputs, and the
    packed all-gather buffer with its geometry."""

    cu_local: torch.Tensor
    output_token_ids: torch.Tensor
    verify_outcome: torch.Tensor
    packed: torch.Tensor
    ids_len: int
    packed_len: int


@triton.jit(do_not_specialize=_ROW_A2A_PACK_DNS)
def _row_a2a_pack_kernel(
    ids_ptr,  # int32 [requests_per_rank, slots_per_req]
    outcome_ptr,  # int32 [3, requests_per_rank]
    packed_ptr,  # int32 [n_total] (padded to a 16-byte multiple)
    n_total,
    ids_len,
    requests_per_rank,
    n_valid,
    anchor_shift,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_total
    is_ids = offs < ids_len
    ids_v = tl.load(ids_ptr + offs, mask=is_ids, other=0)
    oi = offs - ids_len
    n_out = 3 * requests_per_rank
    is_out = (oi >= 0) & (oi < n_out)
    out_v = tl.load(outcome_ptr + oi, mask=is_out, other=0)
    anchor = (oi >= 2 * requests_per_rank) & ((oi - 2 * requests_per_rank) < n_valid)
    out_v = out_v + tl.where(anchor, anchor_shift, 0)
    val = tl.where(is_ids, ids_v, tl.where(is_out, out_v, 0))
    tl.store(packed_ptr + offs, val, mask=mask)


@triton.jit(do_not_specialize=_ROW_A2A_UNPACK_DNS)
def _row_a2a_unpack_kernel(
    gathered_ptr,  # int32 [tp * gathered_stride]
    ids_ptr,  # int32 [batch_size, slots_per_req]
    outcome_ptr,  # int32 [3, batch_size]
    batch_size,
    slots_per_req,
    requests_per_rank,
    gathered_stride,
    ids_len,
    n_id_blocks,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < n_id_blocks:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < batch_size * slots_per_req
        req = offs // slots_per_req
        slot = offs - req * slots_per_req
        rank = req // requests_per_rank
        loc = req - rank * requests_per_rank
        src = rank * gathered_stride + loc * slots_per_req + slot
        v = tl.load(gathered_ptr + src, mask=mask, other=0)
        tl.store(ids_ptr + offs, v, mask=mask)
    else:
        offs = (pid - n_id_blocks) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < 3 * batch_size
        row = offs // batch_size
        g = offs - row * batch_size
        rank = g // requests_per_rank
        loc = g - rank * requests_per_rank
        src = rank * gathered_stride + ids_len + row * requests_per_rank + loc
        v = tl.load(gathered_ptr + src, mask=mask, other=0)
        tl.store(outcome_ptr + offs, v, mask=mask)


def _take_requests(
    tensor: torch.Tensor, start: int, valid: int, total: int, pad_value
) -> torch.Tensor:
    """Requests ``[start, start + valid)`` of ``tensor`` as ``total`` rows,
    the rest padded with ``pad_value``."""
    if valid >= total:
        out = tensor[start : start + total]
        return out if out.is_contiguous() else out.contiguous()
    out = tensor.new_full((total,), pad_value)
    if valid > 0:
        out[:valid].copy_(tensor[start : start + valid])
    return out


def _take_filter(value, batch_size: int, start: int, valid: int, total: int, pad_value):
    """A per-request filter (a scalar or a tensor of at least ``batch_size``
    entries) for the ``total`` requests this rank owns."""
    if not isinstance(value, torch.Tensor):
        return value
    source = value[:batch_size] if value.shape[0] > batch_size else value
    return _take_requests(source, start, valid, total, pad_value)


def _registered_send_buffer(
    tp_group, batch_size: int, slots_per_req: int, vocab_shard: int
) -> torch.Tensor | None:
    """The registered IPC send buffer of this rank's local logits, or None
    where the all-to-all takes a plain tensor (TP 1, or no registered buffer;
    a shape aiter's all-to-all does not serve raises there)."""
    world_size = int(tp_group.world_size)
    if world_size <= 1:
        return None
    requests_per_rank = (batch_size + world_size - 1) // world_size
    total_rows = requests_per_rank * world_size * slots_per_req
    try:
        return tp_group.all_to_all_buffer((total_rows, vocab_shard), torch.bfloat16)
    except ValueError:
        return None


class MuseRowA2AVerifyHead(VerifyHead):
    """Muse Spark's request-owner row all-to-all ratio verify: each TP rank
    verifies the requests it owns over the whole vocabulary and the ranks
    agree on the ids (`ids_agree`). Greedy and unsupported steps answer None
    so the runner computes logits and verifies them as usual."""

    samples = False
    ids_agree = True
    scheduled_rows_only = True

    def __init__(self, model, config):
        self._model = model
        self._config = config
        # Row-exchange buffers per (device, requests_per_rank, slots_per_req,
        # steps), filled on first use.
        self._scratch_cache: dict[tuple, _RowA2AScratch] = {}
        # The ratio verify's scratch, sized by `arm_ratio` from the armed
        # lossless draft's q store width.
        self._ratio_scratch = None

    def arm_ratio(
        self,
        max_bs: int,
        num_spec_steps: int,
        vocab_size: int,
        logits_dtype: torch.dtype,
        device,
        *,
        spec,
        vocab_shard_counts: tuple[int, ...] = (1,),
        num_q_candidates: int | None = None,
    ) -> None:
        """Size the ratio verify's scratch from the armed draft's q width."""
        self._ratio_scratch = ratio_verify_scratch(
            max_bs,
            num_spec_steps,
            vocab_size,
            device,
            (1,),
            num_q_candidates,
        )

    def sample_token_ids(self, hidden: torch.Tensor):
        return None

    def samples_step(self, batch, spec, num_tokens: int) -> bool:
        return False

    def _verify_local_requests(
        self,
        hidden: torch.Tensor,
        batch_size: int,
        sampling,
        lossless,
        metadata,
    ) -> VerifyOutput | None:
        """This rank's verify of its owned requests, or None where a gate
        refuses the row path."""
        tp_group = get_tp_group()
        world_size = int(tp_group.world_size)
        lm_head = self._model.lm_head
        vocab_size = int(lm_head.num_embeddings)
        if (
            world_size <= 1
            or batch_size < 2
            or forward_dp_size(self._config) != 1
            or vocab_size % world_size
        ):
            return None
        rank = int(tp_group.rank_in_group)
        steps = int(metadata.num_spec_steps)
        slots_per_req = steps + 1
        num_tokens = batch_size * slots_per_req
        if (
            metadata.input_ids.shape[0] < num_tokens
            or metadata.cu_num_draft_tokens.shape[0] != batch_size
        ):
            return None
        step = lossless.verify_inputs(batch_size, sampling)
        if step.race is not None:
            return None
        vocab_shard = vocab_size // world_size
        local_logits = lm_head.local_logits(hidden)
        assert local_logits.dtype == torch.float32, local_logits.dtype
        assert local_logits.shape == (num_tokens, vocab_shard), (
            tuple(local_logits.shape),
            num_tokens,
            vocab_shard,
        )
        hf_config = self._model.config
        requests_per_rank = (batch_size + world_size - 1) // world_size
        rows_per_rank = requests_per_rank * slots_per_req
        anchor_shift = rank * rows_per_rank
        first_request = rank * requests_per_rank
        valid_requests = max(
            0, min(batch_size, first_request + requests_per_rank) - first_request
        )
        send_buffer = _registered_send_buffer(
            tp_group, batch_size, slots_per_req, vocab_shard
        )
        if send_buffer is not None:
            muse_logits_bf16(
                local_logits,
                hf_config.output_multiplier,
                hf_config.final_logit_softcapping,
                out=send_buffer[:num_tokens],
            )
            local_shards = tp_group.all_to_all(
                send_buffer, 0, -1, use_custom=True, registered=True
            ).unsqueeze(1)
        else:
            local_bf16 = muse_logits_bf16(
                local_logits,
                hf_config.output_multiplier,
                hf_config.final_logit_softcapping,
            )
            total_rows = rows_per_rank * world_size
            if local_bf16.shape[0] == total_rows and local_bf16.is_contiguous():
                send = local_bf16
            else:
                send = local_bf16.new_zeros((total_rows, vocab_shard))
                send[:num_tokens].copy_(local_bf16)
            local_shards = tp_group.all_to_all(send, 0, -1, use_custom=True).unsqueeze(
                1
            )

        ratio = step.ratio
        key = (str(hidden.device), requests_per_rank, slots_per_req, steps)
        scratch = self._scratch_cache.get(key)
        if scratch is None:
            ids_len = rows_per_rank
            packed_len = ((ids_len + 3 * requests_per_rank + 3) // 4) * 4
            int32_kwargs = {"dtype": torch.int32, "device": hidden.device}
            scratch = self._scratch_cache[key] = _RowA2AScratch(
                cu_local=torch.arange(1, requests_per_rank + 1, **int32_kwargs) * steps,
                output_token_ids=torch.empty(
                    (requests_per_rank, slots_per_req), **int32_kwargs
                ),
                verify_outcome=torch.empty((3, requests_per_rank), **int32_kwargs),
                packed=torch.empty((packed_len,), **int32_kwargs),
                ids_len=ids_len,
                packed_len=packed_len,
            )
        local_ratio = ratio._replace(
            q_row_base=_take_requests(
                ratio.q_row_base, first_request, valid_requests, requests_per_rank, -1
            ),
            noise_stream_ids=_take_requests(
                ratio.noise_stream_ids,
                first_request,
                valid_requests,
                requests_per_rank,
                0,
            ),
            temperatures=_take_requests(
                ratio.temperatures,
                first_request,
                valid_requests,
                requests_per_rank,
                SAMPLER_EPS,
            ),
            top_ks=_take_filter(
                ratio.top_ks,
                batch_size,
                first_request,
                valid_requests,
                requests_per_rank,
                0,
            ),
            top_ps=_take_filter(
                ratio.top_ps,
                batch_size,
                first_request,
                valid_requests,
                requests_per_rank,
                1.0,
            ),
            scratch=self._ratio_scratch,
        )
        local_input_ids = _take_requests(
            metadata.input_ids,
            anchor_shift,
            valid_requests * slots_per_req,
            rows_per_rank,
            0,
        )
        ratio_verify(
            scratch.output_token_ids,
            scratch.verify_outcome,
            scratch.cu_local,
            local_input_ids,
            local_shards,
            local_ratio,
            steps,
        )
        block = 256
        _row_a2a_pack_kernel[(triton.cdiv(scratch.packed_len, block),)](
            scratch.output_token_ids,
            scratch.verify_outcome,
            scratch.packed,
            scratch.packed_len,
            scratch.ids_len,
            requests_per_rank,
            valid_requests,
            anchor_shift,
            BLOCK=block,
            num_warps=_ROW_A2A_NUM_WARPS,
        )
        gathered = tp_group.all_gather(scratch.packed, dim=0, use_custom=True)
        full_ids = torch.empty(
            (batch_size, slots_per_req), dtype=torch.int32, device=hidden.device
        )
        full_outcome = torch.empty(
            (3, batch_size), dtype=torch.int32, device=hidden.device
        )
        n_id_blocks = triton.cdiv(batch_size * slots_per_req, block)
        n_out_blocks = triton.cdiv(3 * batch_size, block)
        _row_a2a_unpack_kernel[(n_id_blocks + n_out_blocks,)](
            gathered,
            full_ids,
            full_outcome,
            batch_size,
            slots_per_req,
            requests_per_rank,
            scratch.packed_len,
            scratch.ids_len,
            n_id_blocks,
            BLOCK=block,
            num_warps=_ROW_A2A_NUM_WARPS,
        )
        return VerifyOutput(full_ids, full_outcome)

    def _verify_ratio(self, hidden, batch_size, sampling, lossless):
        metadata = get_forward_context().spec_decode_metadata
        return self._verify_local_requests(
            hidden, batch_size, sampling, lossless, metadata
        )


__all__ = ["MuseRowA2AVerifyHead"]
