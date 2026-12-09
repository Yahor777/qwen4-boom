#!/usr/bin/env python3
"""Layer-0 teacher/student MoE distillation primitives.

The teacher path uses original checkpoint tensors fetched by HTTP range reads.
It is intentionally a layer-level feasibility screen: downstream propagation,
PLE, final logits and end-to-end quality are outside this module.
"""
from __future__ import annotations

import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from qwen4_range import HfRangeReader, REVISION

try:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer
except Exception as exc:  # pragma: no cover - dependency error path
    raise RuntimeError("transformers with Qwen4Exp support is required") from exc

HIDDEN = 2048
HC_COUNT = 4
TOP_K = 8
NUM_EXPERTS = 256
INTERMEDIATE = 512
LAYER0_PREFIX = "model.language_model.layers.0."
EMBED = "model.language_model.embed_tokens.weight"


def build_text_config(config_json: str | Path) -> Qwen4ExpTextConfig:
    raw = json.loads(Path(config_json).read_text())["text_config"]
    allowed = set(inspect.signature(Qwen4ExpTextConfig.__init__).parameters)
    kwargs = {k: v for k, v in raw.items() if k in allowed}
    cfg = Qwen4ExpTextConfig(**kwargs)
    if cfg.hidden_size != HIDDEN or cfg.num_experts != NUM_EXPERTS or cfg.num_experts_per_tok != TOP_K:
        raise ValueError("unexpected Qwen4 MoE dimensions")
    return cfg


def ensure_config(reader: HfRangeReader) -> Path:
    return reader.fetch_small_file("config.json")


def load_layer0_nonexpert(reader: HfRangeReader, config: Qwen4ExpTextConfig) -> Qwen4ExpTextDecoderLayer:
    torch.manual_seed(0)
    layer = Qwen4ExpTextDecoderLayer(config, 0).float().eval()
    state = layer.state_dict()
    loaded = {}
    missing = []
    for key, current in state.items():
        if ".experts." in key:
            continue
        tensor = reader.read_tensor(LAYER0_PREFIX + key).float()
        if tuple(tensor.shape) != tuple(current.shape):
            raise ValueError(f"shape mismatch for {key}: {tuple(tensor.shape)} != {tuple(current.shape)}")
        loaded[key] = tensor
    layer.load_state_dict(loaded, strict=False)
    for param in layer.parameters():
        param.requires_grad_(False)
    return layer


def manual_mlp_input(layer: Qwen4ExpTextDecoderLayer, inputs_embeds: torch.Tensor, **layer_kwargs) -> torch.Tensor:
    """Reproduce the first half of Qwen4ExpTextDecoderLayer through MLP input.

    Layer 0 has no PLE and is linear-attention, so position embeddings and the
    full-attention mask are unused.  The input is the embedding output repeated
    over hc_count hyper-connection lanes.
    """
    hidden_states = inputs_embeds.repeat(1, 1, layer.attn_hyper_connection.hc_count)
    mixed_input, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
    attn_output = layer.linear_attn(mixed_input, cache_params=None, attention_mask=None, **layer_kwargs)
    injection = attn_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)
    mlp_input, _mlp_hyper, _mlp_inject = layer.mlp_hyper_connection(hidden_states)
    return mlp_input


def embedding_lookup(reader: HfRangeReader, token_ids: torch.Tensor) -> torch.Tensor:
    unique = sorted(torch.unique(token_ids.cpu()).tolist())
    rows = reader.read_tensor(EMBED, rows=unique).float()
    pos = {token_id: i for i, token_id in enumerate(unique)}
    flat = token_ids.cpu().reshape(-1).tolist()
    gathered = rows[torch.tensor([pos[int(x)] for x in flat], dtype=torch.long)]
    return gathered.reshape(tuple(token_ids.shape) + (HIDDEN,))


def router_probs(x: torch.Tensor, router_weight: torch.Tensor) -> torch.Tensor:
    return F.softmax(F.linear(x, router_weight), dim=-1, dtype=torch.float32)


def topk_from_probs(probs: torch.Tensor, top_k: int = TOP_K) -> tuple[torch.Tensor, torch.Tensor]:
    values, indices = torch.topk(probs, top_k, dim=-1)
    values = values / values.sum(dim=-1, keepdim=True)
    return values, indices


def shared_forward(x: torch.Tensor, shared: dict[str, torch.Tensor], shared_gate: torch.Tensor) -> torch.Tensor:
    y = F.linear(F.silu(F.linear(x, shared["gate_proj.weight"])) * F.linear(x, shared["up_proj.weight"]), shared["down_proj.weight"])
    return torch.sigmoid(F.linear(x, shared_gate)) * y


def experts_forward_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    weights: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    lora_a: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted sum of expert outputs.

    positions are local row positions in gate_up/down, not original expert ids.
    This loop intentionally mirrors the simple reference expert implementation;
    it is not a production runtime.
    """
    final = torch.zeros_like(x)
    active = torch.unique(positions.detach()).tolist()
    for pos in active:
        pos = int(pos)
        token_idx, slot = torch.where(positions == pos)
        if token_idx.numel() == 0:
            continue
        current = x[token_idx]
        gate, up = F.linear(current, gate_up[pos]).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        out = F.linear(hidden, down[pos])
        if lora_a is not None and lora_b is not None:
            out = out + (hidden @ lora_a[pos].transpose(0, 1)) @ lora_b[pos].transpose(0, 1)
        out = out * weights[token_idx, slot, None]
        final.index_add_(0, token_idx, out)
    return final


@dataclass
class TeacherBatch:
    x: torch.Tensor
    y: torch.Tensor
    probs: torch.Tensor
    top_indices: torch.Tensor
    top_values: torch.Tensor


class ReducedMoeStudent(nn.Module):
    def __init__(
        self,
        selected_experts: Sequence[int],
        expert_positions: dict[int, int],
        teacher_router: torch.Tensor,
        teacher_gate_up: torch.Tensor,
        teacher_down: torch.Tensor,
        shared: dict[str, torch.Tensor],
        shared_gate: torch.Tensor,
        lora_rank: int = 8,
    ):
        super().__init__()
        self.expert_ids = [int(x) for x in selected_experts]
        self.num_experts = len(self.expert_ids)
        positions = torch.tensor([expert_positions[e] for e in self.expert_ids], dtype=torch.long)
        self.router_weight = nn.Parameter(teacher_router[self.expert_ids].clone())
        self.gate_up = nn.Parameter(teacher_gate_up[positions].clone())
        self.down = nn.Parameter(teacher_down[positions].clone())
        # Standard LoRA init: non-zero A, zero B.  Zero-initializing both is an
        # exact saddle point and would make adapter training vacuous.
        lora_generator = torch.Generator().manual_seed(20261209 + self.num_experts)
        self.lora_a = nn.Parameter(torch.randn(self.num_experts, lora_rank, INTERMEDIATE, generator=lora_generator) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(self.num_experts, HIDDEN, lora_rank))
        self.register_buffer("shared_gate_proj", shared["gate_proj.weight"].clone())
        self.register_buffer("shared_up_proj", shared["up_proj.weight"].clone())
        self.register_buffer("shared_down_proj", shared["down_proj.weight"].clone())
        self.register_buffer("shared_gate_weight", shared_gate.clone())

    def router(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = router_probs(x, self.router_weight)
        values, positions = topk_from_probs(probs, TOP_K)
        return probs, values, positions

    def forward_experts(self, x: torch.Tensor, positions: torch.Tensor, weights: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
        return experts_forward_positions(
            x,
            positions,
            weights,
            self.gate_up,
            self.down,
            self.lora_a if use_lora else None,
            self.lora_b if use_lora else None,
        )

    def shared(self, x: torch.Tensor) -> torch.Tensor:
        return shared_forward(
            x,
            {
                "gate_proj.weight": self.shared_gate_proj,
                "up_proj.weight": self.shared_up_proj,
                "down_proj.weight": self.shared_down_proj,
            },
            self.shared_gate_weight,
        )

    def forward(self, x: torch.Tensor, use_lora: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        probs, values, positions = self.router(x)
        out = self.forward_experts(x, positions, values, use_lora=use_lora) + self.shared(x)
        return out, probs, positions, values


def inverse_expert_positions(expert_ids: Sequence[int]) -> dict[int, int]:
    return {int(expert): i for i, expert in enumerate(expert_ids)}


def teacher_forward(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    loaded_expert_ids: Sequence[int],
    shared: dict[str, torch.Tensor],
    shared_gate: torch.Tensor,
) -> TeacherBatch:
    probs = router_probs(x, router_weight)
    values, original_indices = topk_from_probs(probs, TOP_K)
    inverse = inverse_expert_positions(loaded_expert_ids)
    missing = sorted(set(original_indices.reshape(-1).tolist()) - set(inverse))
    if missing:
        raise ValueError(f"teacher activated experts not loaded: {missing[:10]}")
    mapper = torch.full((NUM_EXPERTS,), -1, dtype=torch.long)
    for original, local in inverse.items():
        mapper[original] = local
    positions = mapper[original_indices.reshape(-1)].reshape(original_indices.shape)
    routed = experts_forward_positions(x, positions, values, gate_up, down)
    return TeacherBatch(x=x, y=routed + shared_forward(x, shared, shared_gate), probs=probs, top_indices=original_indices, top_values=values)


def conditional_teacher_probs(teacher_probs: torch.Tensor, expert_ids: Sequence[int]) -> torch.Tensor:
    cols = teacher_probs[:, list(expert_ids)]
    return cols / cols.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def router_kl(student_probs: torch.Tensor, teacher_conditional: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    return (teacher_conditional * (torch.log(teacher_conditional + eps) - torch.log(student_probs + eps))).sum(dim=-1).mean()


def load_balance_loss(student_probs: torch.Tensor) -> torch.Tensor:
    mean_probs = student_probs.mean(dim=0)
    return student_probs.shape[-1] * torch.sum(mean_probs * mean_probs)


def evaluate_student(
    student: ReducedMoeStudent,
    batch: TeacherBatch,
    domain_slices: dict[str, slice],
    use_lora: bool = True,
    return_tokenwise: bool = False,
) -> dict:
    with torch.no_grad():
        out, probs, positions, values = student(batch.x, use_lora=use_lora)
        diff2 = ((out - batch.y) ** 2).mean(dim=-1)
        teacher_cond = conditional_teacher_probs(batch.probs, student.expert_ids)
        kl_per = (teacher_cond * (torch.log(teacher_cond + 1e-12) - torch.log(probs + 1e-12))).sum(dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
        effective = torch.exp(entropy)
        survivor_mass = batch.probs[:, student.expert_ids].sum(dim=-1)
        survivor_set = torch.tensor(student.expert_ids, dtype=torch.long)
        top8_is_survivor = (batch.top_indices.unsqueeze(2) == survivor_set.unsqueeze(0).unsqueeze(0)).any(dim=2)
        top8_survivor_weight = (batch.top_values * top8_is_survivor.float()).sum(dim=1)
        teacher_top1 = batch.top_indices[:, 0]
        teacher_top1_survives = torch.tensor([int(t) in student.expert_ids for t in teacher_top1.tolist()], dtype=torch.bool)
        student_top1_original = torch.tensor([student.expert_ids[int(i)] for i in positions[:, 0].tolist()], dtype=torch.long)
        conditional_agree = (student_top1_original[teacher_top1_survives] == teacher_top1[teacher_top1_survives]).float().mean().item() if teacher_top1_survives.any() else float("nan")
        expert_map = torch.tensor(student.expert_ids, dtype=torch.long)
        student_original_topk = expert_map[positions.reshape(-1)].reshape(positions.shape)
        teacher_selected_overlap = (batch.top_indices.unsqueeze(2) == student_original_topk.unsqueeze(1)).any(dim=2)
        overlap_per_token = teacher_selected_overlap.sum(dim=1).float()
        # Qwen4 uses renormalized top-k expert weights.  Captured mass must
        # therefore sum normalized teacher top-k weights, not the diffuse full
        # softmax probabilities of the selected experts.
        teacher_mass_captured = (batch.top_values * teacher_selected_overlap.float()).sum(dim=1)
        usage = torch.zeros(student.num_experts)
        for pos in positions.reshape(-1).tolist():
            usage[int(pos)] += 1
        zero_mse_per_token = (batch.y**2).mean(dim=-1)
        result = {
            "output_mse_mean": float(diff2.mean()),
            "zero_output_mse_mean": float(zero_mse_per_token.mean()),
            "output_mse_over_zero_baseline": float(diff2.mean() / zero_mse_per_token.mean().clamp_min(1e-30)),
            "output_mse_median": float(diff2.median()),
            "output_mse_p90": float(torch.quantile(diff2, 0.9)),
            "output_mse_max": float(diff2.max()),
            "router_kl_mean": float(kl_per.mean()),
            "router_entropy_mean": float(entropy.mean()),
            "effective_experts_mean": float(effective.mean()),
            "teacher_survivor_mass_mean": float(survivor_mass.mean()),
            "teacher_top8_survivor_weight_mean": float(top8_survivor_weight.mean()),
            "teacher_top8_survivor_weight_min": float(top8_survivor_weight.min()),
            "teacher_survivor_mass_min": float(survivor_mass.min()),
            "top1_agreement_conditional": float(conditional_agree),
            "top8_overlap_mean": float((overlap_per_token / 8.0).mean()),
            "teacher_mass_captured_by_student_top8_mean": float(teacher_mass_captured.mean()),
            "teacher_mass_captured_by_student_top8_min": float(teacher_mass_captured.min()),
            "usage_max_share": float((usage / usage.sum().clamp_min(1)).max()),
            "usage_active_experts": int((usage > 0).sum()),
            "domains": {},
        }
        for domain, sl in domain_slices.items():
            result["domains"][domain] = {
                "output_mse_mean": float(diff2[sl].mean()),
                "router_kl_mean": float(kl_per[sl].mean()),
                "teacher_survivor_mass_mean": float(survivor_mass[sl].mean()),
                "teacher_top8_survivor_weight_mean": float(top8_survivor_weight[sl].mean()),
                "effective_experts_mean": float(effective[sl].mean()),
                "top8_overlap_mean": float((overlap_per_token[sl] / 8.0).mean()),
                "teacher_mass_captured_by_student_top8_mean": float(teacher_mass_captured[sl].mean()),
            }
        if return_tokenwise:
            result["tokenwise"] = {
                "output_mse": diff2.tolist(),
                "router_kl": kl_per.tolist(),
                "router_entropy": entropy.tolist(),
                "effective_experts": effective.tolist(),
                "teacher_survivor_mass": survivor_mass.tolist(),
                "teacher_top8_survivor_weight": top8_survivor_weight.tolist(),
                "top8_overlap": (overlap_per_token / 8.0).tolist(),
                "teacher_mass_captured_by_student_top8": teacher_mass_captured.tolist(),
            }
        return result


def cyclic_batch_indices(permutation: torch.Tensor, start: int, count: int) -> torch.Tensor:
    positions = (torch.arange(start, start + count) % len(permutation)).to(torch.long)
    return permutation[positions]


def train_student(
    student: ReducedMoeStudent,
    train_batch: TeacherBatch,
    validation_batch: TeacherBatch,
    domain_slices_train: dict[str, slice],
    domain_slices_val: dict[str, slice],
    mode: str,
    expert_train_mode: str = "lora",
    epochs: int = 8,
    steps_per_epoch: int = 4,
    batch_tokens: int = 224,
    lr: float = 3e-4,
    router_kl_coef: float = 0.01,
    load_balance_coef: float = 0.001,
    seed: int = 20261209,
) -> dict:
    torch.manual_seed(seed)
    for p in student.parameters():
        p.requires_grad_(False)
    params = []
    if mode in {"router", "combined"}:
        student.router_weight.requires_grad_(True)
        params.append(student.router_weight)
    if mode in {"output", "combined"}:
        if expert_train_mode == "full":
            student.gate_up.requires_grad_(True)
            student.down.requires_grad_(True)
            params.extend([student.gate_up, student.down])
        elif expert_train_mode == "lora":
            student.lora_a.requires_grad_(True)
            student.lora_b.requires_grad_(True)
            params.extend([student.lora_a, student.lora_b])
        elif expert_train_mode != "freeze":
            raise ValueError(f"unknown expert_train_mode={expert_train_mode}")
    if not params:
        raise ValueError("mode leaves no trainable parameters")
    opt = torch.optim.AdamW(params, lr=lr)
    x = train_batch.x
    y = train_batch.y
    teacher_cond = conditional_teacher_probs(train_batch.probs, student.expert_ids)
    n = x.shape[0]
    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    history = []
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(seed + epoch)
        permutation = torch.randperm(n, generator=generator)
        for _step in range(steps_per_epoch):
            start = (_step * batch_tokens) % n
            idx = cyclic_batch_indices(permutation, start, batch_tokens)
            xb = x[idx]
            yb = y[idx]
            tb = teacher_cond[idx]
            out, probs, positions, values = student(xb, use_lora=True)
            mse = ((out - yb) ** 2).mean()
            kl = router_kl(probs, tb)
            lb = load_balance_loss(probs)
            if mode == "router":
                # Survivor-conditioned KL is exactly/near zero at row-copy initialization
                # by construction.  Router-only adaptation is therefore meaningful only
                # when trained through the output objective; KL remains a diagnostic.
                loss = mse + load_balance_coef * lb
            elif mode == "output":
                loss = mse
            else:
                loss = mse + router_kl_coef * kl + load_balance_coef * lb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            outv, probsv, _pos, _val = student(validation_batch.x, use_lora=True)
            msev = ((outv - validation_batch.y) ** 2).mean()
            klv = router_kl(probsv, conditional_teacher_probs(validation_batch.probs, student.expert_ids))
            lbv = load_balance_loss(probsv)
            if mode == "router":
                val_loss = msev + load_balance_coef * lbv
            elif mode == "output":
                val_loss = msev
            else:
                val_loss = msev + router_kl_coef * klv + load_balance_coef * lbv
        item = {"epoch": epoch, "train_loss": float(loss.detach()), "val_loss": float(val_loss), "val_mse": float(msev), "val_router_kl": float(klv)}
        history.append(item)
        if float(val_loss) < best["val_loss"]:
            best = {"val_loss": float(val_loss), "epoch": epoch, "state": None}
    # Validation is diagnostic only.  The user protocol forbids validation-based
    # parameter/threshold selection, so the fixed pre-registered final epoch is
    # used even when an earlier validation checkpoint looks better.
    return {"history": history, "best": {"val_loss": best["val_loss"], "epoch": best["epoch"]}, "checkpoint_selection": "fixed_final_epoch_validation_diagnostic_only"}
