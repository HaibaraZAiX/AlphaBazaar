#!/usr/bin/env python3
"""V4 Clean Unified Entity-Transformer Policy (`V4Policy`).

Replaces legacy `model.py` + `midgame_env.py` monkey-patches with a single clean, textbook
Pre-LN Transformer architecture designed for multi-hero, cross-patch pretraining and RL:

  1. Single Unified Trunk (`split=False`):
     One Pre-LN Transformer (RMSNorm + QK-Norm + Multi-Head SDPA with 10-class Shaw spatial
     relation bias + SwiGLU FFN) handles ALL decision kinds (shop, encounter, event, levelup,
     monster, loot, target/sell_row). No duplicated `econ` trunk, no batch fragmentation.
  2. No External `BoardContext`:
     Removes the bolted-on 3-layer 128d `BoardContext` pre-encoder and its `_s20_hero_patched`
     monkey-patch. All 56 entity extra features (`ent_x`, including economic `XR[9]` AND combat
     growth `XC[19]`) enter `entity_in` directly so the main Transformer performs native lineup
     cross-attention across all layers.
  3. Clean Normalized Token Projections:
     Global, Entity, and Option tokens each map through a single linear projection + RMSNorm
     (with optional BC unobserved-column zeroing for zero-shift BC -> RL transfer).
  4. Separated Card AST vs Encounter ID Embeddings:
     - Keeps the proven ID-free `PlacementCardEncoder` (shared across entities, offers, and
       dynamic-PK pool cards; supports detached `pool_table` during RL training).
     - Uses a compact dedicated `enc_emb(vocab, enc_dim=64)` solely for `opt_enc` (replacing the
       misused 454K `card(vocab, 128)` table), with optional `enc_dropout` for RL patch robustness.
  5. Native Sell-Target (`sell_row` / `ent_sold` / `opt_ent`) Support:
     Built directly into `entity_in` and `option_in` via zero-initialized target-entity gather
     (no `midgame_env.py` monkey-patching, no separate `sell_lora` adapter).
  6. Dynamic-`PK` Encounter Pool Encoding:
     Reads `header["PK"]` dynamically (works seamlessly with current `PK=16` and future `PK=48`),
     with both share-weighted pool mean and board-conditioned pool attention (`conditional_pool`).
  7. Proven RL Credit & Readout Heads:
     Factorized action logits (`kind_gate`), stage readout (`stage_logit`), `target_prior`,
     scalar `V(s)`, 51-bin HL-Gauss `return_head`, Afterstate `Q(s, o) = sg(V) + after(h_opt)`,
     and built-in `critic_trunk_scale` gradient scaling.
"""
import inspect
import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_RL_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl"))
if _RL_DIR not in sys.path:
    sys.path.insert(0, _RL_DIR)

from action_factorization import factorized_logits  # noqa: E402
from conditional_pool import attention_delta  # noqa: E402
from model import PlacementCardEncoder, Policy as LegacyPolicy, stage_readout  # noqa: E402


def multihead_pool_attention_delta(
    pcards: torch.Tensor,
    pw: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """Vectorized multi-head conditional pool attention delta via torch.einsum (zero 5D intermediate).

    Args:
        pcards: [B, O, PK, p_dim]
        pw:     [B, O, PK]
        q:      [B, H, p_dim]
    Returns:
        [B, O, H * p_dim] FP32 tensor. Zero-mass (pw == 0) options yield exact 0.0 (and exact 0 grad).
    """
    if (
        pcards.ndim != 4
        or pw.shape != pcards.shape[:-1]
        or q.ndim != 3
        or q.shape[0] != pcards.shape[0]
        or q.shape[2] != pcards.shape[3]
    ):
        raise ValueError(
            f"invalid multihead conditional pool geometry: "
            f"pcards={tuple(pcards.shape)}, pw={tuple(pw.shape)}, q={tuple(q.shape)}"
        )
    B, O, _, p_dim = pcards.shape
    H = q.shape[1]
    pcards_f = pcards.float()
    pw_f = pw.float()
    q_f = q.float()
    valid = pw_f > 0  # [B, O, PK]
    mass = pw_f.sum(dim=-1, keepdim=True)  # [B, O, 1]
    log_w = torch.where(valid, pw_f.clamp(min=1e-8), torch.ones_like(pw_f)).log()  # [B, O, PK]
    scores = torch.einsum("bopd,bhd->bhop", pcards_f, q_f) / math.sqrt(p_dim)  # [B, H, O, PK]
    valid_h = valid[:, None, :, :]  # [B, 1, O, PK]
    logits = (scores + log_w[:, None, :, :]).masked_fill(~valid_h, -1e9)
    cond = torch.softmax(logits, dim=-1) * valid_h.to(logits.dtype) * mass[:, None, :, :]
    diff = cond - pw_f[:, None, :, :]  # [B, H, O, PK]
    return torch.einsum("bhop,bopd->bohd", diff, pcards_f).reshape(B, O, H * p_dim)


def expand_pool_attention_state_dict(
    sd: dict,
    policy: "V4Policy",
    seed: int = 42,
) -> tuple[dict, bool]:
    """Deterministic zero-step-0-perturbation surgery expanding 1-head pool attention to H heads / [summary, g_tok].

    Copies legacy Head-0 `summary` query weights/bias and Head-0 `pool_residual` weights verbatim,
    zero-initializes Head-0 `g_tok` query columns and Heads 1..H-1 `pool_residual` columns so step-0
    logits are identical to the legacy 1-head policy, and initializes Heads 1..H-1 `pool_query`
    weights with deterministic orthogonal(gain=0.5) so they wake up cleanly on step 1.
    """
    out = dict(sd)
    if (
        not getattr(policy, "conditional_pool", False)
        or getattr(policy, "pool_query", None) is None
        or getattr(policy, "pool_residual", None) is None
    ):
        return out, False
    req = ("pool_query.weight", "pool_query.bias", "pool_residual.weight")
    if not all(k in out for k in req):
        return out, False

    old_q_w = out["pool_query.weight"]
    old_q_b = out["pool_query.bias"]
    old_r_w = out["pool_residual.weight"]
    tgt_q_w = policy.pool_query.weight
    tgt_q_b = policy.pool_query.bias
    tgt_r_w = policy.pool_residual.weight

    if (
        tuple(old_q_w.shape) == tuple(tgt_q_w.shape)
        and tuple(old_q_b.shape) == tuple(tgt_q_b.shape)
        and tuple(old_r_w.shape) == tuple(tgt_r_w.shape)
    ):
        return out, False

    d = int(policy.d)
    p_dim = int(policy.card_dim + 8)
    H = int(policy.pool_attn_heads)
    q_in_dim = int(tgt_q_w.shape[1])

    assert tuple(old_q_w.shape) == (p_dim, d), (
        f"expand_pool_attention_state_dict expects legacy pool_query.weight {(p_dim, d)}, got {tuple(old_q_w.shape)}"
    )
    assert tuple(old_q_b.shape) == (p_dim,), (
        f"expand_pool_attention_state_dict expects legacy pool_query.bias {(p_dim,)}, got {tuple(old_q_b.shape)}"
    )
    assert tuple(old_r_w.shape) == (d, p_dim), (
        f"expand_pool_attention_state_dict expects legacy pool_residual.weight {(d, p_dim)}, got {tuple(old_r_w.shape)}"
    )
    assert tuple(tgt_q_w.shape) == (H * p_dim, q_in_dim) and q_in_dim in (d, 2 * d), (
        f"Unexpected target pool_query.weight shape {tuple(tgt_q_w.shape)}"
    )
    assert tuple(tgt_r_w.shape) == (d, H * p_dim), (
        f"Unexpected target pool_residual.weight shape {tuple(tgt_r_w.shape)}"
    )

    with torch.no_grad():
        new_q_w = torch.zeros(tgt_q_w.shape, dtype=old_q_w.dtype)
        new_q_b = torch.zeros(tgt_q_b.shape, dtype=old_q_b.dtype)
        # Head 0 summary columns copied verbatim; Head 0 g_tok columns ([:p_dim, d:]) stay exact 0.0
        new_q_w[:p_dim, :d].copy_(old_q_w.detach().cpu())
        new_q_b[:p_dim].copy_(old_q_b.detach().cpu())
        if H > 1:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            extra_q = torch.empty(((H - 1) * p_dim, q_in_dim), dtype=torch.float32)
            nn.init.orthogonal_(extra_q, gain=0.5, generator=gen)
            new_q_w[p_dim:, :].copy_(extra_q.to(dtype=old_q_w.dtype))
            new_q_b[p_dim:].zero_()

        new_r_w = torch.zeros(tgt_r_w.shape, dtype=old_r_w.dtype)
        # Head 0 residual columns copied verbatim; Heads 1..H-1 residual columns stay exact 0.0
        new_r_w[:, :p_dim].copy_(old_r_w.detach().cpu())

    out["pool_query.weight"] = new_q_w
    out["pool_query.bias"] = new_q_b
    out["pool_residual.weight"] = new_r_w
    return out, True


ENT_CUSTOM_DIM: int = 8  # [ORIGIN: DERIVED — wire schema matching EnvServer.cs:2427-2428 --universal-custom-obs per-entity features]
GLOBAL_SYMLOG_DIM: int = 5  # [ORIGIN: DERIVED — wire schema matching EnvServer.cs:2427-2428 --universal-custom-obs global symlog features]

PARADIGM_INPUT_KEYS: frozenset[str] = frozenset({
    "liquidate_row_embed",
    "liq_target_ent_embed",
    "liq_staged_ent_embed",
    "opt_bound_ent_in.weight",
    "opt_bound_ent_in.bias",
})

UNIVERSAL_CUSTOM_OBS_KEYS: frozenset[str] = frozenset({
    "entity_custom_in.weight",
    "entity_custom_in.bias",
    "global_symlog_in.weight",
    "global_symlog_in.bias",
})


def load_state_dict_with_paradigm_warmstart(
    policy: "V4Policy",
    sd: dict,
    *,
    extra_allowed_missing_prefixes: tuple[str, ...] = (),
) -> list[str]:
    """Audited warm-start loader for V4Policy with zero-init paradigm/custom-obs adapters.

    Preconditions:
      - `sd` contains weights matching `policy` except for newly enabled `PARADIGM_INPUT_KEYS`
        (when `policy.paradigm_inputs`), `UNIVERSAL_CUSTOM_OBS_KEYS` (when `policy.universal_custom_obs`),
        or `extra_allowed_missing_prefixes`.
    Fails loudly (`RuntimeError`) on any unexpected key, disallowed missing key, or non-zero new adapter param.
    """
    allowed_exact: set[str] = set()
    if bool(getattr(policy, "paradigm_inputs", False)):
        allowed_exact.update(PARADIGM_INPUT_KEYS)
    if bool(getattr(policy, "universal_custom_obs", False)):
        allowed_exact.update(UNIVERSAL_CUSTOM_OBS_KEYS)
    incomp = policy.load_state_dict(sd, strict=False)
    missing = list(incomp.missing_keys)
    unexpected = list(incomp.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"Unexpected state_dict keys during V4Policy warm-start: {unexpected}")
    bad_missing = [
        k for k in missing
        if k not in allowed_exact
        and not any(k.startswith(pfx) for pfx in extra_allowed_missing_prefixes)
    ]
    if bad_missing:
        raise RuntimeError(f"Disallowed missing state_dict keys during V4Policy warm-start: {bad_missing}")
    live_sd = policy.state_dict()
    for k in missing:
        if k in allowed_exact:
            if not bool((live_sd[k] == 0).all()):
                raise RuntimeError(f"Warm-start invariant violated: newly initialized {k} is not exact zero")
    return missing


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale: float):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out * ctx.scale, None


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.d,), self.weight.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        if hidden is None:
            # Standard SwiGLU 8/3 * d rounded to multiple of 64 (matches 4*d GELU param count)
            hidden = int(((8 * d) // 3 + 63) // 64 * 64)
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2))


class PreLNBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, SDPA + float attention bias, and SwiGLU FFN."""

    def __init__(self, d: int, heads: int, qk_norm: bool = True, ffn_hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0, f"d={d} must be divisible by heads={heads}"
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.qk_norm = qk_norm
        self.dropout = float(dropout)

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        if qk_norm:
            self.q_norm = RMSNorm(self.hd)
            self.k_norm = RMSNorm(self.hd)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, hidden=ffn_hidden, dropout=dropout)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        attn_drop = self.dropout if (self.training and self.dropout > 0.0) else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=attn_drop)
        x = x + self.resid_drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class V4Policy(nn.Module):
    """Clean unified Pre-LN Entity-Transformer Policy for The Bazaar (V4)."""

    RELATIONS = LegacyPolicy.RELATIONS  # 10 spatial relation classes

    def __init__(
        self,
        header: dict,
        d: int = 256,
        layers: int = 6,
        heads: int = 4,
        card_dim: int = 128,
        enc_dim: int = 64,
        card_struct: tuple = (538, 7, 24, 3),
        qk_norm: bool = True,
        ffn_hidden: Optional[int] = None,
        return_bins: int = 51,
        after_critic: bool = True,
        conditional_pool: bool = True,
        stage_actor: bool = True,
        factorized_actions: bool = True,
        input_masks: bool = True,
        patch_embedding: bool = True,
        enc_dropout: float = 0.0,
        dropout: float = 0.0,
        input_norm: bool = False,
        critic_trunk_scale: float = 1.0,
        num_patches: int = 1,
        default_patch_idx: int = 0,
        critic_act: str = "tanh",
        critic_priv_dim: int = 0,
        dual_value_heads: bool = False,
        hl_gauss_main_v: bool = False,
        v_daily_min: float = -4.0,
        v_daily_max: float = 12.0,
        v_daily_bins: int = 51,
        ten_win_bonus: float = 4.0,
        centered_dueling_q: bool = False,
        pool_attn_heads: int = 1,
        pool_query_use_global: bool = False,
        paradigm_inputs: Optional[bool] = None,
        universal_custom_obs: Optional[bool] = None,
    ):
        super().__init__()
        self.G = int(header["G"])
        self.F = int(header["F"])
        self.X = int(header.get("X", 0))
        self.XE = int(header.get("XE", 0))
        self.PL = int(header.get("PL", 0))
        self.PK = int(header.get("PK", 0))
        self.base_vocab = int(header["vocab"])
        self.num_patches = int(num_patches)
        self.default_patch_idx = int(default_patch_idx)
        assert self.num_patches >= 1, f"num_patches must be >= 1, got {self.num_patches}"
        assert 0 <= self.default_patch_idx < self.num_patches, (
            f"default_patch_idx={self.default_patch_idx} out of [0, {self.num_patches})"
        )
        self.card_struct = tuple(int(x) for x in card_struct)
        self.d = int(d)
        self.heads = int(heads)
        self.card_dim = int(card_dim)
        self.enc_dim = int(enc_dim)
        self.enc_dropout = float(enc_dropout)
        self.dropout = float(dropout)
        self.input_norm = bool(input_norm)
        self.critic_trunk_scale = float(critic_trunk_scale)
        self.critic_act = str(critic_act)
        assert self.critic_act in ("tanh", "rmsnorm_silu"), f"Unknown critic_act={self.critic_act}"
        self.critic_priv_dim = int(critic_priv_dim)
        self.input_masks = bool(input_masks)
        self.conditional_pool = bool(conditional_pool)
        self.stage_actor = bool(stage_actor)
        self.factorized_actions = bool(factorized_actions)
        self.dual_value_heads = bool(dual_value_heads)
        self.hl_gauss_main_v = bool(hl_gauss_main_v)
        self.v_daily_min = float(v_daily_min)
        self.v_daily_max = float(v_daily_max)
        self.v_daily_bins = int(v_daily_bins)
        self.ten_win_bonus = float(ten_win_bonus)
        self.centered_dueling_q = bool(centered_dueling_q)
        self.pool_attn_heads = int(pool_attn_heads)
        assert self.pool_attn_heads >= 1, f"pool_attn_heads must be >= 1, got {self.pool_attn_heads}"
        self.pool_query_use_global = bool(pool_query_use_global)
        self.paradigm_inputs = (
            bool(paradigm_inputs)
            if paradigm_inputs is not None
            else bool(header.get("sell_opt_ent") or header.get("window_buys"))
        )
        self.universal_custom_obs = (
            bool(universal_custom_obs)
            if universal_custom_obs is not None
            else bool(header.get("universal_custom_obs", False))
        )
        self.return_bins = int(v_daily_bins if (self.dual_value_heads and self.hl_gauss_main_v and return_bins == 51 and v_daily_bins != 51) else return_bins)

        # 1. Shared ID-free AST card encoder (optionally patch-indexed [P*V]) + dedicated encounter-ID embedding
        self.cards = PlacementCardEncoder(self.num_patches * self.base_vocab, self.card_struct, card_dim)
        self.enc_emb = nn.Embedding(self.base_vocab, enc_dim, padding_idx=0)
        nn.init.normal_(self.enc_emb.weight, std=0.02)
        with torch.no_grad():
            self.enc_emb.weight[0].zero_()

        self.tier = nn.Embedding(6, 8)
        self.entity_kind = nn.Embedding(6 if header.get("W") else 5, 8)
        self.option_kind = nn.Embedding(len(header["option_kinds"]), 16)

        # 2. Clean unified token encoders (optional input_norm; default False preserves numeric magnitudes like A2)
        self.global_in = nn.Linear(self.G, d)
        self.global_norm = RMSNorm(d) if self.input_norm else nn.Identity()
        self.patch_embedding = nn.Embedding(max(4, self.num_patches), d) if patch_embedding else None
        if self.patch_embedding is not None:
            nn.init.zeros_(self.patch_embedding.weight)

        # Entity token: [card_vec(128), tier(8), entity_kind(8), ent_feat(F=16), ent_x(XE=56, incl XR+XC), ent_sold(1)]
        self.ent_raw_dim = card_dim + 8 + 8 + self.F + self.XE + 1
        self.entity_in = nn.Linear(self.ent_raw_dim, d)
        self.entity_norm = RMSNorm(d) if self.input_norm else nn.Identity()

        # Option token: [option_kind(16), opt_card(128), enc_emb(64), tier(8), price(1), opt_feat(16), opt_x(X=13)]
        self.opt_raw_dim = 16 + card_dim + enc_dim + 8 + 1 + self.F + self.X
        self.option_in = nn.Linear(self.opt_raw_dim, d)
        self.option_norm = RMSNorm(d) if self.input_norm else nn.Identity()

        # Missing-value masks for offline human BC (zero-init; inactive on live env-server)
        if self.input_masks:
            self.global_missing = nn.Linear(self.G, d, bias=False)
            self.entity_missing = nn.Linear(self.XE, d, bias=False)
            self.option_missing = nn.Linear(1 + self.X, d, bias=False)
            for mod in (self.global_missing, self.entity_missing, self.option_missing):
                nn.init.zeros_(mod.weight)

        # Native sell-target (sell_row==1) & target-entity conditioning (zero-init -> exact no-op when absent in BC).
        # Legacy opt_ent_in([e_cand, e_sold]) is restricted strictly to target decisions (global[:, target_decision] > 0.5).
        self.sell_row_embed = nn.Parameter(torch.zeros(d))
        self.opt_ent_in = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.opt_ent_in.weight)

        # Dedicated zero-init conditioning for --sell-opt-ent / --window-buys (sell_row==2 staging & bound non-target options).
        if self.paradigm_inputs:
            self.liquidate_row_embed = nn.Parameter(torch.zeros(d))
            self.liq_target_ent_embed = nn.Parameter(torch.zeros(d))
            self.liq_staged_ent_embed = nn.Parameter(torch.zeros(d))
            self.opt_bound_ent_in = nn.Linear(d, d)
            nn.init.zeros_(self.opt_bound_ent_in.weight)
            nn.init.zeros_(self.opt_bound_ent_in.bias)
        else:
            self.liquidate_row_embed = None
            self.liq_target_ent_embed = None
            self.liq_staged_ent_embed = None
            self.opt_bound_ent_in = None

        # Zero-init residual projections for --universal-custom-obs (`ent_custom[B, E, 8]`, `global_symlog[B, 5]`).
        if self.universal_custom_obs:
            self.entity_custom_in = nn.Linear(ENT_CUSTOM_DIM, d)
            self.global_symlog_in = nn.Linear(GLOBAL_SYMLOG_DIM, d)
            nn.init.zeros_(self.entity_custom_in.weight)
            nn.init.zeros_(self.entity_custom_in.bias)
            nn.init.zeros_(self.global_symlog_in.weight)
            nn.init.zeros_(self.global_symlog_in.bias)
        else:
            self.entity_custom_in = None
            self.global_symlog_in = None

        # Dynamic-PK Encounter Pool encoders (bias=False & zero-init -> exact 0.0 on non-pool options & BC!)
        if self.PL:
            self.pool_in = nn.Linear(self.PL, d, bias=False)
            nn.init.zeros_(self.pool_in.weight)
        if self.PK:
            p_dim = card_dim + 8
            self.pool_cards_in = nn.Linear(p_dim, d, bias=False)
            nn.init.zeros_(self.pool_cards_in.weight)
            if self.conditional_pool:
                q_in_dim = d * (2 if self.pool_query_use_global else 1)
                self.pool_query = nn.Linear(q_in_dim, self.pool_attn_heads * p_dim, bias=True)
                self.pool_residual = nn.Linear(self.pool_attn_heads * p_dim, d, bias=False)
                nn.init.zeros_(self.pool_residual.weight)

        # Spatial board slot embedding + 10-class Shaw relation bias
        self.slot = nn.Embedding(2 * 11 + 1, d)
        self.relation = nn.Embedding(self.RELATIONS, heads)
        nn.init.zeros_(self.slot.weight)
        nn.init.zeros_(self.relation.weight)

        # 3. Unified Pre-LN Transformer Backbone
        self.blocks = nn.ModuleList([
            PreLNBlock(d, heads, qk_norm=qk_norm, ffn_hidden=ffn_hidden, dropout=self.dropout)
            for _ in range(layers)
        ])
        self.final_norm = RMSNorm(d)
        self.head_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

        # 4. Policy Readout Heads
        self.logit = nn.Linear(d, 1)
        dk = header["decision_kinds"]
        self.stage_columns = tuple(29 if name == "target" else 20 + i for i, name in enumerate(dk))
        self.stage_logit = None
        if self.stage_actor:
            assert self.stage_columns == (*range(20, 28), 29), f"Unexpected stage_columns: {self.stage_columns}"
            self.stage_logit = nn.Linear(d, len(dk), bias=False)
            nn.init.zeros_(self.stage_logit.weight)
        self.kind_gate = None
        if self.factorized_actions:
            self.kind_gate = nn.Linear(d, len(header["option_kinds"]))
            nn.init.zeros_(self.kind_gate.weight)
            nn.init.zeros_(self.kind_gate.bias)
        self.target_decision = 29 if "target" in dk else -1
        # [ORIGIN: HEURISTIC_PRIOR — legacy BC default priors; reset to 0.0 under --rl-clean-targets]
        self.target_prior = nn.Parameter(torch.tensor(3.0)) if self.target_decision >= 0 else None
        self.sell_target_prior = nn.Parameter(torch.tensor(2.0)) if self.target_decision >= 0 else None

        # 5. Critic & Afterstate Q Heads (with optional training-only asymmetric privileged projection)
        self.critic_priv_proj = None
        if self.critic_priv_dim > 0:
            self.critic_priv_proj = nn.Linear(self.critic_priv_dim, d, bias=False)
            nn.init.zeros_(self.critic_priv_proj.weight)

        if self.critic_act == "rmsnorm_silu":
            self.value = nn.Sequential(nn.Linear(d, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, 1))
        else:
            self.value = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.return_head = None
        if self.return_bins:
            if not self.dual_value_heads:
                assert self.return_bins == 51, "return_bins must be 0 or 51"
            else:
                assert self.return_bins >= 2, "return_bins must be >= 2"
                if self.hl_gauss_main_v:
                    assert self.v_daily_bins == self.return_bins, (
                        f"v_daily_bins={self.v_daily_bins} must match return_bins={self.return_bins}"
                    )
            self.return_head = nn.Linear(d, self.return_bins)
            nn.init.zeros_(self.return_head.weight)
            nn.init.zeros_(self.return_head.bias)
        self.p10_head = None
        if self.dual_value_heads:
            self.p10_head = nn.Linear(d, 1)
            nn.init.orthogonal_(self.p10_head.weight, gain=0.01)
            nn.init.zeros_(self.p10_head.bias)
            if self.hl_gauss_main_v:
                assert self.return_head is not None, "hl_gauss_main_v=True requires return_head (return_bins > 0)"
                edges = torch.linspace(self.v_daily_min, self.v_daily_max, self.v_daily_bins + 1)
                self.register_buffer("v_daily_centers", 0.5 * (edges[:-1] + edges[1:]), persistent=False)
        self.after = None
        if after_critic:
            if self.critic_act == "rmsnorm_silu":
                self.after = nn.Sequential(nn.Linear(d, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, 1))
            else:
                self.after = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
            nn.init.zeros_(self.after[-1].weight)
            nn.init.zeros_(self.after[-1].bias)

        # Runtime flags & ppo.py drop-in compatibility attributes
        self.want_q = False
        self.q = None
        self.a_q = None
        self.v_daily = None
        self.p10_logit = None
        self.p10_prob = None
        self.want_return_logits = False
        self.return_logits = None
        self.after_return_head = None
        self.after_return_logits = None
        self.after_return_actions = None
        self.ctx = None
        self.econ = None
        self.pool_table = None

        # Pre-register residual scaling (1 / sqrt(2 * layers)) on block output projections for clean deep init
        scale = 1.0 / math.sqrt(2.0 * layers)
        with torch.no_grad():
            for blk in self.blocks:
                blk.proj.weight.mul_(scale)
                blk.ffn.w3.weight.mul_(scale)

    @classmethod
    def from_config(cls, header: dict, cfg: dict, **overrides):
        """Instantiate V4Policy cleanly from any saved policy_config.json, filtering out metadata keys."""
        assert cfg.get("family", "v4") == "v4", f"Expected V4 policy_config, got family={cfg.get('family')}"
        valid_params = set(inspect.signature(cls.__init__).parameters.keys()) - {"self", "header"}
        kw = {k: v for k, v in cfg.items() if k in valid_params}
        kw.update({k: v for k, v in overrides.items() if k in valid_params})
        if "card_struct" in kw and kw["card_struct"] is not None:
            kw["card_struct"] = tuple(int(x) for x in kw["card_struct"])
        return cls(header, **kw)

    def _invalidate_card_table_cache(self):
        self.cards._table = None
        self.cards._table_version = None

    def load_card_struct_from_teacher(self, teacher_path: str, warm_cards: bool = False):
        """Copy exact AST `cards.idx` and `cards.num` buffers (and optionally weights) from teacher."""
        assert self.num_patches == 1, "Use load_multi_patch_card_tables() when num_patches > 1"
        sd = torch.load(teacher_path, map_location="cpu", weights_only=True)
        copied = []
        with torch.no_grad():
            self.cards.idx.copy_(sd["cards.idx"])
            self.cards.num.copy_(sd["cards.num"])
            copied += ["cards.idx", "cards.num"]
            if warm_cards:
                for k, p in self.cards.named_parameters():
                    tk = f"cards.{k}"
                    if tk in sd:
                        p.copy_(sd[tk])
                        copied.append(tk)
        self._invalidate_card_table_cache()
        return copied

    def load_multi_patch_card_tables(self, bundle_path: str, expected_shas: Optional[dict] = None):
        """Load checksummed `[P, V, ...]` AST card tables into flattened `[P*V, ...]` buffers."""
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        P, V = int(bundle["num_patches"]), int(bundle["vocab"])
        assert P == self.num_patches, f"Bundle num_patches={P} != model num_patches={self.num_patches}"
        assert V == self.base_vocab, f"Bundle vocab={V} != model base_vocab={self.base_vocab}"
        assert tuple(bundle["card_struct"]) == self.card_struct, (
            f"Bundle card_struct={bundle['card_struct']} != model card_struct={self.card_struct}"
        )
        if expected_shas:
            for slot_i, exp_sha in expected_shas.items():
                got_sha = bundle["db_sha256"][int(slot_i)]
                assert got_sha == exp_sha, f"Card table slot {slot_i} SHA mismatch: {got_sha} != {exp_sha}"
        idx_flat = bundle["idx"].reshape(P * V, *bundle["idx"].shape[2:])
        num_flat = bundle["num"].reshape(P * V, *bundle["num"].shape[2:])
        with torch.no_grad():
            self.cards.idx.copy_(idx_flat.to(self.cards.idx.dtype))
            self.cards.num.copy_(num_flat.to(self.cards.num.dtype))
        self._invalidate_card_table_cache()
        return bundle

    def swap_patch_slot(self, slot_idx: int, idx_t: torch.Tensor, num_t: torch.Tensor):
        """Overwrite one patch slot `[V, ...]` inside `[P*V, ...]` with strict shape & row-0 checks."""
        assert 0 <= slot_idx < self.num_patches, f"slot_idx={slot_idx} out of [0, {self.num_patches})"
        V = self.base_vocab
        exp_idx_shape = (V, *self.cards.idx.shape[1:])
        exp_num_shape = (V, *self.cards.num.shape[1:])
        assert tuple(idx_t.shape) == exp_idx_shape, f"idx_t shape {tuple(idx_t.shape)} != {exp_idx_shape}"
        assert tuple(num_t.shape) == exp_num_shape, f"num_t shape {tuple(num_t.shape)} != {exp_num_shape}"
        lo, hi = slot_idx * V, (slot_idx + 1) * V
        with torch.no_grad():
            self.cards.idx[lo:hi].copy_(idx_t.to(self.cards.idx.device, dtype=self.cards.idx.dtype))
            self.cards.num[lo:hi].copy_(num_t.to(self.cards.num.device, dtype=self.cards.num.dtype))
            self.cards.idx[lo].zero_()
            self.cards.num[lo].zero_()
        self._invalidate_card_table_cache()

    def _patch_card_offset(self, b: dict, B: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.num_patches <= 1:
            return None
        p = b.get("patch_db")
        if p is None:
            p = b.get("patch")
        if p is None:
            return torch.full((B,), self.default_patch_idx * self.base_vocab, dtype=torch.long, device=device)
        return p.long().clamp(0, self.num_patches - 1) * self.base_vocab

    def _remap_cards(self, card_ids: torch.Tensor, offset: Optional[torch.Tensor]) -> torch.Tensor:
        if offset is None:
            return card_ids
        off = offset.view(-1, *([1] * (card_ids.ndim - 1)))
        valid = (card_ids > 0) & (card_ids < self.base_vocab)
        return torch.where(valid, card_ids + off, torch.zeros_like(card_ids))

    def _build_attn_mask(self, b: dict, padding: torch.Tensor) -> torch.Tensor:
        """Build [B, H, L, L] float SDPA mask via [H, RELATIONS+1] gather table (exp-093 fast backward)."""
        ent_pos = b.get("ent_pos")
        if ent_pos is None:
            ent_pos = torch.zeros_like(b["ent_type"])
        B, E = ent_pos.shape
        L = padding.shape[1]
        ids = torch.zeros(B, L, L, dtype=torch.long, device=ent_pos.device)
        ids[:, 1:1 + E, 1:1 + E] = LegacyPolicy.relations(ent_pos, b["ent_type"], b["ent_feat"][..., 0])
        ids.masked_fill_(padding[:, None, :], self.RELATIONS)
        w = self.relation.weight
        table = torch.cat([w, torch.full_like(w[:1], float("-inf"))]).t()  # [H, RELATIONS + 1]
        H = table.shape[0]
        return table.unsqueeze(0).expand(B, H, -1).gather(
            2, ids.view(B, 1, L * L).expand(B, H, L * L)
        ).view(B, H, L, L)

    def _slot_embed(self, b: dict) -> torch.Tensor:
        ent_pos = b.get("ent_pos")
        if ent_pos is None:
            ent_pos = torch.zeros_like(b["ent_type"])
        board = b["ent_type"] == 1
        socket = b["ent_type"] == 3
        slot = torch.where(
            board,
            torch.where(ent_pos > 0, ent_pos, torch.full_like(ent_pos, 11)),
            torch.where(socket & (ent_pos > 0), 11 + ent_pos, torch.zeros_like(ent_pos)),
        )
        return self.slot(slot.clamp(0, 22))

    def forward(self, b: dict, *, allow_missing_custom_obs: bool = False):
        width = b["mask"].shape[1]
        b = LegacyPolicy.trim(b)
        B, n_ent = b["ent_type"].shape
        n_opt = b["mask"].shape[1]
        device = b["global"].device

        # 1. Global token
        g_tok = self.global_in(b["global"])
        if self.patch_embedding is not None:
            patch = b.get("patch_db")
            if patch is None:
                patch = b.get("patch")
            if patch is None:
                def_p = self.default_patch_idx if self.num_patches > 1 else 2
                patch = torch.full((B,), def_p, dtype=torch.long, device=device)
            g_tok = g_tok + self.patch_embedding(patch.long().clamp(0, self.patch_embedding.num_embeddings - 1))
        if self.input_masks and "global_missing" in b:
            g_tok = g_tok + self.global_missing(b["global_missing"])
        is_sell_target_row = (b["sell_row"] == 1) if "sell_row" in b else torch.zeros(B, dtype=torch.bool, device=device)
        is_liquidate_row = (b["sell_row"] == 2) if "sell_row" in b else torch.zeros(B, dtype=torch.bool, device=device)
        if "sell_row" in b:
            g_tok = g_tok + is_sell_target_row.to(g_tok.dtype).unsqueeze(-1) * self.sell_row_embed.to(g_tok.dtype)
            if self.paradigm_inputs:
                g_tok = g_tok + is_liquidate_row.to(g_tok.dtype).unsqueeze(-1) * self.liquidate_row_embed.to(g_tok.dtype)
        if self.universal_custom_obs:
            if "global_symlog" not in b:
                if not allow_missing_custom_obs:
                    raise KeyError(
                        "V4Policy(universal_custom_obs=True) requires 'global_symlog' in batch "
                        "(pass allow_missing_custom_obs=True only for offline legacy HumanAWRReplay)"
                    )
            else:
                gs = b["global_symlog"]
                if gs.ndim != 2 or gs.shape[-1] != GLOBAL_SYMLOG_DIM:
                    raise ValueError(f"Expected global_symlog shape (B, {GLOBAL_SYMLOG_DIM}), got {tuple(gs.shape)}")
                g_tok = g_tok + self.global_symlog_in(gs.to(g_tok.dtype))
        g_tok = self.global_norm(g_tok).unsqueeze(1)  # [B, 1, d]

        # 2. Entity tokens (ALL XE=56 features including XR+XC directly into entity_in!)
        patch_off = self._patch_card_offset(b, B, device)
        ent_cards = self.cards(self._remap_cards(b["ent_card"], patch_off), b["ent_tier"])
        ent_sold_raw = b["ent_sold"].float().unsqueeze(-1) if "ent_sold" in b else torch.zeros(B, n_ent, 1, device=device, dtype=ent_cards.dtype)
        # Restrict legacy entity_in ent_sold column strictly to sell_row == 1 so sell_row == 2 has zero warm-start drift.
        ent_sold_legacy = ent_sold_raw * is_sell_target_row.to(ent_sold_raw.dtype)[:, None, None]
        ent_parts = [ent_cards, self.tier(b["ent_tier"]), self.entity_kind(b["ent_type"]), b["ent_feat"]]
        if self.XE:
            ent_parts.append(b["ent_x"])
        ent_parts.append(ent_sold_legacy)
        e_tok = self.entity_in(torch.cat(ent_parts, dim=-1))
        if self.input_masks and "ent_missing" in b:
            e_tok = e_tok + self.entity_missing(b["ent_missing"])
        if self.universal_custom_obs:
            if "ent_custom" not in b:
                if not allow_missing_custom_obs:
                    raise KeyError(
                        "V4Policy(universal_custom_obs=True) requires 'ent_custom' in batch "
                        "(pass allow_missing_custom_obs=True only for offline legacy HumanAWRReplay)"
                    )
            else:
                ec = b["ent_custom"]
                if ec.ndim != 3 or ec.shape[1] != n_ent or ec.shape[-1] != ENT_CUSTOM_DIM:
                    raise ValueError(
                        f"Expected ent_custom shape (B, {n_ent}, {ENT_CUSTOM_DIM}), got {tuple(ec.shape)}"
                    )
                e_tok = e_tok + self.entity_custom_in(ec.to(e_tok.dtype))
        e_tok = self.entity_norm(e_tok) + self._slot_embed(b)  # [B, n_ent, d]
        if self.paradigm_inputs and "ent_sold" in b:
            is_liq_sold = is_liquidate_row[:, None] & (b["ent_sold"] == 1)
            liq_target_mask = (is_liq_sold & (b["ent_type"] == 5)).to(e_tok.dtype).unsqueeze(-1)
            liq_staged_mask = (is_liq_sold & ((b["ent_type"] == 1) | (b["ent_type"] == 4))).to(e_tok.dtype).unsqueeze(-1)
            e_tok = (
                e_tok
                + liq_target_mask * self.liq_target_ent_embed.to(e_tok.dtype)
                + liq_staged_mask * self.liq_staged_ent_embed.to(e_tok.dtype)
            )

        # 3. Option tokens
        opt_cards = self.cards(self._remap_cards(b["opt_card"], patch_off), b["opt_tier"])
        opt_enc_id = b["opt_enc"]
        if self.training and self.enc_dropout > 0.0 and self.PL and "opt_pool" in b:
            # Drop encounter ID only on options that actually have pool stats (never blind monsters/events without pools!)
            has_pool = b["opt_pool"][..., 0] > 0.5
            drop = (torch.rand_like(opt_enc_id.float()) < self.enc_dropout) & has_pool
            opt_enc_id = torch.where(drop, torch.zeros_like(opt_enc_id), opt_enc_id)
        opt_parts = [
            self.option_kind(b["opt_kind"]),
            opt_cards,
            self.enc_emb(opt_enc_id),
            self.tier(b["opt_tier"]),
            b["opt_price"].unsqueeze(-1),
            b["opt_feat"],
        ]
        if self.X:
            opt_parts.append(b["opt_x"])
        o_tok = self.option_in(torch.cat(opt_parts, dim=-1))
        if self.input_masks and "opt_missing" in b:
            o_tok = o_tok + self.option_missing(b["opt_missing"])
        o_tok = self.option_norm(o_tok)

        # Native entity-bound option conditioning (branchless, zero CUDA-CPU sync):
        # - Legacy opt_ent_in([e_cand, e_sold]) fires strictly on target decisions (global[:, target_decision] > 0.5).
        # - Zero-init opt_bound_ent_in(e_cand) fires on non-target bound options (sell, deficit window buy, sell_row==2 staging).
        if "opt_ent" in b:
            opt_ent = b["opt_ent"].long()
            valid_oe = (opt_ent >= 0) & (opt_ent < n_ent)
            safe_idx = opt_ent.clamp(0, max(0, n_ent - 1))
            e_cand = e_tok.gather(1, safe_idx.unsqueeze(-1).expand(-1, -1, self.d))
            is_target_row = (
                (b["global"][:, self.target_decision] > 0.5)
                if self.target_decision >= 0
                else torch.zeros(B, dtype=torch.bool, device=device)
            )
            is_target_mask = is_target_row.unsqueeze(1)  # [B, 1]
            sold_w = ent_sold_legacy.squeeze(-1)
            sold_w = sold_w / sold_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            e_sold = (e_tok * sold_w.to(e_tok.dtype).unsqueeze(-1)).sum(dim=1, keepdim=True).expand(-1, n_opt, -1)
            pair = torch.cat([e_cand, e_sold], dim=-1)
            o_tok = o_tok + (valid_oe & is_target_mask).unsqueeze(-1).to(o_tok.dtype) * self.opt_ent_in(pair)
            if self.paradigm_inputs:
                o_tok = o_tok + (valid_oe & ~is_target_mask).unsqueeze(-1).to(o_tok.dtype) * self.opt_bound_ent_in(e_cand)

        # Encounter pool encoding (supports any PK dynamically via header["PK"]!)
        if self.PL and "opt_pool" in b:
            o_tok = o_tok + self.pool_in(b["opt_pool"])
        if self.PK and "opt_pool_card" in b:
            pool_tier = b["opt_pool_tier"].clamp(0, 5)
            pool_cards_id = self._remap_cards(b["opt_pool_card"], patch_off)
            table = self.pool_table
            if table is not None and torch.is_grad_enabled():
                pool = table[pool_cards_id * 6 + pool_tier]
            else:
                pool = self.cards(pool_cards_id, pool_tier)
            pcards = torch.cat([pool.float(), self.tier(pool_tier).float()], dim=-1)
            pw = b["opt_pool_w"].float()
            o_tok = o_tok + self.pool_cards_in((pcards * pw.unsqueeze(-1)).sum(dim=-2).to(o_tok.dtype))
            if self.conditional_pool:
                held = ((b["ent_type"] > 0) & (b["ent_type"] < 5)).unsqueeze(-1)
                summary = (e_tok * held).sum(dim=1) / held.sum(dim=1).clamp_min(1)
                if self.pool_query_use_global:
                    q_in = torch.cat([summary, g_tok[:, 0, :]], dim=-1)
                else:
                    q_in = summary
                p_dim = self.card_dim + 8
                with torch.amp.autocast(device.type, enabled=False):
                    q = self.pool_query(q_in.float()).view(B, self.pool_attn_heads, p_dim)
                    delta = multihead_pool_attention_delta(pcards, pw, q)
                    pool_res = self.pool_residual(delta)
                o_tok = o_tok + pool_res.to(o_tok.dtype)

        # 4. Single Unified Pre-LN Transformer pass
        tokens = torch.cat([g_tok, e_tok, o_tok], dim=1)  # [B, 1 + n_ent + n_opt, d]
        padding = torch.cat([
            torch.zeros((B, 1), dtype=torch.bool, device=device),
            b["ent_type"] == 0,
            b["mask"] == 0,
        ], dim=1)
        attn_mask = self._build_attn_mask(b, padding)
        if torch.is_autocast_enabled(device.type):
            attn_mask = attn_mask.to(torch.get_autocast_dtype(device.type))

        h = tokens
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.final_norm(h)

        h_g = h[:, 0]
        h_opt = h[:, 1 + n_ent:]

        # 5. Policy logits
        logits = self.logit(h_opt).squeeze(-1)
        if self.stage_logit is not None:
            logits = logits + stage_readout(h_opt, b["global"][:, self.stage_columns], self.stage_logit)
        if self.factorized_actions and self.kind_gate is not None:
            logits = factorized_logits(logits, b["opt_kind"], b["mask"], self.kind_gate(h_g))
        logits = logits.float().masked_fill(b["mask"] == 0, -1e9)
        if n_opt < width:
            logits = F.pad(logits, (0, width - n_opt), value=-1e9)
        if self.target_prior is not None and self.target_decision >= 0:
            is_target = b["global"][:, self.target_decision] > 0.5
            is_sell_target = is_sell_target_row & is_target
            ped_prior = (is_target & ~is_sell_target).float() * self.target_prior.float()
            sell_prior = is_sell_target.float() * self.sell_target_prior.float()
            logits = torch.cat([logits[:, :1] + (ped_prior + sell_prior)[:, None], logits[:, 1:]], dim=1)

        # 6. Critic V(s), 51-bin return_logits, and Afterstate Q(s, o)
        if self.training and self.critic_trunk_scale == 0.0:
            h_g_c = h_g.detach()
        elif self.training and self.critic_trunk_scale != 1.0:
            h_g_c = _GradScale.apply(h_g, self.critic_trunk_scale)
        else:
            h_g_c = h_g

        priv_h = None
        if self.critic_priv_proj is not None and "critic_priv" in b:
            priv_h = self.critic_priv_proj(b["critic_priv"].to(h_g_c.dtype))
            h_g_c = h_g_c + priv_h

        if self.critic_act == "rmsnorm_silu":
            v_hid = self.head_drop(self.value[2](self.value[1](self.value[0](h_g_c))))
            scalar_value = self.value[3](v_hid).squeeze(-1)
        else:
            v_hid = self.head_drop(self.value[1](self.value[0](h_g_c)))
            scalar_value = self.value[2](v_hid).squeeze(-1)

        if self.dual_value_heads:
            p10_logit = self.p10_head(v_hid).squeeze(-1).float()
            p10_prob = torch.sigmoid(p10_logit)
            if self.hl_gauss_main_v:
                ret_logits = self.return_head(v_hid).float()
                self.return_logits = ret_logits
                v_daily = (F.softmax(ret_logits, dim=-1) * self.v_daily_centers.to(ret_logits.dtype)).sum(dim=-1)
            else:
                self.return_logits = (
                    self.return_head(v_hid) if (self.want_return_logits and self.return_head is not None) else None
                )
                v_daily = scalar_value.float()
            self.v_daily = v_daily
            self.p10_logit = p10_logit
            self.p10_prob = p10_prob
            value = v_daily + self.ten_win_bonus * p10_prob
        else:
            self.v_daily = None
            self.p10_logit = None
            self.p10_prob = None
            value = scalar_value
            self.return_logits = self.return_head(v_hid) if (self.want_return_logits and self.return_head is not None) else None

        if self.want_q and self.after is not None:
            if self.training and self.critic_trunk_scale == 0.0:
                h_opt_c = h_opt.detach()
            elif self.training and self.critic_trunk_scale != 1.0:
                h_opt_c = _GradScale.apply(h_opt, self.critic_trunk_scale)
            else:
                h_opt_c = h_opt
            if priv_h is not None:
                h_opt_c = h_opt_c + priv_h.unsqueeze(1)
            if self.centered_dueling_q:
                a_raw = self.after(h_opt_c).squeeze(-1).float()
                opt_mask = b["mask"] > 0
                pi_sg = F.softmax(logits[:, :n_opt].detach().float().masked_fill(~opt_mask, -1e9), dim=-1)
                pi_sg = torch.where(opt_mask, pi_sg, torch.zeros_like(pi_sg))
                a_mean = (pi_sg * a_raw).sum(dim=-1, keepdim=True)
                a_centered = torch.where(opt_mask, a_raw - a_mean, torch.zeros_like(a_raw))
                self.a_q = F.pad(a_centered, (0, width - n_opt)) if n_opt < width else a_centered
                self.q = value.detach().float().unsqueeze(1) + self.a_q
            else:
                self.a_q = None
                q = value.detach().unsqueeze(1) + self.after(h_opt_c).squeeze(-1)
                self.q = F.pad(q, (0, width - n_opt)) if n_opt < width else q
        else:
            self.a_q = None
            self.q = None

        return logits, value

    def unobserved_bc_columns(self, global_cols, ent_x_cols, zero_pool: bool = True):
        """Return list of (param_name, col_indices) to hold at exact zero during offline human BC."""
        out = []
        if global_cols:
            out.append(("global_in.weight", list(global_cols)))
        ent_offset = self.card_dim + 8 + 8 + self.F
        ent_cols = ([ent_offset + c for c in ent_x_cols] if self.XE else []) + [ent_offset + self.XE]  # + ent_sold col
        if ent_cols:
            out.append(("entity_in.weight", ent_cols))
        out.append(("opt_ent_in.weight", list(range(self.opt_ent_in.weight.shape[1]))))
        if self.opt_bound_ent_in is not None:
            out.append(("opt_bound_ent_in.weight", list(range(self.opt_bound_ent_in.weight.shape[1]))))
            out.append(("opt_bound_ent_in.bias", list(range(self.opt_bound_ent_in.bias.shape[0]))))
        if self.critic_priv_proj is not None:
            out.append(("critic_priv_proj.weight", list(range(self.critic_priv_proj.weight.shape[1]))))
        if zero_pool:
            for name in ("pool_in.weight", "pool_cards_in.weight", "pool_residual.weight"):
                mod = getattr(self, name.split(".")[0], None)
                if mod is not None:
                    out.append((name, list(range(mod.weight.shape[1]))))
        return out


def run_unit_test():
    """Verify V4Policy shapes, dynamic PK (16 & 48), sell_row/opt_ent, critic_trunk_scale, and bf16 safety."""
    import json
    hdr_path = os.environ.get("V4_TEST_HEADER", "")
    if hdr_path and os.path.exists(hdr_path):
        hdr = json.loads(open(hdr_path, encoding="utf-8").read())
    else:
        hdr = {
            "G": 50, "E": 40, "F": 16, "O": 32, "P": 1, "XE": 56, "XR": 9, "XC": 19, "X": 13, "W": 1,
            "PL": 22, "PK": 48, "vocab": 3552,
            "decision_kinds": ["shop", "encounter", "event", "levelup", "monster", "loot", "skill", "start", "target"],
            "option_kinds": [f"k{i}" for i in range(16)],
        }
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name, cfg in [
        ("V4_d256_L6", dict(d=256, layers=6, heads=4)),
        ("V4_d384_L6", dict(d=384, layers=6, heads=6)),
        ("V4_d512_L8", dict(d=512, layers=8, heads=8, enc_dim=32, patch_embedding=False, critic_act="rmsnorm_silu", critic_priv_dim=32, num_patches=5, default_patch_idx=2)),
    ]:
        m = V4Policy(hdr, critic_trunk_scale=0.20, **cfg).to(device)
        n_tot = sum(p.numel() for p in m.parameters())
        print(f"  [{name:12s}] params={n_tot:,} ({n_tot/1e6:.2f}M)", flush=True)

    # Test V4-28M multi-patch AST lookup, asymmetric critic_priv isolation (actor blind!), and rmsnorm_silu
    bundle_p = os.environ.get("V4_CARD_TABLES", "")
    if bundle_p and os.path.exists(bundle_p):
        bmeta = torch.load(bundle_p, map_location="cpu", weights_only=False)
        m28 = V4Policy(
            dict(hdr, PK=48), d=512, layers=8, heads=8, enc_dim=32,
            card_struct=tuple(bmeta["card_struct"]), patch_embedding=False,
            critic_act="rmsnorm_silu", critic_priv_dim=32, num_patches=int(bmeta["num_patches"]),
            default_patch_idx=4, critic_trunk_scale=0.20,
        ).to(device)
        m28.load_multi_patch_card_tables(bundle_p)
        B, E, O = 4, hdr["E"], hdr["O"]
        b28 = {
            "global": torch.randn(B, hdr["G"], device=device),
            "patch_db": torch.tensor([0, 1, 2, 4], dtype=torch.long, device=device),
            "critic_priv": torch.randn(B, 32, device=device),
            "ent_card": torch.randint(0, 50, (B, E), device=device),
            "ent_tier": torch.randint(0, 5, (B, E), device=device),
            "ent_type": torch.cat([torch.ones(B, 10, dtype=torch.long, device=device), torch.zeros(B, E - 10, dtype=torch.long, device=device)], dim=1),
            "ent_pos": torch.zeros(B, E, dtype=torch.long, device=device),
            "ent_feat": torch.randn(B, E, hdr["F"], device=device),
            "ent_x": torch.randn(B, E, hdr["XE"], device=device),
            "opt_kind": torch.randint(1, 14, (B, O), device=device),
            "opt_card": torch.randint(0, 50, (B, O), device=device),
            "opt_enc": torch.randint(0, 50, (B, O), device=device),
            "opt_tier": torch.randint(0, 5, (B, O), device=device),
            "opt_price": torch.rand(B, O, device=device),
            "opt_feat": torch.randn(B, O, hdr["F"], device=device),
            "opt_x": torch.randn(B, O, hdr["X"], device=device),
            "opt_pool": torch.rand(B, O, hdr["PL"], device=device),
            "opt_pool_card": torch.randint(0, 50, (B, O, 48), device=device),
            "opt_pool_tier": torch.randint(0, 5, (B, O, 48), device=device),
            "opt_pool_w": torch.full((B, O, 48), 1.0 / 48, device=device),
            "mask": torch.cat([torch.ones(B, 12, dtype=torch.long, device=device), torch.zeros(B, O - 12, dtype=torch.long, device=device)], dim=1),
        }
        # Verify actor logits are 100% invariant to critic_priv (even with non-zero critic_priv_proj!)
        with torch.no_grad():
            m28.critic_priv_proj.weight.normal_(std=0.1)
        m28.eval()
        with torch.inference_mode():
            lg_p1, v_p1 = m28(b28)
            b28_no_priv = {k: v for k, v in b28.items() if k != "critic_priv"}
            lg_p2, v_p2 = m28(b28_no_priv)
        assert torch.equal(lg_p1, lg_p2), "FATAL: critic_priv leaked into actor logits!"
        assert not torch.equal(v_p1, v_p2), "Expected critic_priv to affect value head!"
        # Verify pool_table indexing works with multi-patch [P*V*6, 128]
        m28.train()
        with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            m28.pool_table = m28.cards.table().detach().clone()
        m28.want_q = True
        m28.want_return_logits = True
        with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            lg_t, v_t = m28(b28)
        loss_t = lg_t[:, :12].mean() + v_t.pow(2).mean() + m28.q[:, :12].pow(2).mean() + torch.nn.functional.cross_entropy(m28.return_logits, torch.full((B,), 25, dtype=torch.long, device=device))
        loss_t.backward()
        assert m28.critic_priv_proj.weight.grad is not None and m28.critic_priv_proj.weight.grad.abs().sum().item() > 0
        m28.pool_table = None
        print("  [V4-28M multi-patch + asymmetric critic_priv + rmsnorm_silu] PASSED.", flush=True)

    # Test forward/backward with PK=16 AND PK=48 + sell_row + pool_table + bf16
    for pk in (16, 48):
        h_pk = dict(hdr, PK=pk)
        m = V4Policy(h_pk, d=256, layers=6, heads=4, critic_trunk_scale=0.20).to(device)
        B, E, O = 8, hdr["E"], hdr["O"]
        b = {
            "global": torch.randn(B, hdr["G"], device=device),
            "ent_card": torch.randint(0, 50, (B, E), device=device),
            "ent_tier": torch.randint(0, 5, (B, E), device=device),
            "ent_type": torch.cat([torch.ones(B, 10, dtype=torch.long, device=device), torch.zeros(B, E - 10, dtype=torch.long, device=device)], dim=1),
            "ent_pos": torch.zeros(B, E, dtype=torch.long, device=device),
            "ent_feat": torch.randn(B, E, hdr["F"], device=device),
            "ent_x": torch.randn(B, E, hdr["XE"], device=device),
            "ent_sold": torch.zeros(B, E, dtype=torch.long, device=device),
            "sell_row": torch.tensor([0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.long, device=device),
            "opt_kind": torch.randint(1, 14, (B, O), device=device),
            "opt_card": torch.randint(0, 50, (B, O), device=device),
            "opt_enc": torch.randint(0, 50, (B, O), device=device),
            "opt_tier": torch.randint(0, 5, (B, O), device=device),
            "opt_price": torch.rand(B, O, device=device),
            "opt_feat": torch.randn(B, O, hdr["F"], device=device),
            "opt_x": torch.randn(B, O, hdr["X"], device=device),
            "opt_ent": torch.full((B, O), -1, dtype=torch.long, device=device),
            "opt_pool": torch.rand(B, O, hdr["PL"], device=device),
            "opt_pool_card": torch.randint(0, 50, (B, O, pk), device=device),
            "opt_pool_tier": torch.randint(0, 5, (B, O, pk), device=device),
            "opt_pool_w": torch.full((B, O, pk), 1.0 / pk, device=device),
            "mask": torch.cat([torch.ones(B, 12, dtype=torch.long, device=device), torch.zeros(B, O - 12, dtype=torch.long, device=device)], dim=1),
        }
        b["global"][2, m.target_decision] = 1.0
        b["ent_sold"][2, 0] = 1
        b["opt_ent"][2, :4] = torch.tensor([0, 1, 2, 3], device=device)

        m.train()
        with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            m.pool_table = m.cards.table()
        m.want_q = True
        m.want_return_logits = True
        with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            lg, v = m(b)
        assert lg.shape == (B, O) and v.shape == (B,)
        assert m.q.shape == (B, O) and m.return_logits.shape == (B, 51)
        assert torch.isfinite(lg).all() and torch.isfinite(v).all() and torch.isfinite(m.q).all()
        loss = lg[:, :12].mean() + v.pow(2).mean() + m.q[:, :12].pow(2).mean() + m.return_logits.pow(2).mean()
        loss.backward()
        assert m.blocks[0].qkv.weight.grad is not None and torch.isfinite(m.blocks[0].qkv.weight.grad).all()
        assert m.opt_ent_in.weight.grad is not None and m.opt_ent_in.weight.grad.abs().sum().item() > 0
        m.pool_table = None

    print("[v4_policy --unit-test] ALL CHECKS PASSED (PK=16, PK=48, sell_row/opt_ent, pool_table, bf16).", flush=True)


if __name__ == "__main__":
    run_unit_test()
