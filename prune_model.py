#!/usr/bin/env python
"""
Prune a fine-tuned CodeT5 (T5ForConditionalGeneration) model for assertion
generation, optionally recover accuracy with a short fine-tune, and save it so
that ``evaluate_model.py`` can load it.

Pruning methods
---------------
Structured (removes rows/columns, so the model really gets smaller and faster):
  --ffn_ratio R          remove a fraction R of the FFN neurons (d_ff) per layer
  --head_ratio R         remove a fraction R of the attention heads per layer
                         (encoder self-attn, decoder self-attn, decoder cross-attn)
  --drop_encoder_layers  remove whole encoder blocks, e.g. "3,4"
  --drop_decoder_layers  remove whole decoder blocks, e.g. "2,4"
                         (block 0 holds the relative position bias and cannot be dropped)

Unstructured (baseline; zeros individual weights, the dense tensors stay the
same size, so there is no gain in disk size or speed without sparse kernels):
  --unstructured_sparsity S   global magnitude pruning of all Linear weights

Importance criteria for structured pruning (--importance):
  magnitude  L2 norm of each neuron's / head's weights (data-free)
  taylor     first-order Taylor |sum(w * dL/dw)| over calibration batches
             from the training set (Molchanov et al., 2019)

Allocation (--allocation):
  uniform    every layer loses the same fraction
  global     groups are ranked across all layers (scores normalised per layer),
             so less important layers lose more

Output
------
The output directory holds a normal Hugging Face folder (config, safetensors
weights, tokenizer, generation config) plus ``pruning_config.json`` that
records the per-layer shapes. ``load_pruned_model`` rebuilds the architecture
from it; ``evaluate_model.py`` calls it automatically.

Example
-------
    python prune_model.py --model_dir models/codet5-small/best_model \
        --output_dir models/codet5-small-pruned/ffn50_head25 \
        --ffn_ratio 0.5 --head_ratio 0.25 --importance taylor \
        --finetune_epochs 1 --max_train_samples 50000
"""

import argparse
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    RobertaTokenizer,
    T5Config,
    T5ForConditionalGeneration,
    get_linear_schedule_with_warmup,
)
from transformers.models.t5.modeling_t5 import T5Attention

PRUNING_CONFIG_NAME = "pruning_config.json"


# ---------------------------------------------------------------------------
# Attention module with its own (head-sliced) relative position bias
# ---------------------------------------------------------------------------
# In T5 the relative position bias is computed once by block 0 and shared by
# all later blocks, one channel per head. Once different heads are removed in
# different layers, the channels no longer line up. Each pruned self-attention
# layer therefore gets its own copy of the bias table, sliced to the heads it
# keeps, which reproduces the original computation exactly. Cross-attention has
# no position bias, so it just needs a correctly sized zero tensor (n_heads).

class PrunedT5Attention(T5Attention):
    """T5Attention with an arbitrary number of heads that ignores the shared bias.

    Within one stack, either all self-attention modules are of this class or
    none are (same for cross-attention), so no module ever depends on a bias
    tensor produced by a module with a different head count.
    """

    def forward(self, hidden_states, mask=None, key_value_states=None,
                position_bias=None, cache=None, **kwargs):
        return super().forward(
            hidden_states,
            mask=mask,
            key_value_states=key_value_states,
            position_bias=None,  # recompute own bias (self-attn) or own zeros (cross-attn)
            cache=cache,
            **kwargs,
        )


def _make_pruned_attention(config: T5Config, n_heads: int, is_self_attn: bool,
                           layer_idx: int, is_decoder: bool) -> PrunedT5Attention:
    """Build an empty PrunedT5Attention with n_heads heads."""
    cfg = T5Config.from_dict(config.to_dict())
    cfg.num_heads = n_heads
    cfg.is_decoder = is_decoder
    cfg._attn_implementation = config._attn_implementation
    attn = PrunedT5Attention(
        cfg,
        has_relative_attention_bias=is_self_attn,
        layer_idx=layer_idx,
        is_causal=is_decoder and is_self_attn,
    )
    return attn


# ---------------------------------------------------------------------------
# Model traversal helpers
# ---------------------------------------------------------------------------

def _stacks(model):
    return {"encoder": model.encoder, "decoder": model.decoder}


def _attn_modules(block, stack_name):
    """Return {kind: (parent_layer, attr_name)} for the attention modules of a block."""
    out = {"self": (block.layer[0], "SelfAttention")}
    if stack_name == "decoder":
        out["cross"] = (block.layer[1], "EncDecAttention")
    return out


def _ffn(block):
    return block.layer[-1].DenseReluDense


def _ffn_in_layers(ffn) -> List[nn.Linear]:
    """Input projections (wi, or wi_0/wi_1 for gated activations)."""
    if hasattr(ffn, "wi"):
        return [ffn.wi]
    return [ffn.wi_0, ffn.wi_1]


def _shared_bias_table(model, stack_name) -> torch.Tensor:
    return getattr(model, stack_name).block[0].layer[0].SelfAttention.relative_attention_bias.weight


# ---------------------------------------------------------------------------
# Importance scores
# ---------------------------------------------------------------------------

def _head_slices(attn: T5Attention, h: int) -> slice:
    d = attn.key_value_proj_dim
    return slice(h * d, (h + 1) * d)


def magnitude_scores(model) -> Dict:
    """L2 norms of each FFN neuron and attention head."""
    scores = {"ffn": {}, "heads": {}}
    for sname, stack in _stacks(model).items():
        for li, block in enumerate(stack.block):
            ffn = _ffn(block)
            s = sum(lin.weight.float().pow(2).sum(1) for lin in _ffn_in_layers(ffn))
            s = s + ffn.wo.weight.float().pow(2).sum(0)
            scores["ffn"][(sname, li)] = s.sqrt().cpu()
            for kind, (parent, attr) in _attn_modules(block, sname).items():
                attn = getattr(parent, attr)
                hs = []
                for h in range(attn.n_heads):
                    sl = _head_slices(attn, h)
                    v = sum(getattr(attn, p).weight[sl].float().pow(2).sum() for p in "qkv")
                    v = v + attn.o.weight[:, sl].float().pow(2).sum()
                    hs.append(v.sqrt())
                scores["heads"][(sname, li, kind)] = torch.stack(hs).cpu()
    return scores


def taylor_scores(model, dataloader, device, num_batches: int) -> Dict:
    """First-order Taylor importance: |sum_group(w * grad)| accumulated over batches."""
    model.train()  # gradients needed; dropout is switched off for deterministic scores
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0

    acc = {"ffn": {}, "heads": {}}
    it = iter(dataloader)
    for _ in tqdm(range(num_batches), desc="Taylor importance"):
        try:
            batch = next(it)
        except StopIteration:
            break
        model.zero_grad(set_to_none=True)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(**batch).loss
        loss.backward()

        with torch.no_grad():
            for sname, stack in _stacks(model).items():
                for li, block in enumerate(stack.block):
                    ffn = _ffn(block)
                    c = sum((l.weight * l.weight.grad).sum(1) for l in _ffn_in_layers(ffn))
                    c = c + (ffn.wo.weight * ffn.wo.weight.grad).sum(0)
                    key = (sname, li)
                    acc["ffn"][key] = acc["ffn"].get(key, 0) + c.abs().float().cpu()
                    for kind, (parent, attr) in _attn_modules(block, sname).items():
                        attn = getattr(parent, attr)
                        hs = []
                        for h in range(attn.n_heads):
                            sl = _head_slices(attn, h)
                            v = sum((getattr(attn, p).weight[sl] * getattr(attn, p).weight.grad[sl]).sum()
                                    for p in "qkv")
                            v = v + (attn.o.weight[:, sl] * attn.o.weight.grad[:, sl]).sum()
                            hs.append(v)
                        key = (sname, li, kind)
                        acc["heads"][key] = acc["heads"].get(key, 0) + torch.stack(hs).abs().float().cpu()
    model.zero_grad(set_to_none=True)
    model.eval()
    return acc


# ---------------------------------------------------------------------------
# Selecting what to keep
# ---------------------------------------------------------------------------

def select_keep(scores: Dict[tuple, torch.Tensor], ratio: float, allocation: str,
                min_keep: int = 1) -> Dict[tuple, List[int]]:
    """Return sorted indices to KEEP for every group key, removing `ratio` overall."""
    keep = {}
    if ratio <= 0:
        return {k: list(range(len(v))) for k, v in scores.items()}

    if allocation == "uniform":
        for k, s in scores.items():
            n_keep = max(min_keep, int(round(len(s) * (1 - ratio))))
            keep[k] = sorted(torch.topk(s, n_keep).indices.tolist())
        return keep

    # global: normalise scores per layer, then rank all groups together
    flat = []
    for k, s in scores.items():
        norm = s / (s.norm() + 1e-12)
        flat += [(float(v), k, i) for i, v in enumerate(norm)]
    total = len(flat)
    n_remove = int(round(total * ratio))
    flat.sort(key=lambda x: x[0])
    removed = {k: set() for k in scores}
    for _, k, i in flat:
        if n_remove == 0:
            break
        if len(scores[k]) - len(removed[k]) <= min_keep:
            continue
        removed[k].add(i)
        n_remove -= 1
    for k, s in scores.items():
        keep[k] = [i for i in range(len(s)) if i not in removed[k]]
    return keep


# ---------------------------------------------------------------------------
# Applying structured pruning
# ---------------------------------------------------------------------------

def _slice_linear(lin: nn.Linear, idx: torch.Tensor, dim: int) -> nn.Linear:
    w = lin.weight.data.index_select(dim, idx.to(lin.weight.device)).clone()
    new = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    new.weight.data.copy_(w)
    return new


def prune_ffn(block, keep: List[int]):
    ffn = _ffn(block)
    idx = torch.tensor(keep, dtype=torch.long)
    if hasattr(ffn, "wi"):
        ffn.wi = _slice_linear(ffn.wi, idx, 0)
    else:
        ffn.wi_0 = _slice_linear(ffn.wi_0, idx, 0)
        ffn.wi_1 = _slice_linear(ffn.wi_1, idx, 0)
    ffn.wo = _slice_linear(ffn.wo, idx, 1)


def prune_attention(model, stack_name, block, kind, keep: List[int], full_table: torch.Tensor):
    """Replace an attention module by a PrunedT5Attention holding only `keep` heads.

    full_table: the stack's ORIGINAL relative position bias table (buckets x heads),
    captured before any module of the stack was replaced.
    """
    parent, attr = _attn_modules(block, stack_name)[kind]
    old = getattr(parent, attr)
    d = old.key_value_proj_dim
    rows = torch.tensor([h * d + j for h in keep for j in range(d)], dtype=torch.long)

    new = _make_pruned_attention(model.config, len(keep), kind == "self",
                                 old.layer_idx, stack_name == "decoder")
    new.to(device=old.q.weight.device, dtype=old.q.weight.dtype)
    with torch.no_grad():
        for p in "qkv":
            getattr(new, p).weight.copy_(getattr(old, p).weight[rows.to(old.q.weight.device)])
        new.o.weight.copy_(old.o.weight[:, rows.to(old.o.weight.device)])
        if kind == "self":
            # an already-pruned module has its own table; otherwise use the shared one
            table = (old.relative_attention_bias.weight if isinstance(old, PrunedT5Attention)
                     else full_table)
            new.relative_attention_bias.weight.copy_(table[:, keep].to(new.q.weight.device))
    new.train(old.training)
    setattr(parent, attr, new)


def drop_layers(model, stack_name: str, drop: List[int]):
    stack = getattr(model, stack_name)
    if 0 in drop:
        raise ValueError("Block 0 holds the shared relative position bias and cannot be dropped.")
    kept = [b for i, b in enumerate(stack.block) if i not in set(drop)]
    stack.block = nn.ModuleList(kept)
    # re-number layer indices (used by the KV cache)
    for new_idx, block in enumerate(stack.block):
        for layer in block.layer:
            for attr in ("SelfAttention", "EncDecAttention"):
                if hasattr(layer, attr):
                    getattr(layer, attr).layer_idx = new_idx
    if stack_name == "encoder":
        model.config.num_layers = len(kept)
        model.encoder.config.num_layers = len(kept)
    else:
        model.config.num_decoder_layers = len(kept)
        model.decoder.config.num_layers = len(kept)


# ---------------------------------------------------------------------------
# Describing / rebuilding a pruned architecture
# ---------------------------------------------------------------------------

def describe_architecture(model) -> Dict:
    """Per-layer shapes, enough to rebuild the module structure."""
    arch = {}
    for sname, stack in _stacks(model).items():
        layers = []
        for block in stack.block:
            entry = {"d_ff": _ffn(block).wo.weight.shape[1]}
            for kind, (parent, attr) in _attn_modules(block, sname).items():
                attn = getattr(parent, attr)
                entry[f"{kind}_heads"] = attn.n_heads
                entry[f"{kind}_pruned"] = isinstance(attn, PrunedT5Attention)
            layers.append(entry)
        arch[sname] = layers
    return arch


def _resize_ffn(block, d_ff: int):
    ffn = _ffn(block)
    d_model = ffn.wo.weight.shape[0]
    if ffn.wo.weight.shape[1] == d_ff:
        return
    if hasattr(ffn, "wi"):
        ffn.wi = nn.Linear(d_model, d_ff, bias=False)
    else:
        ffn.wi_0 = nn.Linear(d_model, d_ff, bias=False)
        ffn.wi_1 = nn.Linear(d_model, d_ff, bias=False)
    ffn.wo = nn.Linear(d_ff, d_model, bias=False)


def build_from_pruning_config(config: T5Config, pcfg: Dict) -> T5ForConditionalGeneration:
    """Create an (uninitialised-weight) model with the pruned shapes."""
    model = T5ForConditionalGeneration(config)
    for sname, layers in pcfg["architecture"].items():
        stack = getattr(model, sname)
        assert len(stack.block) == len(layers), f"{sname}: layer count mismatch"
        for li, (block, entry) in enumerate(zip(stack.block, layers)):
            _resize_ffn(block, entry["d_ff"])
            for kind, (parent, attr) in _attn_modules(block, sname).items():
                if entry.get(f"{kind}_pruned"):
                    setattr(parent, attr, _make_pruned_attention(
                        config, entry[f"{kind}_heads"], kind == "self", li, sname == "decoder"))
    return model


def load_pruned_model(model_dir: str) -> T5ForConditionalGeneration:
    """Load a model saved by this script (used by evaluate_model.py)."""
    from safetensors.torch import load_file

    with open(os.path.join(model_dir, PRUNING_CONFIG_NAME)) as f:
        pcfg = json.load(f)
    config = T5Config.from_pretrained(model_dir)
    model = build_from_pruning_config(config, pcfg)

    st_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(st_path):
        state = load_file(st_path)
    else:
        state = torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu")
    info = model.load_state_dict(state, strict=False)
    tied = {"lm_head.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    missing = [k for k in info.missing_keys if k not in tied]
    if missing or info.unexpected_keys:
        raise RuntimeError(f"Pruned checkpoint mismatch. Missing: {missing[:10]} "
                           f"Unexpected: {info.unexpected_keys[:10]}")
    model.tie_weights()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Unstructured pruning (baseline)
# ---------------------------------------------------------------------------

def unstructured_masks(model, sparsity: float) -> Dict[str, torch.Tensor]:
    """Global magnitude pruning over all Linear weights except lm_head."""
    params = [(n, m.weight) for n, m in model.named_modules()
              if isinstance(m, nn.Linear) and not n.endswith("lm_head")]
    all_abs = torch.cat([p.detach().abs().flatten().float().cpu() for _, p in params])
    k = int(sparsity * all_abs.numel())
    if k == 0:
        return {}
    threshold = torch.kthvalue(all_abs, k).values.item()
    masks = {}
    with torch.no_grad():
        for n, p in params:
            mask = (p.abs() > threshold).to(p.dtype)
            p.mul_(mask)
            masks[n] = mask
    return masks


def apply_masks(model, masks):
    if not masks:
        return
    mods = dict(model.named_modules())
    with torch.no_grad():
        for n, mask in masks.items():
            mods[n].weight.mul_(mask)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def sample_jsonl(path: str, n: Optional[int], seed: int) -> list:
    """Uniform random sample of n lines (reservoir sampling; whole file if n is None)."""
    rng = random.Random(seed)
    res = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            if n is None or len(res) < n:
                res.append(line)
            else:
                j = rng.randint(0, i)
                if j < n:
                    res[j] = line
    return [json.loads(l) for l in res]


def make_loader(data, tokenizer, args, shuffle):
    from evaluate_model import AssertionDataset
    ds = AssertionDataset(data, tokenizer, max_src_length=args.max_src_length,
                          max_tgt_length=args.max_tgt_length)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=True)


# ---------------------------------------------------------------------------
# Recovery fine-tuning
# ---------------------------------------------------------------------------

@torch.no_grad()
def val_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for batch in tqdm(loader, desc="Val loss", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(**batch).loss
        tot += loss.item() * batch["input_ids"].size(0)
        n += batch["input_ids"].size(0)
    return tot / max(n, 1)


def finetune(model, train_loader, val_loader, device, args, masks, save_fn):
    for m in model.modules():  # restore dropout (Taylor scoring may have disabled it)
        if isinstance(m, nn.Dropout):
            m.p = model.config.dropout_rate
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.finetune_epochs * math.ceil(len(train_loader) / args.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    best = val_loss(model, val_loader, device)
    print(f"   Val loss before fine-tuning: {best:.4f}")
    history = [{"epoch": 0, "val_loss": best}]
    save_fn(best_val=best)

    for epoch in range(1, args.finetune_epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Fine-tune epoch {epoch}")
        for step, batch in enumerate(pbar, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                apply_masks(model, masks)  # keep unstructured zeros at zero
            pbar.set_postfix(loss=f"{loss.item() * args.grad_accum:.4f}")
        vl = val_loss(model, val_loader, device)
        history.append({"epoch": epoch, "val_loss": vl})
        print(f"   Epoch {epoch}: val loss {vl:.4f} (best {best:.4f})")
        if vl < best:
            best = vl
            save_fn(best_val=best)
    return history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    return total, nonzero


def parse_layers(s):
    return [int(x) for x in s.split(",") if x.strip()] if s else []


def main():
    ap = argparse.ArgumentParser(description="Prune a fine-tuned CodeT5 model")
    ap.add_argument("--model_dir", required=True, help="Fine-tuned model to prune (HF folder)")
    ap.add_argument("--output_dir", required=True, help="Where to save the pruned model")
    ap.add_argument("--model_type", choices=["codet5", "codet5p"], default="codet5")

    g = ap.add_argument_group("structured pruning")
    g.add_argument("--ffn_ratio", type=float, default=0.0, help="Fraction of FFN neurons to remove")
    g.add_argument("--head_ratio", type=float, default=0.0, help="Fraction of attention heads to remove")
    g.add_argument("--targets", default="encoder,decoder",
                   help="Which stacks FFN/head pruning applies to: encoder, decoder or both")
    g.add_argument("--drop_encoder_layers", default="", help="Encoder block indices to remove, e.g. '3,4'")
    g.add_argument("--drop_decoder_layers", default="", help="Decoder block indices to remove, e.g. '2,4'")
    g.add_argument("--importance", choices=["magnitude", "taylor"], default="taylor")
    g.add_argument("--allocation", choices=["uniform", "global"], default="uniform")
    g.add_argument("--calib_batches", type=int, default=64, help="Batches for Taylor importance")

    g = ap.add_argument_group("unstructured pruning (baseline)")
    g.add_argument("--unstructured_sparsity", type=float, default=0.0)

    g = ap.add_argument_group("data / recovery fine-tuning")
    g.add_argument("--train_path", default="dataset/train.jsonl")
    g.add_argument("--val_path", default="dataset/val.jsonl")
    g.add_argument("--max_train_samples", type=int, default=50000,
                   help="Random training subset for calibration + fine-tuning")
    g.add_argument("--max_val_samples", type=int, default=2000)
    g.add_argument("--finetune_epochs", type=int, default=0, help="0 = no recovery fine-tuning")
    g.add_argument("--lr", type=float, default=5e-5)
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--grad_accum", type=int, default=4)
    g.add_argument("--max_src_length", type=int, default=386)
    g.add_argument("--max_tgt_length", type=int, default=64)
    g.add_argument("--num_workers", type=int, default=2)
    g.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = {t.strip() for t in args.targets.split(",") if t.strip()}

    structured = args.ffn_ratio > 0 or args.head_ratio > 0 or args.drop_encoder_layers or args.drop_decoder_layers
    if structured and args.unstructured_sparsity > 0:
        ap.error("Combine structured and unstructured pruning in two separate runs.")

    # ---- load ----
    print(f"Loading model from {args.model_dir}...")
    if args.model_type == "codet5":
        try:
            tokenizer = RobertaTokenizer.from_pretrained(args.model_dir)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if os.path.isfile(os.path.join(args.model_dir, PRUNING_CONFIG_NAME)):
        model = load_pruned_model(args.model_dir)
    else:
        model = T5ForConditionalGeneration.from_pretrained(args.model_dir)
    model.to(device)
    params_before, _ = count_params(model)
    print(f"   Parameters before: {params_before:,}")

    needs_data = (structured and args.importance == "taylor") or args.finetune_epochs > 0
    train_loader = val_loader = None
    if needs_data:
        print(f"Sampling {args.max_train_samples} training examples...")
        train_loader = make_loader(sample_jsonl(args.train_path, args.max_train_samples, args.seed),
                                   tokenizer, args, shuffle=True)
        val_loader = make_loader(sample_jsonl(args.val_path, args.max_val_samples, args.seed),
                                 tokenizer, args, shuffle=False)

    # ---- prune ----
    t0 = time.time()
    masks = {}
    if structured:
        # 1) layer dropping first, so importance is measured on the remaining network
        drop_layers(model, "encoder", parse_layers(args.drop_encoder_layers)) if args.drop_encoder_layers else None
        drop_layers(model, "decoder", parse_layers(args.drop_decoder_layers)) if args.drop_decoder_layers else None

        if args.ffn_ratio > 0 or args.head_ratio > 0:
            print(f"Computing {args.importance} importance...")
            if args.importance == "taylor":
                scores = taylor_scores(model, train_loader, device, args.calib_batches)
            else:
                scores = magnitude_scores(model)

            ffn_scores = {k: v for k, v in scores["ffn"].items() if k[0] in targets}
            head_scores = {k: v for k, v in scores["heads"].items() if k[0] in targets}
            ffn_keep = select_keep(ffn_scores, args.ffn_ratio, args.allocation, min_keep=1)
            head_keep = select_keep(head_scores, args.head_ratio, args.allocation, min_keep=1)

            for (sname, li), keep in ffn_keep.items():
                block = getattr(model, sname).block[li]
                if len(keep) < _ffn(block).wo.weight.shape[1]:
                    prune_ffn(block, keep)
            # Convert every attention module of a (stack, kind) group as soon as one
            # of them loses a head (see PrunedT5Attention).
            tables = {s: _shared_bias_table(model, s).detach().clone() for s in ("encoder", "decoder")}
            groups = {}
            for (sname, li, kind), keep in head_keep.items():
                groups.setdefault((sname, kind), []).append((li, keep))
            for (sname, kind), items in groups.items():
                stack = getattr(model, sname)
                if not any(len(k) < getattr(*_attn_modules(stack.block[li], sname)[kind]).n_heads
                           for li, k in items):
                    continue
                for li, keep in items:
                    prune_attention(model, sname, stack.block[li], kind, keep, tables[sname])
    elif args.unstructured_sparsity > 0:
        masks = unstructured_masks(model, args.unstructured_sparsity)
    prune_time = time.time() - t0

    params_after, nonzero_after = count_params(model)
    print(f"   Parameters after:  {params_after:,} ({100 * params_after / params_before:.1f}% of original), "
          f"non-zero: {nonzero_after:,}")
    arch = describe_architecture(model)
    for sname, layers in arch.items():
        print(f"   {sname}: " + " | ".join(
            f"ff={l['d_ff']} h={l['self_heads']}" + (f"/{l['cross_heads']}" if 'cross_heads' in l else "")
            for l in layers))

    # ---- save helper ----
    os.makedirs(args.output_dir, exist_ok=True)
    pcfg = {
        "source_model": os.path.abspath(args.model_dir),
        "method": "structured" if structured else ("unstructured" if masks else "none"),
        "ffn_ratio": args.ffn_ratio,
        "head_ratio": args.head_ratio,
        "targets": sorted(targets),
        "drop_encoder_layers": parse_layers(args.drop_encoder_layers),
        "drop_decoder_layers": parse_layers(args.drop_decoder_layers),
        "importance": args.importance if structured else None,
        "allocation": args.allocation if structured else None,
        "calib_batches": args.calib_batches if structured and args.importance == "taylor" else None,
        "unstructured_sparsity": args.unstructured_sparsity,
        "params_before": params_before,
        "params_after": params_after,
        "nonzero_params_after": nonzero_after,
        "prune_time_sec": prune_time,
        "finetune": {
            "epochs": args.finetune_epochs,
            "train_samples": args.max_train_samples if args.finetune_epochs else 0,
            "lr": args.lr,
            "effective_batch": args.batch_size * args.grad_accum,
        },
        "architecture": arch,
    }

    def save(best_val=None):
        if best_val is not None:
            pcfg["best_val_loss"] = best_val
        model.save_pretrained(args.output_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.output_dir)
        for fname in ("generation_config.json",):
            src = os.path.join(args.model_dir, fname)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(args.output_dir, fname))
        with open(os.path.join(args.output_dir, PRUNING_CONFIG_NAME), "w") as f:
            json.dump(pcfg, f, indent=2)

    # ---- recover ----
    if args.finetune_epochs > 0:
        print("Recovery fine-tuning...")
        pcfg["finetune"]["history"] = finetune(model, train_loader, val_loader, device, args, masks, save)
        # weights on disk are the best epoch; only refresh the metadata
        with open(os.path.join(args.output_dir, PRUNING_CONFIG_NAME), "w") as f:
            json.dump(pcfg, f, indent=2)
    else:
        save()

    print(f"\nSaved pruned model to {args.output_dir}")
    print(f"Evaluate with:\n  python evaluate_model.py --model_dir {args.output_dir} "
          f"--data_path dataset/test.jsonl")


if __name__ == "__main__":
    main()
