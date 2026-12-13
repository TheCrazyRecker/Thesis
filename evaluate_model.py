#!/usr/bin/env python
"""
Evaluate CodeT5 for assertion generation — Assert5 style.

Supports TWO model types:
1. Standard fine-tuned CodeT5 models (loaded via from_pretrained)
2. Neuroevolved student models (asymmetric architectures with projection layers)

Detection is automatic: if `architecture_config.json` exists in model_dir,
it's treated as a student model; otherwise as a standard T5 model.

Data format: reads JSONL with pre-formatted `input_text` field (FOCAL <SEP> TEST)
and `assertions` target.  Matches train_codet5_assertions.py exactly.

Evaluation with exact matching and normalization:
1. Collapse multi-line to single line (all whitespace -> single space)
2. Strip trailing semicolon
3. Normalize quotes (single -> double)
4. SKIP assertions with optional error message parameters (tree-sitter detected)
   - JUnit 4: assertEquals("msg", a, b) → SKIPPED
   - JUnit 5: assertEquals(a, b, "msg") → SKIPPED
   - Numeric deltas preserved: assertEquals(a, b, 0.01) → EVALUATED

Metrics:
- Exact Match (EM): normalized ref == normalized pred (top-1)
- Top-K: best match found in top-K predictions (top-5, top-10)
- BLEU: token-level similarity score (optional with NLTK)

Usage:
    # Standard T5 model
    python evaluate_model.py --model_dir codet5_finetuned/ --data_path data/splits/test.jsonl

    # Neuroevolved student model (best_model/ subdir from finetune_student.py)
    python evaluate_model.py --model_dir model/best_model/ --data_path data/splits/test.jsonl
"""

import argparse
import json
import os
import re
import sys
import time
from typing import List, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    T5ForConditionalGeneration,
    RobertaTokenizer,
    AutoTokenizer,
    GenerationConfig,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Tree-sitter for error message detection
# ---------------------------------------------------------------------------
TREE_SITTER_AVAILABLE = False
try:
    import tree_sitter_java as tsjava
    from tree_sitter import Language, Parser as TSParser

    _java_language = Language(tsjava.language())
    _ts_parser = TSParser(_java_language)
    TREE_SITTER_AVAILABLE = True
except ImportError:
    _ts_parser = None

# ---------------------------------------------------------------------------
# Dataset & data-loading helpers
# ---------------------------------------------------------------------------
# Try importing from train_codet5_assertions (the original training script).
# If unavailable, define them locally so this file is self-contained AND still
# importable by finetune_student.py.
# ---------------------------------------------------------------------------
_IMPORTED_FROM_TRAIN = False
try:
    from train_codet5_assertions import (
        AssertionDataset as _AssertionDataset,
        load_split_dataset as _load_split_dataset,
    )
    _IMPORTED_FROM_TRAIN = True
except ImportError:
    pass


def load_split_dataset(path: str, max_samples: int = None) -> list:
    """Load a JSONL dataset split. Each line must have 'focal_context' and 'assertion'."""
    if _IMPORTED_FROM_TRAIN:
        return _load_split_dataset(path, max_samples=max_samples)

    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
            if max_samples and len(data) >= max_samples:
                break
    return data


class AssertionDataset(Dataset):
    """Tokenised assertion-generation dataset.

    Falls through to the version in ``train_codet5_assertions`` when available
    so behaviour stays identical; otherwise provides a compatible stand-in.
    """

    def __new__(cls, *args, **kwargs):
        if _IMPORTED_FROM_TRAIN:
            return _AssertionDataset(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, data, tokenizer, max_src_length=386, max_tgt_length=64):
        if _IMPORTED_FROM_TRAIN:
            # Already constructed by __new__
            return
        self.data = data
        self.tokenizer = tokenizer
        self.max_src_length = max_src_length
        self.max_tgt_length = max_tgt_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        source = item.get("input_text", item.get("focal_context", item.get("input", "")))
        target = item.get("assertions", item.get("assertion", item.get("target", "")))
        if isinstance(target, list):
            target = target[0] if target else ""

        src_enc = self.tokenizer(
            source,
            max_length=self.max_src_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tgt_enc = self.tokenizer(
            target,
            max_length=self.max_tgt_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = tgt_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": src_enc["input_ids"].squeeze(),
            "attention_mask": src_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


# Optional BLEU
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Assertion normalization
# ---------------------------------------------------------------------------

def normalize_assertion(s: str) -> str:
    """
    Normalize assertion for exact matching.

    Steps:
    1. Collapse multi-line to single line (all whitespace -> single space)
    2. Strip trailing semicolon
    3. Normalize quotes (single -> double)

    NOTE: Error message stripping is NOT done here. Instead, samples with
    error messages are detected by has_error_message() and SKIPPED entirely.
    This avoids the risk of corrupting legitimate string arguments.
    """
    if s is None:
        return ""

    # Step 1: Collapse all whitespace (including newlines) to single space
    s = re.sub(r'\s+', ' ', s).strip()

    # Step 2: Remove trailing semicolon
    s = s.rstrip(';').strip()

    # Step 3: Normalize quotes (single -> double for comparison)
    s = re.sub(r"'([^']*)'", r'"\1"', s)

    return s


# ---------------------------------------------------------------------------
# Error message detection (tree-sitter based)
# ---------------------------------------------------------------------------

# Min args WITHOUT message for each assertion type
_MIN_ARGS = {
    'assertEquals': 2,
    'assertNotEquals': 2,
    'assertSame': 2,
    'assertNotSame': 2,
    'assertArrayEquals': 2,
    'assertTrue': 1,
    'assertFalse': 1,
    'assertNull': 1,
    'assertNotNull': 1,
    'assertThrows': 2,
    'fail': 0,
}


def _find_invocation(node):
    """Recursively find the outermost method_invocation node."""
    if node.type == "method_invocation":
        return node
    for child in node.children:
        result = _find_invocation(child)
        if result:
            return result
    return None


def _get_method_name(invoc_node):
    """Extract the base method name from a method_invocation node."""
    name_node = invoc_node.child_by_field_name("name")
    if name_node:
        return name_node.text.decode('utf8')
    for child in invoc_node.children:
        if child.type == "identifier":
            return child.text.decode('utf8')
    return None


def _get_argument_nodes(invoc_node):
    """Get the argument list nodes from a method_invocation."""
    arg_list = invoc_node.child_by_field_name("arguments")
    if not arg_list:
        for child in invoc_node.children:
            if child.type == "argument_list":
                arg_list = child
                break
    if not arg_list:
        return []
    return list(arg_list.named_children)


def _is_string_like(node):
    """Check if a node is a string literal or string concatenation."""
    if node.type == "string_literal":
        return True
    if node.type == "binary_expression":
        for child in node.children:
            if child.type == "+":
                named = node.named_children
                return (len(named) == 2
                        and _is_string_like(named[0])
                        and _is_string_like(named[1]))
    return False


def _is_numeric_literal(node):
    """Check if a node is a numeric literal (for delta detection)."""
    if node.type in ("decimal_integer_literal", "decimal_floating_point_literal",
                      "hex_integer_literal", "octal_integer_literal",
                      "binary_integer_literal"):
        return True
    if node.type == "unary_expression":
        for child in node.named_children:
            if _is_numeric_literal(child):
                return True
    return False


def has_error_message(assertion: str) -> bool:
    """
    Detect if a JUnit assertion contains an optional error message parameter.
    Uses tree-sitter for accurate AST-based argument detection.

    Handles:
    - JUnit 4: message as first argument  — assertEquals("msg", a, b)
    - JUnit 5: message as last argument   — assertEquals(a, b, "msg")
    - Preserves numeric deltas            — assertEquals(a, b, 0.01) → False

    Returns:
        True  — assertion has an error message (should be SKIPPED)
        False — assertion is clean (should be EVALUATED)
    """
    if not TREE_SITTER_AVAILABLE or not assertion:
        return False

    code = assertion.strip().rstrip(';') + ";"
    wrapper = f"class X {{ void t() {{ {code} }} }}"
    source = wrapper.encode('utf8')
    tree = _ts_parser.parse(source)

    if tree.root_node.has_error:
        source = code.encode('utf8')
        tree = _ts_parser.parse(source)
        if tree.root_node.has_error:
            return False

    invoc = _find_invocation(tree.root_node)
    if not invoc:
        return False

    method_name = _get_method_name(invoc)
    if not method_name or method_name not in _MIN_ARGS:
        return False

    args = _get_argument_nodes(invoc)
    min_args = _MIN_ARGS[method_name]

    if len(args) != min_args + 1:
        return False

    # JUnit 5: last arg is string (not numeric delta)
    if _is_string_like(args[-1]) and not _is_numeric_literal(args[-1]):
        return True

    # JUnit 4: first arg is string
    if _is_string_like(args[0]):
        return True

    return False


def tokenize_assertion(assertion: str) -> List[str]:
    """Tokenize assertion into tokens for BLEU."""
    if not assertion:
        return []
    tokens = re.findall(r'\w+|[^\w\s]', assertion)
    return [t for t in tokens if t.strip()]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _is_student_model(model_dir: str) -> bool:
    """Check if model_dir contains a neuroevolved student model."""
    return os.path.isfile(os.path.join(model_dir, "architecture_config.json"))


def _load_student_model(model_dir: str, tokenizer):
    """
    Reconstruct a neuroevolved student model (including asymmetric projection
    layers) and load its trained weights.

    Uses lazy imports from finetune_student / student_model to avoid circular
    imports (finetune_student imports AssertionDataset from *this* file).
    """
    from student_model import StudentArchitectureConfig
    from finetune_student import create_student_model

    # 1. Load architecture config
    arch_path = os.path.join(model_dir, "architecture_config.json")
    with open(arch_path, "r") as f:
        arch_dict = json.load(f)
    arch_config = StudentArchitectureConfig.from_dict(arch_dict)

    print(f"   Student architecture detected")
    print(f"     Encoder: {arch_config.encoder_layers}L, {arch_config.encoder_d_model}D, "
          f"{arch_config.encoder_d_ff}FF, {arch_config.encoder_num_heads}H")
    print(f"     Decoder: {arch_config.decoder_layers}L, {arch_config.decoder_d_model}D, "
          f"{arch_config.decoder_d_ff}FF, {arch_config.decoder_num_heads}H")
    is_asymmetric = arch_config.is_asymmetric()
    print(f"     Type: {'Asymmetric' if is_asymmetric else 'Symmetric'}")

    # 2. Pre-load state_dict to infer the correct vocab_size from the
    #    embedding shape.  This handles old checkpoints where
    #    architecture_config.json didn't store vocab_size.
    weight_candidates = [
        "best_model.pt",
        "student_model.pt",
        "pytorch_model.bin",
    ]
    state_dict = None
    weights_file = None
    for fname in weight_candidates:
        fpath = os.path.join(model_dir, fname)
        if os.path.isfile(fpath):
            weights_file = fname
            state_dict = torch.load(fpath, map_location="cpu")
            break

    if state_dict is None:
        try:
            hf_model = T5ForConditionalGeneration.from_pretrained(model_dir)
            state_dict = hf_model.state_dict()
            weights_file = "from_pretrained"
            del hf_model
        except Exception as e:
            raise FileNotFoundError(
                f"No loadable weights in {model_dir}. "
                f"Expected one of: {weight_candidates}. Error: {e}"
            )

    # Infer vocab_size from the saved shared embedding
    saved_vocab_size = None
    for key in ("shared.weight", "encoder.embed_tokens.weight",
                "decoder.embed_tokens.weight"):
        if key in state_dict:
            saved_vocab_size = state_dict[key].shape[0]
            break

    config_vocab = getattr(arch_config, "vocab_size", None)
    tokenizer_vocab = len(tokenizer)

    # Decide which vocab_size to use:
    # 1) Saved weights are ground truth (they define the actual model)
    # 2) Fall back to tokenizer length
    # 3) Fall back to arch_config
    if saved_vocab_size is not None:
        target_vocab = saved_vocab_size
        if target_vocab != tokenizer_vocab:
            print(f"   ⚠️ Vocab mismatch: state_dict has {saved_vocab_size}, "
                  f"tokenizer has {tokenizer_vocab}")
            print(f"      Using state_dict vocab_size={saved_vocab_size} "
                  f"(model will be rebuilt to match saved weights)")
    else:
        target_vocab = tokenizer_vocab

    # Override arch_config vocab_size so create_student_model uses the right one
    arch_config.vocab_size = target_vocab

    # 3. Rebuild architecture (creates projection layers, patches forward, etc.)
    model = create_student_model(arch_config, tokenizer)

    # If saved embedding is larger than tokenizer, resize to match saved weights
    if saved_vocab_size is not None and saved_vocab_size != len(tokenizer):
        model.resize_token_embeddings(saved_vocab_size)

    # 4. Load weights
    print(f"   Loading weights from {weights_file}...")
    info = model.load_state_dict(state_dict, strict=False)
    if info.missing_keys:
        real_missing = [k for k in info.missing_keys
                        if "embed_tokens" not in k]
        if real_missing:
            print(f"   ⚠️ Missing keys: {real_missing[:10]}"
                  f"{'...' if len(real_missing) > 10 else ''}")
    if info.unexpected_keys:
        print(f"   ⚠️ Unexpected keys: {info.unexpected_keys[:10]}"
              f"{'...' if len(info.unexpected_keys) > 10 else ''}")

    params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Student model loaded ({params:,} params, {params / 1e6:.1f}M)")

    return model


def _load_standard_model(model_dir: str):
    """Load a standard fine-tuned T5 model via from_pretrained."""
    print(f"   Standard T5 model detected")
    model = T5ForConditionalGeneration.from_pretrained(model_dir)
    params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Model loaded ({params:,} params, {params / 1e6:.1f}M)")
    return model


def _is_pruned_model(model_dir: str) -> bool:
    """Check if model_dir contains a model saved by prune_model.py."""
    return os.path.isfile(os.path.join(model_dir, "pruning_config.json"))


def _load_pruned_model(model_dir: str):
    from prune_model import load_pruned_model
    with open(os.path.join(model_dir, "pruning_config.json")) as f:
        pcfg = json.load(f)
    print(f"   Pruned model detected (method={pcfg.get('method')}, "
          f"ffn_ratio={pcfg.get('ffn_ratio')}, head_ratio={pcfg.get('head_ratio')}, "
          f"sparsity={pcfg.get('unstructured_sparsity')})")
    model = load_pruned_model(model_dir)
    params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Model loaded ({params:,} params, {params / 1e6:.1f}M)")
    return model


def load_model(model_dir: str, tokenizer):
    """
    Auto-detect model type and load accordingly.
    Returns a T5ForConditionalGeneration (or compatible) model.
    """
    if _is_pruned_model(model_dir):
        return _load_pruned_model(model_dir)
    if _is_student_model(model_dir):
        return _load_student_model(model_dir, tokenizer)
    else:
        return _load_standard_model(model_dir)


# ---------------------------------------------------------------------------
# Efficiency measurement
# ---------------------------------------------------------------------------

class EnergyMeter:
    """GPU energy via NVML (pip install nvidia-ml-py). Silently disabled if unavailable."""

    def __init__(self, device):
        self.handle = None
        self.start_mj = None
        if device.type != "cuda":
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            idx = device.index if device.index is not None else torch.cuda.current_device()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self._pynvml = pynvml
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)  # check support
        except Exception as e:
            print(f"   ⚠️  GPU energy measurement unavailable ({type(e).__name__}: {e})")
            self.handle = None

    def start(self):
        if self.handle is not None:
            self.start_mj = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)

    def stop_joules(self):
        if self.handle is None or self.start_mj is None:
            return None
        return (self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) - self.start_mj) / 1000.0


def model_disk_size_mb(model_dir: str) -> float:
    exts = (".safetensors", ".bin", ".pt")
    return sum(os.path.getsize(os.path.join(model_dir, f)) for f in os.listdir(model_dir)
               if f.endswith(exts)) / 1e6


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, tokenizer, dataloader, device, args) -> Dict[str, Any]:
    """Evaluate with exact string matching, skipping assertions with error messages."""
    model.eval()
    model.config.use_cache = True

    # Use model's own token IDs (set during training) for generation
    pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else tokenizer.pad_token_id
    dec_start_id = model.config.decoder_start_token_id if model.config.decoder_start_token_id is not None else pad_id
    # For decoding labels, use tokenizer's pad_token_id
    decode_pad_id = tokenizer.pad_token_id

    em = 0  # Exact match
    top5 = top10 = 0
    total_bleu = 0.0
    total_samples = 0
    skipped_error_msg = 0
    smooth = SmoothingFunction().method4 if NLTK_AVAILABLE else None

    examples = []

    print("\nStarting evaluation (exact matching with normalization)...")
    if TREE_SITTER_AVAILABLE:
        print("   ✅ Tree-sitter: skipping assertions with error message parameters")
    else:
        print("   ⚠️  Tree-sitter unavailable: cannot detect error messages, evaluating all samples")

    with torch.no_grad():
        amp_ctx = torch.cuda.amp.autocast(enabled=args.fp16)
        with amp_ctx:
            for batch in tqdm(dataloader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                # Decode references
                refs = []
                for lab in labels:
                    lab = lab.clone()
                    lab[lab == -100] = decode_pad_id
                    refs.append(tokenizer.decode(lab, skip_special_tokens=True))

                # Check which refs have error messages BEFORE generating
                # (to potentially skip generation for those samples)
                ref_has_msg = [has_error_message(ref) for ref in refs]

                # Count skipped but still need to generate for non-skipped
                # Generate for all since batch generation is more efficient
                gen_kw = {
                    "num_beams": args.num_beams,
                    "max_new_tokens": args.max_tgt_length,
                    "early_stopping": True,
                    "length_penalty": 1.0,
                    "num_return_sequences": args.top_k,
                    "pad_token_id": pad_id,
                    "decoder_start_token_id": dec_start_id,
                }
                gen_cfg = GenerationConfig.from_dict(gen_kw)

                sequences = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    generation_config=gen_cfg,
                )

                # Reshape for top-k
                sequences = sequences.view(input_ids.size(0), args.top_k, -1)

                for b in range(input_ids.size(0)):
                    ref_text = refs[b]

                    # Skip assertions with error messages
                    if ref_has_msg[b]:
                        skipped_error_msg += 1
                        continue

                    hyps = [tokenizer.decode(sequences[b, k], skip_special_tokens=True)
                            for k in range(sequences.size(1))]

                    total_samples += 1

                    # Normalize reference
                    ref_norm = normalize_assertion(ref_text)

                    # Find match in top-k
                    match_pos = -1
                    for idx, hyp in enumerate(hyps):
                        hyp_norm = normalize_assertion(hyp)
                        if ref_norm == hyp_norm:
                            match_pos = idx
                            break

                    # Update metrics
                    if match_pos == 0:
                        em += 1
                    if match_pos != -1:
                        if match_pos < 5:
                            top5 += 1
                        if match_pos < 10:
                            top10 += 1

                    # BLEU (top-1 prediction)
                    bleu = 0.0
                    if NLTK_AVAILABLE:
                        ref_tokens = tokenize_assertion(ref_norm)
                        hyp_tokens = tokenize_assertion(normalize_assertion(hyps[0]))
                        if ref_tokens and hyp_tokens:
                            bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smooth)
                            total_bleu += bleu

                    # Store examples
                    if len(examples) < 100:
                        examples.append({
                            'reference_original': ref_text,
                            'reference_normalized': ref_norm,
                            'prediction_top1_original': hyps[0],
                            'prediction_top1_normalized': normalize_assertion(hyps[0]),
                            'match_at_position': match_pos,
                            'is_correct': match_pos == 0,
                            'bleu': bleu,
                        })

    results = {
        "exact_match_top1": em / total_samples if total_samples > 0 else 0.0,
        "top_5_accuracy": top5 / total_samples if total_samples > 0 else 0.0,
        "top_10_accuracy": top10 / total_samples if total_samples > 0 else 0.0,
        "bleu_score": total_bleu / total_samples if total_samples > 0 else 0.0,
        "total_samples": total_samples,
        "skipped_error_message": skipped_error_msg,
        "examples": examples,
    }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Evaluate CodeT5 for assertion generation")
    ap.add_argument("--model_dir", "--model", type=str, required=True,
                    help="Directory containing trained model (standard T5 or student best_model/)")
    ap.add_argument("--tokenizer", type=str, default=None,
                    help="Optional: override tokenizer path (defaults to model_dir)")
    ap.add_argument("--data_path", type=str, required=True, help="Path to test.jsonl")
    ap.add_argument("--model_type", type=str, choices=["codet5", "codet5p"], default="codet5")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_src_length", type=int, default=386, help="Must match training (386 for Assert5)")
    ap.add_argument("--max_tgt_length", type=int, default=64)
    ap.add_argument("--num_beams", type=int, default=10)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--max_samples", type=int, default=None)
    args = ap.parse_args()

    set_seed(args.seed)

    print("\n" + "=" * 70)
    print("CodeT5 Evaluation - Exact Matching with Normalization")
    print("=" * 70)
    print(f"Model: {args.model_dir}")
    print(f"Data: {args.data_path}")
    print(f"Beam search: num_beams={args.num_beams}, top_k={args.top_k}")
    print("=" * 70 + "\n")

    # Load tokenizer (from --tokenizer if provided, else from model_dir)
    tokenizer_path = args.tokenizer if args.tokenizer else args.model_dir
    print(f"Loading tokenizer from {tokenizer_path}...")
    if args.model_type == "codet5":
        try:
            tokenizer = RobertaTokenizer.from_pretrained(tokenizer_path)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.model_max_length = max(getattr(tokenizer, "model_max_length", 1024), args.max_src_length * 2)

    # Load model (auto-detects standard T5 vs student)
    print(f"Loading model from {args.model_dir}...")
    model = load_model(args.model_dir, tokenizer)

    # Use the model's own config values (set during training) if available;
    # only fall back to tokenizer IDs if the model config has None.
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = model.config.pad_token_id

    model.config.use_cache = True

    print(f"   Token IDs: pad={model.config.pad_token_id}, "
          f"eos={model.config.eos_token_id}, "
          f"decoder_start={model.config.decoder_start_token_id}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    model.to(device)

    # Load data
    raw = load_split_dataset(args.data_path, max_samples=args.max_samples)

    # Create dataset
    print("Creating dataset...")
    ds = AssertionDataset(
        raw, tokenizer,
        max_src_length=args.max_src_length,
        max_tgt_length=args.max_tgt_length
    )

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"Evaluation dataset: {len(ds):,} samples")
    print(f"Total batches: {len(dl)}\n")

    # Evaluate (timed; GPU energy if NVML works)
    energy = EnergyMeter(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    energy.start()
    t_start = time.perf_counter()
    results = evaluate(model, tokenizer, dl, device, args)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    joules = energy.stop_joules()

    total_params = sum(p.numel() for p in model.parameters())
    nonzero_params = sum(int((p != 0).sum()) for p in model.parameters())
    results["efficiency"] = {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "disk_size_mb": model_disk_size_mb(args.model_dir),
        "eval_time_sec": elapsed,
        "samples_per_sec": len(ds) / elapsed if elapsed > 0 else None,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None,
        "gpu_energy_joules": joules,
        "gpu_energy_joules_per_sample": joules / len(ds) if joules is not None else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    # Save results
    out_dir = os.path.join(args.model_dir, "eval_outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "results.json")

    # Detect model type for metadata
    is_student = _is_student_model(args.model_dir)
    is_pruned = _is_pruned_model(args.model_dir)
    model_kind = "pruned" if is_pruned else ("student" if is_student else "standard_t5")
    results["eval_config"] = {
        "data_path": args.data_path,
        "model_dir": args.model_dir,
        "model_type": model_kind,
        "num_beams": args.num_beams,
        "top_k": args.top_k,
        "batch_size": args.batch_size,
        "total_in_dataset": len(ds),
        "samples_evaluated": results["total_samples"],
        "skipped_error_message": results["skipped_error_message"],
        "max_src_length": args.max_src_length,
        "tree_sitter_available": TREE_SITTER_AVAILABLE,
    }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print results
    print("=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(f"Model type:        {model_kind}")
    print(f"Top-1 Exact Match: {results['exact_match_top1']:.4f}")
    print(f"Top-5 Accuracy:    {results['top_5_accuracy']:.4f}")
    print(f"Top-10 Accuracy:   {results['top_10_accuracy']:.4f}")
    print(f"BLEU Score:        {results['bleu_score']:.4f}")
    print(f"Evaluated Samples: {results['total_samples']:,}")
    print(f"Skipped (err msg): {results['skipped_error_message']:,}")
    print(f"Total in dataset:  {len(ds):,}")
    eff = results["efficiency"]
    print(f"Parameters:        {eff['total_params']:,} (non-zero {eff['nonzero_params']:,})")
    print(f"Disk size:         {eff['disk_size_mb']:.1f} MB")
    print(f"Eval time:         {eff['eval_time_sec']:.1f} s ({eff['samples_per_sec']:.2f} samples/s)")
    if eff["peak_gpu_mem_mb"] is not None:
        print(f"Peak GPU memory:   {eff['peak_gpu_mem_mb']:.0f} MB")
    if eff["gpu_energy_joules"] is not None:
        print(f"GPU energy:        {eff['gpu_energy_joules']:.1f} J "
              f"({eff['gpu_energy_joules_per_sample']:.3f} J/sample)")
    print("=" * 70)

    # Print sample predictions
    print("\nSample Predictions (first 10):")
    print("-" * 70)
    for i, ex in enumerate(results['examples'][:10], 1):
        print(f"\n{i}. Reference:")
        print(f"   {ex['reference_original']}")
        print(f"   Normalized: {ex['reference_normalized']}")
        print(f"\n   Prediction:")
        print(f"   {ex['prediction_top1_original']}")
        print(f"   Normalized: {ex['prediction_top1_normalized']}")
        print(
            f"\n   Match at position: {ex['match_at_position']} | Correct: {ex['is_correct']} | BLEU: {ex['bleu']:.4f}")

    print(f"\n\nResults saved to: {out_path}\n")


if __name__ == "__main__":
    main()