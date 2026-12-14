#!/usr/bin/env python
"""
Grid search over pruning configurations for one model.

For every configuration this script
  1. runs prune_model.py (pruning, optionally followed by recovery fine-tuning),
  2. runs evaluate_model.py on a fixed, random subset of the test set,
  3. appends one row with the settings, accuracy and efficiency metrics to a CSV,
  4. deletes the pruned model again (unless KEEP_MODELS is True) to save disk.

Each step runs in its own process, so a crash or out-of-memory error in one
configuration is recorded in the CSV and the grid simply continues. The grid
can be stopped and restarted at any time: configurations that already have a
successful row in the CSV are skipped.

The only command-line argument is the model to prune; everything else is set
in the CONFIGURATION section below.

Usage:
    python run_pruning_grid.py --model_dir models/codet5-small/best_model

Output (results/grid_<model name>/):
    grid_results.csv        one row per configuration
    test_subset.jsonl       the evaluation subset (identical for every run)
    runs/<run_id>/          logs, pruning_config.json and results.json per run
"""

import argparse
import csv
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time

# ===========================================================================
# CONFIGURATION
# ===========================================================================

# ---- Grid ------------------------------------------------------------------
# Structured width pruning: full Cartesian product of these
FFN_RATIOS = [0.0, 0.25, 0.5, 0.75]           # fraction of FFN neurons removed
HEAD_RATIOS = [0.0, 0.25, 0.5]                # fraction of attention heads removed
IMPORTANCE = ["magnitude", "taylor"]
ALLOCATION = ["uniform", "global"]
TARGETS = ["encoder", "decoder", "encoder,decoder"]

# Depth pruning: every combination of these (block 0 cannot be dropped)
DROP_DECODER_LAYERS = [[], [5], [3, 5], [1, 3, 5]]
DROP_ENCODER_LAYERS = [[], [5], [3, 5]]

# Depth + width combined (fixed importance/allocation/targets to keep it small)
COMBINED_DROP_DECODER = [[5], [3, 5]]
COMBINED_DROP_ENCODER = [[], [5]]
COMBINED_FFN_RATIOS = [0.25, 0.5]
COMBINED_HEAD_RATIOS = [0.0, 0.25]
COMBINED_IMPORTANCE = "taylor"
COMBINED_ALLOCATION = "global"
COMBINED_TARGETS = "encoder,decoder"

# Unstructured baseline
UNSTRUCTURED_SPARSITIES = [0.3, 0.5, 0.7, 0.9]

# Every configuration is run without and with recovery fine-tuning
FINETUNE_EPOCHS = [0, 1]

# ---- Budgets (identical for every configuration, so runs are comparable) ----
FINETUNE_TRAIN_SAMPLES = 20000   # random subset of the training set
FINETUNE_VAL_SAMPLES = 1000      # for picking the best epoch
CALIB_BATCHES = 64               # Taylor importance batches (x PRUNE_BATCH_SIZE)
PRUNE_BATCH_SIZE = 8
GRAD_ACCUM = 4                   # effective fine-tuning batch = 32
LEARNING_RATE = 5e-5

EVAL_SAMPLES = 1000              # random, fixed subset of the test set (None = all)
EVAL_BATCH_SIZE = 16
NUM_BEAMS = 10
TOP_K = 10

# ---- Paths / misc ------------------------------------------------------------
TRAIN_PATH = "dataset/train.jsonl"
VAL_PATH = "dataset/val.jsonl"
TEST_PATH = "dataset/test.jsonl"
RESULTS_ROOT = "results"
KEEP_MODELS = False              # pruned models are ~100-250 MB each
SEED = 42

# ===========================================================================

HERE = os.path.dirname(os.path.abspath(__file__))

CSV_FIELDS = [
    "run_id", "family", "status",
    # settings
    "ffn_ratio", "head_ratio", "importance", "allocation", "targets",
    "drop_encoder_layers", "drop_decoder_layers", "unstructured_sparsity",
    "finetune_epochs", "finetune_train_samples",
    # size
    "params_total", "params_nonzero", "params_pct_of_original",
    "nonzero_pct_of_original", "disk_size_mb",
    # accuracy
    "exact_match_top1", "top_5_accuracy", "top_10_accuracy", "bleu_score",
    "samples_evaluated", "skipped_error_message",
    # efficiency
    "eval_time_sec", "samples_per_sec", "peak_gpu_mem_mb",
    "gpu_energy_joules", "gpu_energy_joules_per_sample",
    # training
    "val_loss_before_finetune", "best_val_loss",
    "prune_wall_sec", "eval_wall_sec",
    # bookkeeping
    "architecture", "model_dir", "error",
]


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def _layers_str(layers):
    return ",".join(str(i) for i in layers)


def _run_id(cfg):
    parts = [cfg["family"]]
    if cfg["family"] in ("width", "combined"):
        parts += [f"ffn{cfg['ffn_ratio']:.2f}", f"head{cfg['head_ratio']:.2f}",
                  cfg["importance"], cfg["allocation"],
                  {"encoder": "enc", "decoder": "dec", "encoder,decoder": "encdec"}[cfg["targets"]]]
    if cfg["drop_encoder_layers"]:
        parts.append("dropenc" + "-".join(map(str, cfg["drop_encoder_layers"])))
    if cfg["drop_decoder_layers"]:
        parts.append("dropdec" + "-".join(map(str, cfg["drop_decoder_layers"])))
    if cfg["family"] == "unstructured":
        parts.append(f"sparsity{cfg['unstructured_sparsity']:.2f}")
    parts.append(f"ft{cfg['finetune_epochs']}")
    return "_".join(parts)


def _base_cfg(family, ft):
    return {
        "family": family, "ffn_ratio": 0.0, "head_ratio": 0.0,
        "importance": None, "allocation": None, "targets": None,
        "drop_encoder_layers": [], "drop_decoder_layers": [],
        "unstructured_sparsity": 0.0, "finetune_epochs": ft,
    }


def build_grid():
    grid = []
    for ft in FINETUNE_EPOCHS:
        # unpruned reference (with ft>0 it shows the effect of the extra training alone)
        grid.append(_base_cfg("baseline", ft))

        for s in UNSTRUCTURED_SPARSITIES:
            c = _base_cfg("unstructured", ft)
            c["unstructured_sparsity"] = s
            grid.append(c)

        for dd, de in itertools.product(DROP_DECODER_LAYERS, DROP_ENCODER_LAYERS):
            if not dd and not de:
                continue
            c = _base_cfg("depth", ft)
            c["drop_decoder_layers"], c["drop_encoder_layers"] = dd, de
            grid.append(c)

        for f, h, imp, alloc, tgt in itertools.product(
                FFN_RATIOS, HEAD_RATIOS, IMPORTANCE, ALLOCATION, TARGETS):
            if f == 0 and h == 0:
                continue
            c = _base_cfg("width", ft)
            c.update(ffn_ratio=f, head_ratio=h, importance=imp, allocation=alloc, targets=tgt)
            grid.append(c)

        for dd, de, f, h in itertools.product(
                COMBINED_DROP_DECODER, COMBINED_DROP_ENCODER,
                COMBINED_FFN_RATIOS, COMBINED_HEAD_RATIOS):
            c = _base_cfg("combined", ft)
            c.update(drop_decoder_layers=dd, drop_encoder_layers=de, ffn_ratio=f, head_ratio=h,
                     importance=COMBINED_IMPORTANCE, allocation=COMBINED_ALLOCATION,
                     targets=COMBINED_TARGETS)
            grid.append(c)

    seen, unique = set(), []
    for c in grid:
        c["run_id"] = _run_id(c)
        if c["run_id"] not in seen:
            seen.add(c["run_id"])
            unique.append(c)
    return unique


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_test_subset(out_path):
    """Fixed random subset of the test set, shared by all runs (reservoir sampling)."""
    if os.path.isfile(out_path):
        return
    if EVAL_SAMPLES is None:
        shutil.copy(TEST_PATH, out_path)
        return
    rng = random.Random(SEED)
    res = []
    with open(TEST_PATH) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            if len(res) < EVAL_SAMPLES:
                res.append(line)
            else:
                j = rng.randint(0, i)
                if j < EVAL_SAMPLES:
                    res[j] = line
    with open(out_path, "w") as f:
        f.writelines(l if l.endswith("\n") else l + "\n" for l in res)


def load_done(csv_path):
    if not os.path.isfile(csv_path):
        return set()
    with open(csv_path, newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f) if row.get("status") == "ok"}


def append_row(csv_path, row):
    new = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_logged(cmd, log_path):
    """Run a command, stream output to a log file, return (returncode, seconds)."""
    t0 = time.time()
    with open(log_path, "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    return proc.returncode, time.time() - t0


def log_tail(log_path, n=15):
    try:
        with open(log_path) as f:
            lines = [l.rstrip() for l in f if l.strip() and "it/s" not in l]
        return " | ".join(lines[-n:])[-1500:]
    except OSError:
        return ""


def prune_cmd(cfg, model_dir, out_dir):
    cmd = [sys.executable, os.path.join(HERE, "prune_model.py"),
           "--model_dir", model_dir, "--output_dir", out_dir,
           "--train_path", TRAIN_PATH, "--val_path", VAL_PATH,
           "--max_train_samples", str(FINETUNE_TRAIN_SAMPLES),
           "--max_val_samples", str(FINETUNE_VAL_SAMPLES),
           "--finetune_epochs", str(cfg["finetune_epochs"]),
           "--batch_size", str(PRUNE_BATCH_SIZE), "--grad_accum", str(GRAD_ACCUM),
           "--lr", str(LEARNING_RATE), "--calib_batches", str(CALIB_BATCHES),
           "--seed", str(SEED)]
    if cfg["ffn_ratio"] > 0:
        cmd += ["--ffn_ratio", str(cfg["ffn_ratio"])]
    if cfg["head_ratio"] > 0:
        cmd += ["--head_ratio", str(cfg["head_ratio"])]
    if cfg["importance"]:
        cmd += ["--importance", cfg["importance"]]
    if cfg["allocation"]:
        cmd += ["--allocation", cfg["allocation"]]
    if cfg["targets"]:
        cmd += ["--targets", cfg["targets"]]
    if cfg["drop_encoder_layers"]:
        cmd += ["--drop_encoder_layers", _layers_str(cfg["drop_encoder_layers"])]
    if cfg["drop_decoder_layers"]:
        cmd += ["--drop_decoder_layers", _layers_str(cfg["drop_decoder_layers"])]
    if cfg["unstructured_sparsity"] > 0:
        cmd += ["--unstructured_sparsity", str(cfg["unstructured_sparsity"])]
    return cmd


def eval_cmd(model_dir, data_path):
    return [sys.executable, os.path.join(HERE, "evaluate_model.py"),
            "--model_dir", model_dir, "--data_path", data_path,
            "--batch_size", str(EVAL_BATCH_SIZE), "--num_beams", str(NUM_BEAMS),
            "--top_k", str(TOP_K), "--num_workers", "2", "--seed", str(SEED)]


def settings_row(cfg):
    return {
        "run_id": cfg["run_id"], "family": cfg["family"],
        "ffn_ratio": cfg["ffn_ratio"], "head_ratio": cfg["head_ratio"],
        "importance": cfg["importance"] or "", "allocation": cfg["allocation"] or "",
        "targets": cfg["targets"] or "",
        "drop_encoder_layers": _layers_str(cfg["drop_encoder_layers"]),
        "drop_decoder_layers": _layers_str(cfg["drop_decoder_layers"]),
        "unstructured_sparsity": cfg["unstructured_sparsity"],
        "finetune_epochs": cfg["finetune_epochs"],
        "finetune_train_samples": FINETUNE_TRAIN_SAMPLES if cfg["finetune_epochs"] else 0,
    }


def compact_arch(arch):
    """e.g. 'enc[ff=1024 h=8,...] dec[ff=1024 h=8/8,...]' for the CSV."""
    out = []
    for sname, layers in arch.items():
        cells = []
        for l in layers:
            h = str(l["self_heads"]) + (f"/{l['cross_heads']}" if "cross_heads" in l else "")
            cells.append(f"ff={l['d_ff']} h={h}")
        out.append(f"{sname[:3]}[{'; '.join(cells)}]")
    return " ".join(out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Grid search over pruning configurations")
    ap.add_argument("--model_dir", required=True, help="Fine-tuned model to prune")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    if not os.path.isdir(model_dir):
        sys.exit(f"Model directory not found: {model_dir}")
    # e.g. models/codet5-small/best_model -> codet5-small
    name = os.path.basename(model_dir.rstrip("/"))
    if name == "best_model":
        name = os.path.basename(os.path.dirname(model_dir.rstrip("/")))

    out_root = os.path.join(HERE, RESULTS_ROOT, f"grid_{name}")
    runs_root = os.path.join(out_root, "runs")
    os.makedirs(runs_root, exist_ok=True)
    csv_path = os.path.join(out_root, "grid_results.csv")
    subset_path = os.path.join(out_root, "test_subset.jsonl")
    make_test_subset(subset_path)

    grid = build_grid()
    done = load_done(csv_path)
    todo = [c for c in grid if c["run_id"] not in done]

    with open(os.path.join(out_root, "grid_settings.json"), "w") as f:
        json.dump({k: v for k, v in globals().items() if k.isupper() and k not in ("HERE", "CSV_FIELDS")}
                  | {"model_dir": model_dir}, f, indent=2)

    n_ft = sum(1 for c in todo if c["finetune_epochs"])
    print("=" * 70)
    print(f"Pruning grid for {model_dir}")
    print(f"  configurations: {len(grid)} total, {len(done)} already done, {len(todo)} to run "
          f"({n_ft} with fine-tuning)")
    by_family = {}
    for c in todo:
        by_family[c["family"]] = by_family.get(c["family"], 0) + 1
    print("  to run by family: " + ", ".join(f"{k}={v}" for k, v in by_family.items()))
    print(f"  evaluation: {EVAL_SAMPLES or 'all'} test samples, beams={NUM_BEAMS}, top_k={TOP_K}")
    print(f"  results: {csv_path}")
    print("=" * 70)

    params_original = None
    grid_t0 = time.time()
    for i, cfg in enumerate(todo, 1):
        rid = cfg["run_id"]
        run_dir = os.path.join(runs_root, rid)
        model_out = os.path.join(run_dir, "model")
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)  # leftovers of an interrupted/failed attempt
        os.makedirs(run_dir)

        elapsed = time.time() - grid_t0
        eta = elapsed / (i - 1) * (len(todo) - i + 1) if i > 1 else None
        print(f"\n[{i}/{len(todo)}] {rid}"
              + (f"   (elapsed {elapsed / 3600:.1f} h, ETA {eta / 3600:.1f} h)" if eta else ""))

        row = settings_row(cfg)
        row["model_dir"] = model_out if KEEP_MODELS else ""

        rc, prune_sec = run_logged(prune_cmd(cfg, model_dir, model_out),
                                   os.path.join(run_dir, "prune.log"))
        row["prune_wall_sec"] = round(prune_sec, 1)
        if rc != 0:
            row.update(status="failed_prune", error=log_tail(os.path.join(run_dir, "prune.log")))
            append_row(csv_path, row)
            print(f"   ✗ pruning failed (see {run_dir}/prune.log)")
            continue

        rc, eval_sec = run_logged(eval_cmd(model_out, subset_path),
                                  os.path.join(run_dir, "eval.log"))
        row["eval_wall_sec"] = round(eval_sec, 1)
        if rc != 0:
            row.update(status="failed_eval", error=log_tail(os.path.join(run_dir, "eval.log")))
            append_row(csv_path, row)
            print(f"   ✗ evaluation failed (see {run_dir}/eval.log)")
            continue

        with open(os.path.join(model_out, "pruning_config.json")) as f:
            pcfg = json.load(f)
        with open(os.path.join(model_out, "eval_outputs", "results.json")) as f:
            res = json.load(f)
        shutil.copy(os.path.join(model_out, "pruning_config.json"), run_dir)
        shutil.copy(os.path.join(model_out, "eval_outputs", "results.json"), run_dir)

        eff = res.get("efficiency", {})
        params_original = pcfg.get("params_before", params_original)
        history = pcfg.get("finetune", {}).get("history") or []
        row.update(
            status="ok",
            params_total=eff.get("total_params"),
            params_nonzero=eff.get("nonzero_params"),
            params_pct_of_original=round(100 * eff["total_params"] / params_original, 2)
            if params_original and eff.get("total_params") else "",
            nonzero_pct_of_original=round(100 * eff["nonzero_params"] / params_original, 2)
            if params_original and eff.get("nonzero_params") else "",
            disk_size_mb=round(eff["disk_size_mb"], 1) if eff.get("disk_size_mb") else "",
            exact_match_top1=res["exact_match_top1"],
            top_5_accuracy=res["top_5_accuracy"],
            top_10_accuracy=res["top_10_accuracy"],
            bleu_score=res["bleu_score"],
            samples_evaluated=res["total_samples"],
            skipped_error_message=res["skipped_error_message"],
            eval_time_sec=eff.get("eval_time_sec"),
            samples_per_sec=eff.get("samples_per_sec"),
            peak_gpu_mem_mb=eff.get("peak_gpu_mem_mb"),
            gpu_energy_joules=eff.get("gpu_energy_joules"),
            gpu_energy_joules_per_sample=eff.get("gpu_energy_joules_per_sample"),
            val_loss_before_finetune=history[0]["val_loss"] if history else "",
            best_val_loss=pcfg.get("best_val_loss", ""),
            architecture=compact_arch(pcfg["architecture"]),
            error="",
        )
        append_row(csv_path, row)
        print(f"   ✓ top-1 {res['exact_match_top1']:.4f} | top-10 {res['top_10_accuracy']:.4f} | "
              f"params {row['params_pct_of_original']}% | {eff.get('samples_per_sec', 0):.2f} samples/s | "
              f"prune {prune_sec / 60:.1f} min, eval {eval_sec / 60:.1f} min")

        if not KEEP_MODELS:
            shutil.rmtree(model_out, ignore_errors=True)

    print(f"\nDone. Results: {csv_path}")


if __name__ == "__main__":
    main()
