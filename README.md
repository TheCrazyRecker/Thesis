# Thesis
Code for MSc Data Science and Artificial Intellligence Techonology Thesis


```bash
.venv/bin/python evaluate_model.py --model_dir models/codet5-small/best_model --data_path dataset/test.jsonl --batch_size 16 --num_beams 10 --top_k 10 --max_src_length 386 --max_tgt_length 64 --num_workers 4 --seed 42 --max_samples 500
```
## Pruning

`prune_model.py` prunes a fine-tuned model and saves it to a new folder (with a `pruning_config.json` that records what was done). `evaluate_model.py` detects that file and loads the pruned model automatically.

```bash
# structured: remove 50% FFN neurons + 25% attention heads (Taylor importance), then 1 epoch recovery fine-tuning
python prune_model.py --model_dir models/codet5-small/best_model \
    --output_dir models/pruned/codet5-small_ffn50_head25 \
    --ffn_ratio 0.5 --head_ratio 0.25 --importance taylor --allocation global \
    --finetune_epochs 1 --max_train_samples 50000

python evaluate_model.py --model_dir models/pruned/codet5-small_ffn50_head25 --data_path dataset/test.jsonl
```

Other options: `--drop_decoder_layers 3,5` / `--drop_encoder_layers` (remove whole blocks), `--targets decoder` (prune only the decoder), `--importance magnitude`, `--allocation uniform`, and `--unstructured_sparsity 0.5` (global magnitude baseline, no size/speed gain). GPU energy is reported when `nvidia-ml-py` is installed and NVML works.

## Pruning grid search

`run_pruning_grid.py` prunes, fine-tunes and evaluates every configuration in its grid (structured width, depth, combined, unstructured, with and without recovery fine-tuning) and writes one row per configuration to `results/grid_<model>/grid_results.csv`. Grid values and budgets are set in the CONFIGURATION block at the top of the file. Interrupted runs resume where they stopped.

```bash
python run_pruning_grid.py --model_dir models/codet5-small/best_model
```
