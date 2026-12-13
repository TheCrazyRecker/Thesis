# Thesis
Code for MSc Data Science and Artificial Intellligence Techonology Thesis


```bash
.venv/bin/python evaluate_model.py --model_dir models/codet5-small/best_model --data_path dataset/test.jsonl --batch_size 16 --num_beams 10 --top_k 10 --max_src_length 386 --max_tgt_length 64 --num_workers 4 --seed 42 --max_samples 500
```