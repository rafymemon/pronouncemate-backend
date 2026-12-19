#!/usr/bin/env python3
"""
compare_utterances.py -- utterance-by-utterance proof of how PronounceMate
scores are compared with the SpeechOcean762 expert scores.

Drop this file NEXT TO evaluate_speechocean762.py in the backend folder
and run it from the same environment (virtualenv active, Django settings
as configured in evaluate_speechocean762.py). It reuses that script's own
loading code and the exact same comparison logic:

  - same random sample (seed 42) and same skip_denoise=True,
  - human 0-10 scores rescaled x10 to 0-100,
  - inserted words stripped before word-level pairing,
  - PCC via scipy.stats.pearsonr.

Unlike evaluate_speechocean762.py, it PRINTS one comparison line per
utterance (pipeline score vs human score vs difference) and SAVES the
full per-utterance and per-word pairs to CSV -- the data the thesis
Figures 5.1/5.2 need. The evaluation script's JSON only stores summary
numbers, not the pairs, so it alone cannot produce the diagrams.

Quick check (about 2 minutes):
    python compare_utterances.py --split test --limit 10

Full thesis run -- the same 100-utterance seed-42 sample the thesis
reports (about 15 minutes; progress prints every 25 utterances):
    python compare_utterances.py --split test --sample 100 --seed 42

Outputs, written to the folder you run it from:
    speechocean_eval_full_utterances.csv  (utt_id,predicted_score,human_accuracy,human_total)
    speechocean_eval_full_words.csv       (utt_id,word,predicted_score,predicted_type,human_accuracy)
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from statistics import mean

# Reuse the evaluation script's own setup: Django bootstrap, DATA_ROOT,
# HUMAN_SCALE_MAX and the wav/score loaders. Importing it runs its
# module-level setup (django.setup(), torch import) but NOT its main().
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_speechocean762 as ev  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the FIRST N utterances, sorted by id")
    parser.add_argument("--sample", type=int, default=100,
                        help="randomly sample N utterances from the split")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed for --sample (default: 42, same as the thesis)")
    parser.add_argument("--out-prefix", default="speechocean_eval_full",
                        help="prefix for the two CSV files written")
    args = parser.parse_args()

    if args.limit and args.sample != 100:
        parser.error("--limit and --sample are mutually exclusive -- pick one")

    from Pipeline.pipeline import run_pipeline
    from scipy.stats import pearsonr
    import torch
    import gc

    print("Loading scores.json ...")
    all_scores = ev.load_scores()
    print(f"  {len(all_scores)} utterances with human scores")

    train_map = ev.load_wav_scp(ev.DATA_ROOT / "train")
    test_map = ev.load_wav_scp(ev.DATA_ROOT / "test")
    print(f"  train split: {len(train_map)} ids   test split: {len(test_map)} ids")

    if args.split == "train":
        utt_ids = sorted(ev.load_split_ids(ev.DATA_ROOT / "train"))
    elif args.split == "test":
        utt_ids = sorted(ev.load_split_ids(ev.DATA_ROOT / "test"))
    else:
        utt_ids = sorted(ev.load_split_ids(ev.DATA_ROOT / "train")
                         | ev.load_split_ids(ev.DATA_ROOT / "test"))
    utt_ids = [u for u in utt_ids if u in all_scores]
    full_n = len(utt_ids)
    if not utt_ids:
        print("No utterance IDs matched between the split files and scores.json.")
        return

    if args.limit:
        utt_ids = utt_ids[:args.limit]
        print(f"Evaluating the first {len(utt_ids)} utterances (sorted by id)")
    else:
        rng = random.Random(args.seed)
        n = min(args.sample, len(utt_ids))
        utt_ids = sorted(rng.sample(utt_ids, n))
        print(f"Randomly sampled {n} / {full_n} utterances (seed={args.seed}, reproducible)")

    print(f"Evaluating {len(utt_ids)} utterances from split='{args.split}'")
    sample_id = utt_ids[0]
    print("\n-- Sample ground-truth entry (what the human score is) --")
    print(json.dumps(all_scores[sample_id], indent=2)[:1200])
    print("-- end sample --\n")

    print("utt_id      | pipeline | human | diff (pipeline - human)")
    print("------------+----------+-------+------------------------")

    utt_level = []   # (pipeline 0-100, human 0-100)
    word_level = []  # (pipeline word 0-100, human word 0-100)
    utt_rows = []    # rows for the utterance CSV (same columns as the excerpt)
    word_rows = []   # rows for the word CSV (same columns as the excerpt)
    failures = []
    t0 = time.time()

    for i, utt_id in enumerate(utt_ids, 1):
        entry = all_scores[utt_id]
        reference_script = entry["text"]
        wav_path = ev.resolve_audio_path(utt_id, [train_map, test_map])

        if not wav_path or not os.path.exists(wav_path):
            failures.append((utt_id, "audio file not found"))
            print(f"{utt_id} | FAILED: audio file not found")
            continue

        try:
            result = run_pipeline(wav_path, reference_script, skip_denoise=True)
        except Exception as e:  # noqa: BLE001
            failures.append((utt_id, f"pipeline exception: {e!r}"))
            print(f"{utt_id} | FAILED: {e!r}")
            continue
        if not result.get("success", True):
            failures.append((utt_id, result.get("error", "pipeline returned failure")))
            print(f"{utt_id} | FAILED: {result.get('error', 'pipeline returned failure')}")
            continue

        human_raw = entry.get("accuracy", entry.get("total"))
        if human_raw is None:
            failures.append((utt_id, "no utterance-level 'accuracy'/'total' key"))
            continue
        human_score = human_raw * (100.0 / ev.HUMAN_SCALE_MAX)
        pipe_score = result["score"]
        utt_level.append((pipe_score, human_score))
        utt_rows.append({
            "utt_id": utt_id,
            "predicted_score": round(pipe_score, 1),
            "human_accuracy": human_raw,
            "human_total": entry.get("total"),
        })
        print(f"{utt_id} | {pipe_score:8.1f} | {human_score:5.1f} | {pipe_score - human_score:+6.1f}")

        pipeline_words = [w for w in result["words"] if w["type"] != "inserted"]
        gt_words = entry.get("words", [])
        if len(pipeline_words) != len(gt_words):
            failures.append((
                utt_id,
                f"word count mismatch: pipeline={len(pipeline_words)} gt={len(gt_words)} "
                "(word-level pairing skipped for this utterance, utterance-level kept)",
            ))
        else:
            for pw, gw in zip(pipeline_words, gt_words):
                gt_word_raw = gw.get("accuracy", gw.get("total"))
                if gt_word_raw is None:
                    continue
                word_level.append((pw["per_word_score"], gt_word_raw * (100.0 / ev.HUMAN_SCALE_MAX)))
                word_rows.append({
                    "utt_id": utt_id,
                    "word": pw.get("word", gw.get("text", "")),
                    "predicted_score": round(pw["per_word_score"], 1),
                    "predicted_type": pw["type"],
                    "human_accuracy": gt_word_raw,
                })

        if i % 25 == 0 or i == len(utt_ids):
            elapsed = time.time() - t0
            eta = elapsed / i * (len(utt_ids) - i) if i < len(utt_ids) else 0
            print(f"  [{i}/{len(utt_ids)}] elapsed={elapsed:.0f}s eta={eta:.0f}s "
                  f"ok={len(utt_level)} failed={len(failures)}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def pcc(pairs):
        if len(pairs) < 2:
            return None
        a, b = zip(*pairs)
        if len(set(a)) < 2 or len(set(b)) < 2:
            return None
        r, _ = pearsonr(a, b)
        return r

    utt_pcc = pcc(utt_level)
    word_pcc = pcc(word_level)

    print("\n================ RESULTS ================")
    print(f"Utterances evaluated : {len(utt_level)} / {len(utt_ids)}")
    print(f"Failures             : {len(failures)}")
    print(f"Utterance-level PCC  : {utt_pcc:.4f}" if utt_pcc is not None else "Utterance-level PCC  : n/a")
    print(f"Word-level PCC       : {word_pcc:.4f} (n={len(word_level)})" if word_pcc is not None else "Word-level PCC       : n/a")
    if utt_level:
        pipe_scores, human_scores = zip(*utt_level)
        print(f"Mean pipeline score  : {mean(pipe_scores):.2f}")
        print(f"Mean human score     : {mean(human_scores):.2f}")
        print(f"Bias (pipeline-human): {mean(pipe_scores) - mean(human_scores):+.2f}")
        print(f"MAE (utterance)      : {mean(abs(p - h) for p, h in utt_level):.2f}")
    print("===========================================\n")

    if failures:
        print(f"Failures ({len(failures)}):")
        for utt_id, reason in failures[:10]:
            print(f"  {utt_id}: {reason}")
        print()

    utt_csv = f"{args.out_prefix}_utterances.csv"
    word_csv = f"{args.out_prefix}_words.csv"
    with open(utt_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["utt_id", "predicted_score", "human_accuracy", "human_total"])
        w.writeheader()
        w.writerows(utt_rows)
    with open(word_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["utt_id", "word", "predicted_score", "predicted_type", "human_accuracy"])
        w.writeheader()
        w.writerows(word_rows)
    print(f"Utterance pairs written to {utt_csv} ({len(utt_rows)} rows)")
    print(f"Word pairs written to {word_csv} ({len(word_rows)} rows)")


if __name__ == "__main__":
    main()
