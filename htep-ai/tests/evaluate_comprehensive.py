"""
Comprehensive HTEP Evaluation Script
=====================================
Evaluates the OCR + Medical Extraction pipeline with 7 metrics:
  1. CER  (Character Error Rate)
  2. WER  (Word Error Rate)
  3. Precision (Entity-level)
  4. Recall    (Entity-level)
  5. F1        (Entity-level)
  6. Runtime   (per-sample timing)
  7. Statistical Significance (Wilcoxon + Bootstrap CI)

Usage:
    python tests/evaluate_comprehensive.py
    python tests/evaluate_comprehensive.py --gt tests/ground_truth.json
"""

import json
import os
import sys
import time
import random
import statistics
from typing import Dict, List, Any, Tuple, Set

from rapidfuzz.distance import Levenshtein

# Add the project root to sys.path so we can import 'app' and 'src' modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


# ---------------------------------------------------------------------------
# Metric Functions
# ---------------------------------------------------------------------------

def compute_cer(truth: str, pred: str) -> float:
    """Character Error Rate = edit_distance(truth, pred) / len(truth)."""
    t = truth.strip()
    p = pred.strip()
    if not t:
        return 0.0 if not p else 1.0
    return Levenshtein.distance(t, p) / len(t)


def compute_wer(truth: str, pred: str) -> float:
    """Word Error Rate = edit_distance(truth_words, pred_words) / len(truth_words).
    Uses word-level Levenshtein via the indel distance on word lists."""
    truth_words = truth.strip().split()
    pred_words = pred.strip().split()
    if not truth_words:
        return 0.0 if not pred_words else 1.0

    # Word-level Levenshtein: compute on joined-by-null to get exact word matching
    # More accurate: use dynamic programming on word lists directly
    n = len(truth_words)
    m = len(pred_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if truth_words[i - 1] == pred_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )
    return dp[n][m] / n


def flatten_extracted(data: Dict[str, Any]) -> Set[str]:
    """Flatten extracted medical data into a set of 'key:value' strings for comparison."""
    fields = []
    for k, v in data.items():
        if isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    for sub_k, sub_v in item.items():
                        if sub_v:
                            fields.append(f"{k}.{sub_k}:{sub_v}")
                else:
                    if item:
                        fields.append(f"{k}:{item}")
        elif isinstance(v, dict):
            for sub_k, sub_v in v.items():
                if sub_v:
                    fields.append(f"{k}.{sub_k}:{sub_v}")
        else:
            if v:
                fields.append(f"{k}:{v}")
    return set(fields)


def compute_entity_prf(gt_fields: Set[str], pred_fields: Set[str]) -> Dict[str, float]:
    """Compute entity-level Precision, Recall, and F1."""
    intersection = gt_fields.intersection(pred_fields)
    tp = len(intersection)

    precision = tp / len(pred_fields) if pred_fields else (1.0 if not gt_fields else 0.0)
    recall = tp / len(gt_fields) if gt_fields else (1.0 if not pred_fields else 0.0)

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "gt_count": len(gt_fields),
        "pred_count": len(pred_fields),
    }


# ---------------------------------------------------------------------------
# Statistical Significance Tests
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(
    scores_a: List[float],
    scores_b: List[float],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap test: is the mean of scores_a significantly different from scores_b?

    Returns dict with mean_diff, ci_lower, ci_upper, p_value.
    """
    rng = random.Random(seed)
    n = len(scores_a)
    assert n == len(scores_b), "Score lists must have equal length"

    observed_diff = statistics.mean(scores_a) - statistics.mean(scores_b)
    diffs = [a - b for a, b in zip(scores_a, scores_b)]

    bootstrap_diffs = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(diffs) for _ in range(n)]
        bootstrap_diffs.append(statistics.mean(sample))

    bootstrap_diffs.sort()
    alpha = 1 - confidence
    ci_lower = bootstrap_diffs[int(alpha / 2 * n_bootstrap)]
    ci_upper = bootstrap_diffs[int((1 - alpha / 2) * n_bootstrap)]

    # Two-tailed p-value: proportion of bootstrap samples on the other side of zero
    if observed_diff >= 0:
        p_value = sum(1 for d in bootstrap_diffs if d <= 0) / n_bootstrap
    else:
        p_value = sum(1 for d in bootstrap_diffs if d >= 0) / n_bootstrap
    p_value = min(p_value * 2, 1.0)  # two-tailed

    return {
        "observed_diff": observed_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "n_bootstrap": n_bootstrap,
        "confidence": confidence,
    }


def wilcoxon_test(scores: List[float], baseline: float = 0.5) -> Dict[str, Any]:
    """Wilcoxon signed-rank test: are scores significantly different from a baseline?

    Returns dict with statistic, p_value, and interpretation.
    """
    try:
        from scipy.stats import wilcoxon
        diffs = [s - baseline for s in scores]
        # Remove zeros (ties at baseline)
        diffs_nonzero = [d for d in diffs if abs(d) > 1e-10]
        if len(diffs_nonzero) < 3:
            return {
                "statistic": None,
                "p_value": None,
                "baseline": baseline,
                "note": f"Too few non-zero differences ({len(diffs_nonzero)}) for Wilcoxon test",
            }
        stat, p_val = wilcoxon(diffs_nonzero, alternative="two-sided")
        return {
            "statistic": float(stat),
            "p_value": float(p_val),
            "baseline": baseline,
            "significant_at_005": p_val < 0.05,
            "significant_at_001": p_val < 0.01,
        }
    except ImportError:
        return {
            "statistic": None,
            "p_value": None,
            "note": "scipy not installed — Wilcoxon test skipped",
        }
    except Exception as e:
        return {
            "statistic": None,
            "p_value": None,
            "note": f"Wilcoxon test failed: {e}",
        }


# ---------------------------------------------------------------------------
# Main Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(gt_file: str) -> Dict[str, Any]:
    """Run the full evaluation pipeline and return structured results."""

    # Late import so model loading happens only when we run
    from src.ocr.extractor import OCRExtractor
    from src.nlp.ocr_postprocessor import OCRPostProcessor
    from src.nlp.medical_extractor import MedicalDocExtractor
    _ocr = OCRExtractor()
    _postprocessor = OCRPostProcessor()
    _extractor = MedicalDocExtractor(_postprocessor.drugs, _postprocessor.diseases)

    with open(gt_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    per_sample_results: List[Dict[str, Any]] = []
    printed_cers: List[float] = []
    handwritten_cers: List[float] = []
    all_cers: List[float] = []
    all_wers: List[float] = []
    all_precisions: List[float] = []
    all_recalls: List[float] = []
    all_f1s: List[float] = []
    all_runtimes: List[float] = []

    total_start = time.perf_counter()

    for idx, item in enumerate(data):
        img_path = item["image_path"]
        abs_img_path = os.path.join(project_root, img_path)
        sample_type = item.get("type", "unknown")

        print(f"[{idx+1}/{len(data)}] Processing {os.path.basename(abs_img_path)} ({sample_type})...", end=" ")
        sample_start = time.perf_counter()

        # ---- OCR ----
        try:
            ocr_start = time.perf_counter()
            pred_text = _ocr.extract_from_image(abs_img_path)
            ocr_time = time.perf_counter() - ocr_start
        except Exception as e:
            print(f"OCR FAILED: {e}")
            per_sample_results.append({
                "image": img_path, "type": sample_type,
                "error": f"OCR failed: {e}"
            })
            continue

        # ---- CER & WER ----
        gt_text = item.get("raw_text", "")
        cer = compute_cer(gt_text, pred_text)
        wer = compute_wer(gt_text, pred_text)

        all_cers.append(cer)
        all_wers.append(wer)
        if sample_type == "printed":
            printed_cers.append(cer)
        else:
            handwritten_cers.append(cer)

        # ---- Entity Extraction ----
        ext_start = time.perf_counter()
        try:
            pred_ext = _extractor.extract(pred_text) if _extractor else {}
        except Exception as e:
            pred_ext = {}
            print(f"(extraction warning: {e})", end=" ")
        ext_time = time.perf_counter() - ext_start

        gt_fields = flatten_extracted(item.get("extracted_data", {}))
        pred_fields = flatten_extracted(pred_ext)
        prf = compute_entity_prf(gt_fields, pred_fields)

        all_precisions.append(prf["precision"])
        all_recalls.append(prf["recall"])
        all_f1s.append(prf["f1"])

        sample_runtime = time.perf_counter() - sample_start
        all_runtimes.append(sample_runtime)

        result = {
            "image": img_path,
            "type": sample_type,
            "cer": round(cer, 4),
            "wer": round(wer, 4),
            "precision": round(prf["precision"], 4),
            "recall": round(prf["recall"], 4),
            "f1": round(prf["f1"], 4),
            "entity_tp": prf["tp"],
            "entity_gt_count": prf["gt_count"],
            "entity_pred_count": prf["pred_count"],
            "ocr_time_s": round(ocr_time, 3),
            "extraction_time_s": round(ext_time, 3),
            "total_time_s": round(sample_runtime, 3),
            "pred_text_preview": pred_text[:200] if pred_text else "",
            "gt_fields_missing": sorted(gt_fields - pred_fields),
            "pred_fields_extra": sorted(pred_fields - gt_fields),
        }
        per_sample_results.append(result)

        print(f"CER={cer:.3f} WER={wer:.3f} F1={prf['f1']:.3f} ({sample_runtime:.2f}s)")

    total_runtime = time.perf_counter() - total_start

    # ---- Aggregate Metrics ----
    def safe_mean(lst):
        return statistics.mean(lst) if lst else 0.0

    def safe_stdev(lst):
        return statistics.stdev(lst) if len(lst) >= 2 else 0.0

    aggregate = {
        "total_samples": len(data),
        "successful_samples": len(per_sample_results),
        "total_runtime_s": round(total_runtime, 2),
        "cer": {
            "mean": round(safe_mean(all_cers), 4),
            "stdev": round(safe_stdev(all_cers), 4),
            "printed_mean": round(safe_mean(printed_cers), 4) if printed_cers else None,
            "printed_stdev": round(safe_stdev(printed_cers), 4) if len(printed_cers) >= 2 else None,
            "handwritten_mean": round(safe_mean(handwritten_cers), 4) if handwritten_cers else None,
            "handwritten_stdev": round(safe_stdev(handwritten_cers), 4) if len(handwritten_cers) >= 2 else None,
            "printed_count": len(printed_cers),
            "handwritten_count": len(handwritten_cers),
        },
        "wer": {
            "mean": round(safe_mean(all_wers), 4),
            "stdev": round(safe_stdev(all_wers), 4),
        },
        "entity_precision": {
            "mean": round(safe_mean(all_precisions), 4),
            "stdev": round(safe_stdev(all_precisions), 4),
        },
        "entity_recall": {
            "mean": round(safe_mean(all_recalls), 4),
            "stdev": round(safe_stdev(all_recalls), 4),
        },
        "entity_f1": {
            "mean": round(safe_mean(all_f1s), 4),
            "stdev": round(safe_stdev(all_f1s), 4),
        },
        "runtime": {
            "mean_s": round(safe_mean(all_runtimes), 3),
            "stdev_s": round(safe_stdev(all_runtimes), 3),
            "min_s": round(min(all_runtimes), 3) if all_runtimes else None,
            "max_s": round(max(all_runtimes), 3) if all_runtimes else None,
            "total_s": round(total_runtime, 2),
        },
    }

    # ---- Statistical Significance ----
    stat_tests = {}

    # Test 1: Printed vs. Handwritten CER (paired bootstrap)
    if printed_cers and handwritten_cers and len(printed_cers) >= 3 and len(handwritten_cers) >= 3:
        # Use min length for paired comparison
        min_len = min(len(printed_cers), len(handwritten_cers))
        stat_tests["printed_vs_handwritten_cer"] = paired_bootstrap_ci(
            printed_cers[:min_len], handwritten_cers[:min_len]
        )
        stat_tests["printed_vs_handwritten_cer"]["description"] = (
            "Bootstrap test: Is printed CER significantly different from handwritten CER?"
        )
    else:
        stat_tests["printed_vs_handwritten_cer"] = {
            "note": "Not enough samples in both groups for paired bootstrap test"
        }

    # Test 2: Entity F1 vs. baseline of 0.5 (Wilcoxon)
    if len(all_f1s) >= 3:
        stat_tests["entity_f1_vs_baseline"] = wilcoxon_test(all_f1s, baseline=0.5)
        stat_tests["entity_f1_vs_baseline"]["description"] = (
            "Wilcoxon signed-rank test: Is entity F1 significantly different from 0.50 baseline?"
        )

    # Test 3: CER vs. baseline of 0.10 (Wilcoxon — is our CER significantly below 10%?)
    if len(all_cers) >= 3:
        stat_tests["cer_vs_baseline"] = wilcoxon_test(all_cers, baseline=0.10)
        stat_tests["cer_vs_baseline"]["description"] = (
            "Wilcoxon signed-rank test: Is CER significantly different from 0.10 baseline?"
        )

    # ---- Compile Final Results ----
    results = {
        "metadata": {
            "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ground_truth_file": gt_file,
            "project_root": project_root,
        },
        "aggregate": aggregate,
        "statistical_tests": stat_tests,
        "per_sample": per_sample_results,
    }

    return results


def print_summary(results: Dict[str, Any]):
    """Print a formatted summary table to stdout."""
    agg = results["aggregate"]

    print("\n" + "=" * 70)
    print("  HTEP COMPREHENSIVE EVALUATION RESULTS")
    print("=" * 70)

    print(f"\n  Total Samples:  {agg['total_samples']}")
    print(f"  Total Runtime:  {agg['total_runtime_s']}s")

    print("\n" + "-" * 70)
    print("  OCR QUALITY METRICS")
    print("-" * 70)
    cer = agg["cer"]
    print(f"  Overall CER:       {cer['mean']:.4f} ± {cer['stdev']:.4f}  "
          f"(accuracy: {(1 - cer['mean']) * 100:.1f}%)")
    if cer["printed_mean"] is not None:
        print(f"  Printed CER:       {cer['printed_mean']:.4f} ± {cer.get('printed_stdev', 0):.4f}  "
              f"({cer['printed_count']} samples)")
    if cer["handwritten_mean"] is not None:
        print(f"  Handwritten CER:   {cer['handwritten_mean']:.4f} ± {cer.get('handwritten_stdev', 0):.4f}  "
              f"({cer['handwritten_count']} samples)")
    wer = agg["wer"]
    print(f"  Overall WER:       {wer['mean']:.4f} ± {wer['stdev']:.4f}  "
          f"(accuracy: {(1 - wer['mean']) * 100:.1f}%)")

    print("\n" + "-" * 70)
    print("  ENTITY EXTRACTION METRICS")
    print("-" * 70)
    print(f"  Precision:         {agg['entity_precision']['mean']:.4f} ± {agg['entity_precision']['stdev']:.4f}")
    print(f"  Recall:            {agg['entity_recall']['mean']:.4f} ± {agg['entity_recall']['stdev']:.4f}")
    print(f"  F1:                {agg['entity_f1']['mean']:.4f} ± {agg['entity_f1']['stdev']:.4f}")

    print("\n" + "-" * 70)
    print("  RUNTIME METRICS")
    print("-" * 70)
    rt = agg["runtime"]
    print(f"  Mean per sample:   {rt['mean_s']:.3f}s ± {rt['stdev_s']:.3f}s")
    print(f"  Min / Max:         {rt['min_s']}s / {rt['max_s']}s")

    print("\n" + "-" * 70)
    print("  STATISTICAL SIGNIFICANCE")
    print("-" * 70)
    for name, test in results.get("statistical_tests", {}).items():
        desc = test.get("description", name)
        print(f"\n  {desc}")
        if "p_value" in test and test["p_value"] is not None:
            sig = "YES *" if test["p_value"] < 0.05 else "NO"
            print(f"    p-value:    {test['p_value']:.4f}  (significant at a=0.05: {sig})")
        if "observed_diff" in test:
            print(f"    Mean diff:  {test['observed_diff']:.4f}  "
                  f"[{test.get('ci_lower', '?'):.4f}, {test.get('ci_upper', '?'):.4f}] "
                  f"{int(test.get('confidence', 0.95) * 100)}% CI")
        if "statistic" in test and test["statistic"] is not None:
            print(f"    W-stat:     {test['statistic']:.2f}")
        if "note" in test:
            print(f"    Note:       {test['note']}")

    print("\n" + "=" * 70)

    # Worst-performing samples
    per_sample = results.get("per_sample", [])
    valid = [s for s in per_sample if "error" not in s]
    if valid:
        worst_cer = sorted(valid, key=lambda x: x.get("cer", 0), reverse=True)[:3]
        print("\n  WORST CER SAMPLES:")
        for s in worst_cer:
            print(f"    {os.path.basename(s['image'])} ({s['type']}): "
                  f"CER={s['cer']:.4f}, WER={s['wer']:.4f}, F1={s['f1']:.4f}")

        worst_f1 = sorted(valid, key=lambda x: x.get("f1", 1))[:3]
        print("\n  WORST F1 SAMPLES:")
        for s in worst_f1:
            print(f"    {os.path.basename(s['image'])} ({s['type']}): "
                  f"F1={s['f1']:.4f}, Missing={len(s.get('gt_fields_missing', []))} fields")

    print("\n" + "=" * 70)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Comprehensive HTEP Evaluation")
    parser.add_argument("--gt", default=os.path.join(os.path.dirname(__file__), "ground_truth.json"),
                        help="Path to ground_truth.json")
    parser.add_argument("--output", default=os.path.join(os.path.dirname(__file__), "evaluation_results.json"),
                        help="Output JSON file for results")
    args = parser.parse_args()

    print(f"Loading ground truth from: {args.gt}")
    print(f"Results will be saved to: {args.output}")
    print()

    results = run_evaluation(args.gt)

    # Save results first (before printing, in case console encoding fails)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {args.output}")

    print_summary(results)


if __name__ == "__main__":
    main()
