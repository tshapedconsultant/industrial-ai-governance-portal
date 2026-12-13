"""
Benchmark latency of the cascading inference pipeline.
Run: python benchmark_latency.py
Output: writes 'latency_benchmark' section into visualizations/pipeline_metrics.json
"""
import json
import platform
import time
from pathlib import Path

import model_config
import numpy as np

BASE = Path(__file__).parent
VIZ_DIR = BASE / "visualizations"
METRICS_JSON = VIZ_DIR / "pipeline_metrics.json"

# Sample texts representative of real plant descriptions
SAMPLE_TEXTS = [
    "Coal-fired power plant 1200 MW China",
    "Natural gas combined cycle 850 MW Spain",
    "Diesel generator 50 MW South Africa",
    "Solar PV farm 200 MW Morocco",
    "Hydroelectric dam 2400 MW Brazil",
    "Heavy fuel oil plant 600 MW Indonesia",
    "Lignite power station 850 MW Poland",
    "Wind onshore farm 400 MW Germany",
    "Gas turbine peaker plant 150 MW USA",
    "Nuclear power station 1100 MW France",
]

PHASE1_ITERATIONS = 1000
PHASE2_ITERATIONS = 50
PHASE2_WARMUP = 5
P1_FLAG_RATE = 0.80  # ~80% of cases resolved by Phase 1 (cascading)


def _percentile_ms(times_seconds, p):
    """Return percentile in milliseconds from list of seconds."""
    return float(np.percentile(times_seconds, p) * 1000)


def benchmark_phase1():
    """TF-IDF rule scan benchmark - placeholder using a representative vectorizer."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Build a small red-flag vocabulary representative of Phase 1
    red_flags = [
        "leak",
        "corrosion",
        "non-compliant",
        "critical failure",
        "immediate stop",
        "fracture",
        "rust",
        "explosion",
        "fire",
        "overheating",
        "vibration",
        "shutdown",
        "emergency",
    ]
    vec = TfidfVectorizer(vocabulary=red_flags)
    vec.fit(SAMPLE_TEXTS)  # fit once

    timings = []
    for i in range(PHASE1_ITERATIONS):
        text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        start = time.perf_counter()
        _ = vec.transform([text])
        timings.append(time.perf_counter() - start)

    return {
        "p50_ms": _percentile_ms(timings, 50),
        "p95_ms": _percentile_ms(timings, 95),
        "p99_ms": _percentile_ms(timings, 99),
        "iterations": PHASE1_ITERATIONS,
    }


def benchmark_phase2():
    """TinyBERT semantic embedding benchmark."""
    try:
        from transformers import AutoModel, AutoTokenizer
        import torch
    except ImportError:
        return {"error": "transformers / torch not installed - skipping Phase 2"}

    tokenizer = AutoTokenizer.from_pretrained(model_config.MODEL_ID, **model_config.pretrained_kwargs())
    model = AutoModel.from_pretrained(model_config.MODEL_ID, **model_config.pretrained_kwargs())
    model_config.remember_revision(model)
    model.eval()

    # Warmup (PyTorch cold-start distorts first iterations)
    for _ in range(PHASE2_WARMUP):
        text = SAMPLE_TEXTS[0]
        with torch.no_grad():
            inputs = tokenizer(
                text, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            _ = model(**inputs)

    timings = []
    for i in range(PHASE2_ITERATIONS):
        text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        start = time.perf_counter()
        with torch.no_grad():
            inputs = tokenizer(
                text, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            _ = model(**inputs)
        timings.append(time.perf_counter() - start)

    return {
        "p50_ms": _percentile_ms(timings, 50),
        "p95_ms": _percentile_ms(timings, 95),
        "p99_ms": _percentile_ms(timings, 99),
        "iterations": PHASE2_ITERATIONS,
        "warmup_iterations": PHASE2_WARMUP,
    }


def main():
    print("Benchmarking Phase 1 (TF-IDF rule scan)...")
    phase1 = benchmark_phase1()
    print(
        f"  p50={phase1['p50_ms']:.3f}ms  "
        f"p95={phase1['p95_ms']:.3f}ms  p99={phase1['p99_ms']:.3f}ms"
    )

    print("Benchmarking Phase 2 (TinyBERT)...")
    phase2 = benchmark_phase2()
    if "error" in phase2:
        print(f"  {phase2['error']}")
    else:
        print(
            f"  p50={phase2['p50_ms']:.3f}ms  "
            f"p95={phase2['p95_ms']:.3f}ms  p99={phase2['p99_ms']:.3f}ms"
        )

    # Cascading weighted mean (only meaningful if Phase 2 ran)
    weighted = None
    worst_case = None
    if "error" not in phase2:
        # Mean = 80% (Phase 1 only) + 20% (Phase 1 + Phase 2)
        weighted = (
            P1_FLAG_RATE * phase1["p50_ms"]
            + (1 - P1_FLAG_RATE) * (phase1["p50_ms"] + phase2["p50_ms"])
        )
        worst_case = phase1["p99_ms"] + phase2["p99_ms"]

    benchmark = {
        "hardware": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "phase1_tfidf": phase1,
        "phase2_tinybert": phase2,
        "cascading_weighted_mean_ms": weighted,
        "sum_of_p99_components_ms": worst_case,
        "phase1_flag_rate_assumed": P1_FLAG_RATE,
        "notes": (
            "Phase 1 is a proxy TF-IDF vectorizer on example plant strings, not a trained cascade. "
            "The 80% Phase 1 resolution rate is assumed, not measured traffic. "
            "Phase 2 uses prajjwal1/bert-tiny, frozen, CPU inference. "
            "The pipeline itself trains and scores TinyBERT embeddings only."
        ),
    }

    # Merge into existing pipeline_metrics.json without overwriting other sections
    VIZ_DIR.mkdir(exist_ok=True)
    existing = {}
    if METRICS_JSON.exists():
        with open(METRICS_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing["latency_benchmark"] = benchmark
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"\nSaved benchmark to {METRICS_JSON}")
    if weighted is not None:
        print(f"Cascading weighted mean (P1 + 20% Phase 2): {weighted:.2f} ms")
        print(f"Sum of p99 components (upper bound): {worst_case:.2f} ms")


if __name__ == "__main__":
    main()
