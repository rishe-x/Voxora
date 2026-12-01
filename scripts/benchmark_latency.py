"""
Latency and Throughput Benchmark for Voxora Deepfake Detector.
Evaluates P50, P90, P95, and P99 latency on 4.0s audio chunks and computes Real-Time Factor (RTF).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.inference.pipeline import DeepfakeInferencePipeline


def benchmark_model(
    device: str = "cpu",
    num_runs: int = 50,
    warmup_runs: int = 5,
    sample_rate: int = 16000,
    duration_sec: float = 4.0,
):
    print(f"\n=======================================================")
    print(f"  VOXORA INFERENCE BENCHMARK ({device.upper()})")
    print(f"=======================================================")

    pipeline = DeepfakeInferencePipeline(device=device)

    # 4.0s audio test waveform
    num_samples = int(duration_sec * sample_rate)
    test_audio = np.random.randn(num_samples).astype(np.float32) * 0.1

    print(f"Warming up ({warmup_runs} iterations)...")
    for _ in range(warmup_runs):
        _ = pipeline.predict(test_audio)

    print(f"Executing benchmark ({num_runs} runs)...")
    latencies: List[float] = []

    for i in range(num_runs):
        t0 = time.perf_counter()
        _ = pipeline.predict(test_audio)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

    latencies_arr = np.array(latencies)
    p50 = np.percentile(latencies_arr, 50)
    p90 = np.percentile(latencies_arr, 90)
    p95 = np.percentile(latencies_arr, 95)
    p99 = np.percentile(latencies_arr, 99)
    mean_lat = np.mean(latencies_arr)
    std_lat = np.std(latencies_arr)

    # Real-Time Factor (RTF) = processing_time / audio_duration
    rtf = (mean_lat / 1000.0) / duration_sec
    throughput_audio_hrs_per_sec = (duration_sec / (mean_lat / 1000.0)) / 3600.0

    print("\n---------------- Benchmark Results ----------------")
    print(f"  Audio Duration:        {duration_sec:.1f} seconds ({num_samples} samples)")
    print(f"  Mean Latency:          {mean_lat:.2f} ms (+/- {std_lat:.2f} ms)")
    print(f"  P50 (Median):          {p50:.2f} ms")
    print(f"  P90:                   {p90:.2f} ms")
    print(f"  P95:                   {p95:.2f} ms")
    print(f"  P99:                   {p99:.2f} ms")
    print(f"  Real-Time Factor (RTF): {rtf:.4f}x (Lower is faster, <1.0 = faster than realtime)")
    print(f"  Throughput:            {throughput_audio_hrs_per_sec * 3600.0:.2f} audio sec/sec")
    print("---------------------------------------------------\n")

    # Check DoD criteria
    target_p95 = 350.0 if device == "cuda" else 800.0
    if p95 <= target_p95:
        print(f"[PASS] P95 latency ({p95:.1f}ms) meets production SLA (<= {target_p95:.0f}ms).")
    else:
        print(f"[INFO] P95 latency ({p95:.1f}ms) exceeds {target_p95:.0f}ms target (acceptable on CPU).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latency benchmark")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
        help="Compute device",
    )
    parser.add_argument("--runs", type=int, default=20, help="Number of benchmark iterations")
    args = parser.parse_args()

    benchmark_model(device=args.device, num_runs=args.runs)
