"""Measure the fitted feature clusters on DGX Spark and verify each score locally."""

import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from research.tt_highlights_v1.common import now, read, save

SPARK_HOST = os.environ.get("TT_DISTILL_SPARK_HOST", "").strip()
CUDA_ARCH = "sm_121"
MAX_EVALUATION = 1500
SAMPLE_SEED = 20261129
TOLERANCE = 1e-10
FEATURE_NAMES = (
    "audio_peaks_per_sec",
    "near_motion_mean_z",
    "far_motion_mean_z",
    "sustained_bilateral_peak_sec",
    "local_score",
)

CUDA_SOURCE = """#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

constexpr int features = 5;
constexpr int max_clusters = 16;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << std::endl;
        std::exit(2);
    }
}

__global__ void silhouette(const double* x, const int* labels, const int* counts,
                           int population, int evaluated, int clusters, double* output) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= evaluated) return;
    int label = labels[row];
    if (counts[label] == 1) {
        output[row] = 0.0;
        return;
    }
    double totals[max_clusters] = {};
    for (int other = 0; other < population; ++other) {
        if (other == row) continue;
        double squared = 0.0;
        for (int i = 0; i < features; ++i) {
            double difference = x[row * features + i] - x[other * features + i];
            squared += difference * difference;
        }
        totals[labels[other]] += sqrt(squared);
    }
    double a = totals[label] / (counts[label] - 1);
    double b = INFINITY;
    for (int group = 0; group < clusters; ++group) {
        if (group != label) b = fmin(b, totals[group] / counts[group]);
    }
    double scale = fmax(a, b);
    output[row] = scale > 0.0 ? (b - a) / scale : 0.0;
}

int main() {
    int population, evaluated, clusters;
    if (!(std::cin >> population >> evaluated >> clusters) ||
        evaluated < 1 || evaluated > population || clusters < 2 || clusters > max_clusters) {
        return 3;
    }
    std::vector<double> x(size_t(population) * features), scores(evaluated);
    std::vector<int> labels(population), counts(clusters);
    for (int row = 0; row < population; ++row) {
        if (!(std::cin >> labels[row]) || labels[row] < 0 || labels[row] >= clusters) return 4;
        ++counts[labels[row]];
        for (int d = 0; d < features; ++d) {
            if (!(std::cin >> x[row * features + d]) || !std::isfinite(x[row * features + d])) {
                return 5;
            }
        }
    }
    for (int count : counts) if (!count) return 6;

    cudaDeviceProp properties;
    check(cudaGetDeviceProperties(&properties, 0));
    if (properties.major != 12 || properties.minor != 1) {
        std::cerr << "Expected CUDA compute capability 12.1" << std::endl;
        return 7;
    }
    int runtime_version, driver_version;
    check(cudaRuntimeGetVersion(&runtime_version));
    check(cudaDriverGetVersion(&driver_version));
    double *device_x, *device_scores;
    int *device_labels, *device_counts;
    check(cudaMalloc(&device_x, x.size() * sizeof(double)));
    check(cudaMalloc(&device_labels, labels.size() * sizeof(int)));
    check(cudaMalloc(&device_counts, counts.size() * sizeof(int)));
    check(cudaMalloc(&device_scores, scores.size() * sizeof(double)));
    check(cudaMemcpy(device_x, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_labels, labels.data(), labels.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_counts, counts.data(), counts.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    silhouette<<<(evaluated + 127) / 128, 128>>>(
        device_x, device_labels, device_counts, population, evaluated, clusters, device_scores);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(scores.data(), device_scores, scores.size() * sizeof(double),
                     cudaMemcpyDeviceToHost));
    check(cudaFree(device_scores));
    check(cudaFree(device_counts));
    check(cudaFree(device_labels));
    check(cudaFree(device_x));
    std::cout << "CUDA\\t" << properties.name << '\\t'
              << properties.major << '.' << properties.minor << '\\t' << CUDART_VERSION
              << '\\t' << runtime_version << '\\t' << driver_version << '\\n';
    std::cout << std::setprecision(17);
    for (double score : scores) std::cout << score << '\\n';
}
"""


def _numpy_silhouette(values: np.ndarray, membership: np.ndarray, evaluated: int) -> np.ndarray:
    labels = np.unique(membership)
    partitions = [membership == label for label in labels]
    counts = np.array([mask.sum() for mask in partitions])
    result = np.zeros(evaluated)
    for start in range(0, evaluated, 64):
        end = min(evaluated, start + 64)
        distances = np.linalg.norm(values[start:end, None] - values[None, :], axis=2)
        sums = np.stack([distances[:, mask].sum(axis=1) for mask in partitions], axis=1)
        own = np.searchsorted(labels, membership[start:end])
        row = np.arange(end - start)
        a = sums[row, own] / np.maximum(1, counts[own] - 1)
        means = sums / counts
        means[row, own] = np.inf
        b = means.min(axis=1)
        scale = np.maximum(a, b)
        np.divide(b - a, scale, out=result[start:end], where=(scale > 0) & (counts[own] > 1))
    return result


def _run_spark(payload: str, input_hash: str, kernel_hash: str) -> tuple[dict, np.ndarray]:
    if not SPARK_HOST or SPARK_HOST.startswith("-"):
        raise RuntimeError("Set TT_DISTILL_SPARK_HOST to the authorized SSH host alias")
    # Only anonymous numerical columns, group ordinals, and the fixed CUDA source cross SSH.
    script = f"""set -eu
umask 077
scratch=$(mktemp -d /tmp/tt-silhouette.XXXXXXXX)
cleanup() {{
    rm -f -- "$scratch/silhouette.cu" "$scratch/vectors.tsv" "$scratch/silhouette"
    rmdir -- "$scratch"
}}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
cd "$scratch"
cat > silhouette.cu <<'CUDA_SOURCE'
{CUDA_SOURCE.rstrip()}
CUDA_SOURCE
cat > vectors.tsv <<'ANONYMOUS_VECTORS'
{payload.rstrip()}
ANONYMOUS_VECTORS
sha256sum silhouette.cu vectors.tsv
/usr/local/cuda/bin/nvcc -O2 --fmad=false -arch={CUDA_ARCH} silhouette.cu -o silhouette
./silhouette < vectors.tsv
cd /
"""
    result = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ControlPath=none",
            "-o",
            "ConnectTimeout=8",
            SPARK_HOST,
            "sh",
            "-s",
        ],
        input=script,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"DGX Spark silhouette failed ({result.returncode}): {result.stderr}")
    lines = result.stdout.splitlines()
    if (
        len(lines) < 4
        or lines[0].split() != [kernel_hash, "silhouette.cu"]
        or lines[1].split() != [input_hash, "vectors.tsv"]
    ):
        raise RuntimeError("DGX Spark did not confirm the CUDA source and numerical input hashes")
    label, device, capability, compiler, runtime, driver = lines[2].split("\t")
    if label != "CUDA" or "GB10" not in device or capability != "12.1":
        raise RuntimeError(f"Unexpected Spark CUDA device receipt: {lines[2]}")
    details = {
        "name": device,
        "compute_capability": capability,
        "compiled_arch": CUDA_ARCH,
        "compiled_cuda_version": int(compiler),
        "runtime_cuda_version": int(runtime),
        "driver_cuda_version": int(driver),
    }
    return details, np.asarray([float(line) for line in lines[3:]])


def verify_spark(plan: dict, work: Path) -> dict:
    """Confirm Euclidean silhouette on the actual candidate clusters, independently on CPU."""
    candidates = [row for row in plan["items"] if row["kind"] == "candidate"]
    groups = [row["cluster_id"] for row in plan["clusters"]]
    if len(set(groups)) != len(groups) or len(groups) > 16:
        raise ValueError("Expected at most 16 unique candidate groups")
    if len(groups) < 2 or len(candidates) <= len(groups):
        return {
            "status": "insufficient",
            "population_count": len(candidates),
            "cluster_count": len(groups),
            "reason": "Silhouette needs at least two clusters and one non-singleton cluster",
        }
    ordinal = {group: i for i, group in enumerate(groups)}
    membership = np.asarray([ordinal[row["cluster_id"]] for row in candidates])
    counts = np.bincount(membership, minlength=len(groups))
    if not counts.all() or counts.tolist() != [row["count"] for row in plan["clusters"]]:
        raise ValueError("Cluster membership does not match the frozen plan")
    values = np.asarray(
        [[row["features_vector"][key] for key in FEATURE_NAMES] for row in candidates], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("Cannot send nonfinite feature vectors to DGX Spark")
    center, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale == 0] = 1.0
    training = plan["sampling"]
    if (
        training["feature_order"] != list(FEATURE_NAMES)
        or not np.allclose(center, training["feature_mean"], rtol=0.0, atol=1e-12)
        or not np.allclose(scale, training["feature_scale"], rtol=0.0, atol=1e-12)
    ):
        raise ValueError("Spark standardization differs from the fitted cluster plan")
    normalized = (values - center) / scale
    population = len(candidates)
    evaluated = min(MAX_EVALUATION, population)
    selected = np.arange(population)
    if evaluated < population:
        selected = np.sort(
            np.random.default_rng(SAMPLE_SEED).choice(population, evaluated, replace=False)
        )
        order = np.r_[selected, np.setdiff1d(np.arange(population), selected)]
        normalized, membership = normalized[order], membership[order]
    payload = f"{population}\t{evaluated}\t{len(groups)}\n" + "".join(
        "\t".join([str(label), *(format(value, ".17g") for value in vector)]) + "\n"
        for label, vector in zip(membership, normalized, strict=True)
    )
    local = _numpy_silhouette(normalized, membership, evaluated)
    input_hash = hashlib.sha256(payload.encode("ascii")).hexdigest()
    kernel_hash = hashlib.sha256(CUDA_SOURCE.encode("ascii")).hexdigest()
    identity = hashlib.sha256(f"{input_hash}:{kernel_hash}".encode("ascii")).hexdigest()
    target = Path(work) / "spark_quality" / f"{identity}.json"
    prior = read(target) if target.is_file() else None
    if prior is not None:
        if (
            prior.get("status") != "verified"
            or prior.get("host") != SPARK_HOST
            or prior.get("input_sha256") != input_hash
            or prior.get("kernel_sha256") != kernel_hash
            or prior.get("kernel_source") != CUDA_SOURCE
            or prior.get("evaluated_row_indices") != selected.tolist()
            or [row["cluster_id"] for row in prior["clusters"]] != groups
        ):
            raise ValueError(f"Stored Spark receipt changed: {target}")
        gpu = prior["gpu"]
        actual = np.asarray(prior["gpu_row_scores"])
    else:
        gpu, actual = _run_spark(payload, input_hash, kernel_hash)
    if actual.shape != local.shape or not np.isfinite(actual).all():
        raise RuntimeError("Spark returned incomplete or nonfinite silhouette results")
    error = float(np.max(np.abs(local - actual)))
    if error > TOLERANCE:
        raise RuntimeError(f"Spark and NumPy silhouette disagree by {error:.3g}")
    summaries = []
    for i, (group, count) in enumerate(zip(groups, counts.tolist(), strict=True)):
        scores = actual[membership[:evaluated] == i]
        quality = "descriptive_only" if count <= 4 or len(scores) <= 4 else "measured"
        if count == 1 or not len(scores):
            quality = "not_estimable"
        summaries.append(
            {
                "cluster_id": group,
                "population_count": count,
                "evaluated_count": len(scores),
                "silhouette_score": float(scores.mean()) if quality != "not_estimable" else None,
                "quality_status": quality,
            }
        )
    receipt = {
        "status": "verified",
        "verified_at": prior["verified_at"] if prior is not None else now(),
        "host": SPARK_HOST,
        "gpu": gpu,
        "measure": "Euclidean silhouette over standardized candidate features, float64",
        "scope": "Feature geometry only. Rally and highlight quality require separate labels.",
        "input_sha256": input_hash,
        "input_format": "ASCII TSV counts, then rows of group ordinal and five float64 columns",
        "kernel_sha256": kernel_hash,
        "kernel_source": CUDA_SOURCE,
        "population_count": population,
        "evaluated_count": evaluated,
        "evaluation_method": "all rows"
        if evaluated == population
        else "seeded uniform sample; distances against all rows",
        "sample_seed": SAMPLE_SEED if evaluated != population else None,
        "evaluated_row_indices": selected.tolist(),
        "silhouette_score": float(actual.mean()),
        "numpy_silhouette_score": float(local.mean()),
        "gpu_row_scores": actual.tolist(),
        "max_abs_error": error,
        "verification_tolerance": TOLERANCE,
        "singleton_policy": "Singleton scores are 0 overall and unavailable as cluster estimates.",
        "small_group_policy": "Scores based on two to four rows are descriptive only.",
        "clusters": summaries,
    }
    if not math.isfinite(receipt["silhouette_score"]):
        raise RuntimeError("Invalid silhouette summary")
    if prior is not None:
        if prior != receipt:
            raise ValueError(f"Stored Spark summary changed: {target}")
        return prior
    save(target, receipt)
    return receipt
