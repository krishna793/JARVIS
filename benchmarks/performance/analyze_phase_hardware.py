
import csv
import sqlite3
from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).parent

DB_PATH = BASE_DIR / "data" / "performance.db"

OUTPUT_PATH = BASE_DIR / "phase_hardware_analysis_v3.csv"

METRICS = [
    "cpu_percent",
    "ram_percent",
    "gpu_percent",
    "vram_used_mb",
    "temperature_c",
    "power_watts",
]


# ============================================================
# STATISTICS
# ============================================================

def calculate_statistics(values):

    valid_values = [
        float(value)
        for value in values
        if value is not None
    ]

    if not valid_values:
        return {
            "average": None,
            "minimum": None,
            "maximum": None,
            "valid_count": 0,
        }

    return {
        "average": sum(valid_values) / len(valid_values),
        "minimum": min(valid_values),
        "maximum": max(valid_values),
        "valid_count": len(valid_values),
    }


def format_value(value):

    if value is None:
        return "N/A"

    return f"{value:.3f}"


# ============================================================
# DATABASE
# ============================================================

def load_experiment_data(connection):

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            id,
            run_id,
            model,
            timestamp,
            total_seconds,
            ttft_seconds,
            prompt_seconds,
            generation_seconds,
            load_seconds

        FROM performance_runs

        WHERE run_id IS NOT NULL

        ORDER BY timestamp
        """
    )

    performance_runs = cursor.fetchall()

    cursor.execute(
        """
        SELECT
            run_id,
            phase_name,
            start_elapsed_seconds,
            end_elapsed_seconds,
            duration_seconds,
            timing_source,
            boundary_type

        FROM inference_phases

        ORDER BY run_id, start_elapsed_seconds
        """
    )

    phases = cursor.fetchall()

    cursor.execute(
        """
        SELECT
            id,
            run_id,
            elapsed_seconds,
            cpu_percent,
            ram_percent,
            gpu_percent,
            vram_used_mb,
            temperature_c,
            power_watts

        FROM hardware_samples

        ORDER BY run_id, elapsed_seconds
        """
    )

    samples = cursor.fetchall()

    return performance_runs, phases, samples


# ============================================================
# BUILD V3 TIMELINE
# ============================================================

def build_timeline(performance, run_phases):

    phases_by_name = {
        phase["phase_name"]: phase
        for phase in run_phases
    }

    required_phases = [
        "model_loading",
        "prompt_processing",
        "token_generation",
    ]

    missing = [
        name
        for name in required_phases
        if name not in phases_by_name
    ]

    if missing:
        raise ValueError(
            f"Missing phase records: {', '.join(missing)}"
        )

    load_phase = phases_by_name["model_loading"]
    prompt_phase = phases_by_name["prompt_processing"]
    generation_phase = phases_by_name["token_generation"]

    total_seconds = performance["total_seconds"]
    ttfc_seconds = performance["ttft_seconds"]

    if total_seconds is None or ttfc_seconds is None:
        raise ValueError("Missing total time or first-content time.")

    if total_seconds <= 0 or ttfc_seconds < 0:
        raise ValueError("Invalid performance timing values.")

    # The phase start is aligned to the sampler's elapsed clock.
    request_start = load_phase["start_elapsed_seconds"]

    request_end = request_start + total_seconds
    first_content = request_start + ttfc_seconds

    load_start = load_phase["start_elapsed_seconds"]
    load_end = load_phase["end_elapsed_seconds"]

    prompt_start = prompt_phase["start_elapsed_seconds"]
    prompt_end = prompt_phase["end_elapsed_seconds"]

    # Derived interval: time between prompt completion
    # and Python observing the first non-empty content chunk.
    pre_content_start = prompt_end
    pre_content_end = first_content

    # Derived interval: time after first content until
    # the Python streaming operation finishes.
    post_content_start = first_content
    post_content_end = request_end

    intervals = [
        {
            "interval_name": "model_loading",
            "start": load_start,
            "end": load_end,
            "timing_source": load_phase["timing_source"],
            "boundary_type": load_phase["boundary_type"],
        },
        {
            "interval_name": "prompt_processing",
            "start": prompt_start,
            "end": prompt_end,
            "timing_source": prompt_phase["timing_source"],
            "boundary_type": prompt_phase["boundary_type"],
        },
    ]

    if pre_content_end > pre_content_start:

        intervals.append({
            "interval_name": "pre_first_content_overhead",
            "start": pre_content_start,
            "end": pre_content_end,
            "timing_source": "derived_from_ttfc",
            "boundary_type": "estimated",
        })

    if post_content_end > post_content_start:

        intervals.append({
            "interval_name": "post_first_content_streaming",
            "start": post_content_start,
            "end": post_content_end,
            "timing_source": "derived_from_total_and_ttfc",
            "boundary_type": "estimated",
        })

    # Sort intervals to ensure chronological assignment.
    intervals.sort(key=lambda item: item["start"])

    # Compare Ollama's native generation duration with
    # the derived time after first content.
    native_generation = generation_phase["duration_seconds"]

    derived_post_content = max(
        0.0,
        total_seconds - ttfc_seconds
    )

    generation_difference = (
        native_generation - derived_post_content
    )

    timing_comparison = {
        "native_generation_seconds": native_generation,
        "derived_post_content_seconds": derived_post_content,
        "generation_duration_difference_seconds": generation_difference,
        "total_seconds": total_seconds,
        "ttfc_seconds": ttfc_seconds,
        "request_start_elapsed_seconds": request_start,
        "request_end_elapsed_seconds": request_end,
        "first_content_elapsed_seconds": first_content,
    }

    return intervals, timing_comparison


# ============================================================
# ANALYZE HARDWARE SAMPLES
# ============================================================

def analyze_interval(
    interval,
    matching_samples,
    performance,
    timing_comparison
):

    result = {
        "run_id": performance["run_id"],
        "model": performance["model"],
        "experiment_timestamp": performance["timestamp"],

        "interval_name": interval["interval_name"],
        "interval_start_seconds": interval["start"],
        "interval_end_seconds": interval["end"],
        "interval_duration_seconds": (
            interval["end"] - interval["start"]
        ),

        "timing_source": interval["timing_source"],
        "boundary_type": interval["boundary_type"],

        "hardware_sample_count": len(matching_samples),

        "native_generation_seconds": (
            timing_comparison["native_generation_seconds"]
        ),
        "derived_post_content_seconds": (
            timing_comparison["derived_post_content_seconds"]
        ),
        "generation_duration_difference_seconds": (
            timing_comparison["generation_duration_difference_seconds"]
        ),
    }

    for metric in METRICS:

        values = [
            sample[metric]
            for sample in matching_samples
        ]

        stats = calculate_statistics(values)

        result[f"{metric}_average"] = stats["average"]
        result[f"{metric}_minimum"] = stats["minimum"]
        result[f"{metric}_maximum"] = stats["maximum"]
        result[f"{metric}_valid_count"] = stats["valid_count"]

    if matching_samples:

        result["first_sample_elapsed_seconds"] = min(
            sample["elapsed_seconds"]
            for sample in matching_samples
        )

        result["last_sample_elapsed_seconds"] = max(
            sample["elapsed_seconds"]
            for sample in matching_samples
        )

    else:

        result["first_sample_elapsed_seconds"] = None
        result["last_sample_elapsed_seconds"] = None

    return result


# ============================================================
# ANALYZE ALL EXPERIMENTS
# ============================================================

def analyze_all_runs(performance_runs, phases, samples):

    phases_by_run = defaultdict(list)
    samples_by_run = defaultdict(list)

    for phase in phases:
        phases_by_run[phase["run_id"]].append(phase)

    for sample in samples:
        samples_by_run[sample["run_id"]].append(sample)

    results = []

    summary = {
        "experiments": 0,
        "total_samples": 0,
        "assigned_samples": 0,
        "unassigned_samples": 0,
        "timing_warnings": 0,
    }

    for performance in performance_runs:

        run_id = performance["run_id"]

        run_phases = phases_by_run.get(run_id, [])
        run_samples = samples_by_run.get(run_id, [])

        if not run_phases:
            print(f"\nSkipping {run_id}: no phase records.")
            continue

        print("\n" + "=" * 70)
        print("EXPERIMENT:", run_id)
        print("=" * 70)

        try:

            intervals, timing_comparison = build_timeline(
                performance,
                run_phases
            )

        except ValueError as error:

            print("TIMELINE ERROR:", error)
            summary["timing_warnings"] += 1
            continue

        print(
            "Time to first content:",
            f"{timing_comparison['ttfc_seconds']:.3f}s"
        )

        print(
            "Native Ollama generation:",
            f"{timing_comparison['native_generation_seconds']:.3f}s"
        )

        print(
            "Derived post-content streaming:",
            f"{timing_comparison['derived_post_content_seconds']:.3f}s"
        )

        print(
            "Generation duration difference:",
            f"{timing_comparison['generation_duration_difference_seconds']:.3f}s"
        )

        # A large difference indicates that the timing
        # definitions need further investigation.
        if abs(
            timing_comparison["generation_duration_difference_seconds"]
        ) > 0.5:

            print("WARNING: Timing difference exceeds 0.5 seconds.")
            summary["timing_warnings"] += 1

        assigned_sample_ids = set()

        for interval in intervals:

            start = interval["start"]
            end = interval["end"]

            matching_samples = [
                sample
                for sample in run_samples
                if (
                    sample["id"] not in assigned_sample_ids
                    and start <= sample["elapsed_seconds"] <= end
                )
            ]

            for sample in matching_samples:
                assigned_sample_ids.add(sample["id"])

            result = analyze_interval(
                interval,
                matching_samples,
                performance,
                timing_comparison
            )

            results.append(result)

            print(f"\nINTERVAL: {interval['interval_name']}")
            print(f"Duration: {result['interval_duration_seconds']:.3f}s")
            print(f"Hardware samples: {len(matching_samples)}")

            for metric in METRICS:

                print(
                    f"{metric}: "
                    f"average={format_value(result[f'{metric}_average'])}, "
                    f"maximum={format_value(result[f'{metric}_maximum'])}"
                )

        unassigned_samples = [
            sample
            for sample in run_samples
            if sample["id"] not in assigned_sample_ids
        ]

        print("\nSAMPLE COVERAGE")
        print("Total:", len(run_samples))
        print("Assigned:", len(assigned_sample_ids))
        print("Unassigned:", len(unassigned_samples))

        summary["experiments"] += 1
        summary["total_samples"] += len(run_samples)
        summary["assigned_samples"] += len(assigned_sample_ids)
        summary["unassigned_samples"] += len(unassigned_samples)

    return results, summary


# ============================================================
# CSV EXPORT
# ============================================================

def export_results(results):

    if not results:
        print("\nNo results to export.")
        return

    fieldnames = list(results[0].keys())

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV exported successfully:")
    print(OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print("JARVIS PHASE-AWARE HARDWARE ANALYSIS V3")
    print("==============================================")

    if not DB_PATH.exists():

        print("ERROR: Database not found:")
        print(DB_PATH)
        return

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        performance_runs, phases, samples = load_experiment_data(
            connection
        )

        print("Performance records:", len(performance_runs))
        print("Phase records:", len(phases))
        print("Hardware samples:", len(samples))

        results, summary = analyze_all_runs(
            performance_runs,
            phases,
            samples
        )

        export_results(results)

        print("\n==============================================")
        print("FINAL SUMMARY")
        print("==============================================")

        print("Experiments analyzed:", summary["experiments"])
        print("Intervals exported:", len(results))
        print("Hardware samples:", summary["total_samples"])
        print("Assigned samples:", summary["assigned_samples"])
        print("Unassigned samples:", summary["unassigned_samples"])
        print("Timing warnings:", summary["timing_warnings"])

        print("\nAnalysis completed.")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
