
from services.performance_tracker import PerformanceTracker


def main():

    tracker = PerformanceTracker()

    runs = tracker.get_run_comparison(limit=10)

    if not runs:
        print("No linked experiment runs found.")
        return

    print("\n========== JARVIS EXPERIMENT COMPARISON ==========")

    for index, run in enumerate(runs, start=1):

        print(f"\nEXPERIMENT {index}")
        print("-" * 45)

        print("Run ID:", run["run_id"])
        print("Model:", run["model"])
        print("Timestamp:", run["timestamp"])

        print("\nINFERENCE PERFORMANCE")

        print("Total time:", run["total_seconds"])
        print("TTFT:", run["ttft_seconds"])
        print("Generated tokens:", run["generated_tokens"])
        print("Generation time:", run["generation_seconds"])

        print("\nHARDWARE PERFORMANCE")

        print("Samples:", run["sample_count"])
        print("Average CPU:", run["avg_cpu"])
        print("Average RAM:", run["avg_ram"])
        print("Average GPU:", run["avg_gpu"])
        print("Peak GPU:", run["peak_gpu"])
        print("Average VRAM:", run["avg_vram"])
        print("Peak VRAM:", run["peak_vram"])

    print("\n==================================================")


if __name__ == "__main__":
    main()
