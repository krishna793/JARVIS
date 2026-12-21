
import sqlite3

connection = sqlite3.connect("data/performance.db")
connection.row_factory = sqlite3.Row

print("\n========== LATEST INFERENCE RUN ==========")

run = connection.execute("""
    SELECT *
    FROM performance_runs
    ORDER BY id DESC
    LIMIT 1
""").fetchone()

if run is None:
    print("No inference records found.")

else:
    run_id = run["run_id"]

    print("Run ID:", run_id)
    print("Model:", run["model"])
    print("Total time:", run["total_seconds"])
    print("Generated tokens:", run["generated_tokens"])

    print("\n========== LINKED HARDWARE SAMPLES ==========")

    samples = connection.execute("""
        SELECT *
        FROM hardware_samples
        WHERE run_id = ?
        ORDER BY id
    """, (run_id,)).fetchall()

    print("Sample count:", len(samples))

    for sample in samples:
        print(
            f"Elapsed: {sample['elapsed_seconds']:.2f}s | "
            f"CPU: {sample['cpu_percent']}% | "
            f"GPU: {sample['gpu_percent']}% | "
            f"VRAM: {sample['vram_used_mb']} MB"
        )

    if samples:
        print("\nSUCCESS: Inference and hardware records are linked.")
    else:
        print("\nWARNING: No hardware samples found for this run.")

connection.close()
