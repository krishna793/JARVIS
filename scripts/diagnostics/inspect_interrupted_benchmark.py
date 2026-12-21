
import sqlite3

connection = sqlite3.connect("data/performance.db")
connection.row_factory = sqlite3.Row

print("\n========== BENCHMARK RUNS ==========")

runs = connection.execute("""
    SELECT
        run_id,
        model,
        total_seconds,
        load_seconds,
        generated_tokens
    FROM performance_runs
    ORDER BY id DESC
    LIMIT 10
""").fetchall()

for run in runs:
    print(dict(run))

print("\n========== INTERRUPTED RUN ==========")

interrupted_id = "a1bb7e7c-4aa2-4c9e-b208-282935d5c5e9"

samples = connection.execute("""
    SELECT COUNT(*)
    FROM hardware_samples
    WHERE run_id = ?
""", (interrupted_id,)).fetchone()[0]

performance = connection.execute("""
    SELECT COUNT(*)
    FROM performance_runs
    WHERE run_id = ?
""", (interrupted_id,)).fetchone()[0]

print("Interrupted run ID:", interrupted_id)
print("Hardware samples:", samples)
print("Performance records:", performance)

connection.close()
