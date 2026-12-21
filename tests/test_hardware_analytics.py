
from services.performance_tracker import PerformanceTracker

tracker = PerformanceTracker()

# Retrieve the latest inference run.
runs = tracker.get_recent_runs(limit=1)

if not runs:
    print("No inference runs available.")

else:
    # Your get_recent_runs() returns the timestamp first.
    # Retrieve the latest run ID directly from SQLite.
    import sqlite3

    connection = sqlite3.connect(tracker.database_path)

    result = connection.execute("""
        SELECT run_id
        FROM performance_runs
        ORDER BY id DESC
        LIMIT 1
    """).fetchone()

    connection.close()

    run_id = result[0]

    print("\nExperiment ID:", run_id)

    statistics = tracker.get_hardware_statistics(run_id)

    print("\n========== HARDWARE ANALYTICS ==========")

    for metric, value in statistics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.2f}")
        else:
            print(f"{metric}: {value}")

    print("========================================")
