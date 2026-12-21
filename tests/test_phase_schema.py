
import sqlite3

from services.performance_tracker import PerformanceTracker

tracker = PerformanceTracker()

connection = sqlite3.connect(tracker.database_path)

try:

    rows = connection.execute("""
        PRAGMA table_info(inference_phases)
    """).fetchall()

    print("\nPHASE TABLE COLUMNS")

    for row in rows:
        print("-", row[1])

    print("\nExisting performance records:",
          connection.execute(
              "SELECT COUNT(*) FROM performance_runs"
          ).fetchone()[0])

    print("Existing hardware samples:",
          connection.execute(
              "SELECT COUNT(*) FROM hardware_samples"
          ).fetchone()[0])

    print("\nSUCCESS: Phase schema initialized.")

finally:
    connection.close()
