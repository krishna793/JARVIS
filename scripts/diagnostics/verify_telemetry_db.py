
import sqlite3
from services.performance_tracker import PerformanceTracker

# Initialize the tracker, which should run the migrations.
tracker = PerformanceTracker()

connection = sqlite3.connect("data/performance.db")

print("Performance columns:")
for column in connection.execute(
    "PRAGMA table_info(performance_runs)"
):
    print("-", column[1])

print("\nHardware table:")
result = connection.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name = 'hardware_samples'
""").fetchone()

print(result)

connection.close()
