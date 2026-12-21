
import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).parent / "data" / "performance.db"

EXPERIMENT_ID = "cf185704-b851-461d-8ae0-85802dd123f4"


def get_columns(cursor, table_name):
    cursor.execute(f"PRAGMA table_info({table_name})")
    return [row["name"] for row in cursor.fetchall()]


def main():

    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}")
        return

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    cursor = connection.cursor()

    try:

        print("\n========== EXPERIMENT VERIFICATION ==========")
        print("Experiment ID:", EXPERIMENT_ID)

        # 1. Check performance run.
        performance_columns = get_columns(cursor, "performance_runs")

        if "run_id" not in performance_columns:
            print("\nERROR: run_id column missing from performance_runs.")
            return

        cursor.execute(
            """
            SELECT *
            FROM performance_runs
            WHERE run_id = ?
            """,
            (EXPERIMENT_ID,)
        )

        performance = cursor.fetchone()

        if performance is None:
            print("\nERROR: No performance record found.")
        else:
            print("\n[1] PERFORMANCE RECORD: FOUND")

            for key, value in dict(performance).items():
                print(f"{key}: {value}")

        # 2. Check inference phases.
        phase_columns = get_columns(cursor, "inference_phases")

        if "run_id" not in phase_columns:
            print("\nERROR: run_id column missing from inference_phases.")
            return

        cursor.execute(
            """
            SELECT *
            FROM inference_phases
            WHERE run_id = ?
            ORDER BY start_elapsed_seconds
            """,
            (EXPERIMENT_ID,)
        )

        phases = cursor.fetchall()

        print(f"\n[2] INFERENCE PHASES: {len(phases)} FOUND")

        for phase in phases:
            phase = dict(phase)

            print(f"\nPhase: {phase['phase_name']}")
            print(
                f"Start: {phase['start_elapsed_seconds']:.3f}s"
            )
            print(
                f"End: {phase['end_elapsed_seconds']:.3f}s"
            )
            print(
                f"Duration: {phase['duration_seconds']:.3f}s"
            )
            print("Timing source:", phase["timing_source"])
            print("Boundary type:", phase["boundary_type"])

        # 3. Check hardware samples.
        hardware_columns = get_columns(cursor, "hardware_samples")

        if "run_id" not in hardware_columns:
            print("\nERROR: run_id column missing from hardware_samples.")
            return

        cursor.execute(
            """
            SELECT *
            FROM hardware_samples
            WHERE run_id = ?
            ORDER BY elapsed_seconds
            """,
            (EXPERIMENT_ID,)
        )

        samples = cursor.fetchall()

        print(f"\n[3] HARDWARE SAMPLES: {len(samples)} FOUND")

        if samples:
            print("\nFirst hardware sample:")
            print(dict(samples[0]))

            print("\nLast hardware sample:")
            print(dict(samples[-1]))

        # 4. Count hardware samples inside each phase.
        print("\n[4] HARDWARE SAMPLES PER PHASE")

        if "elapsed_seconds" not in hardware_columns:
            print("Cannot calculate phase alignment: elapsed_seconds missing.")
        elif not phases:
            print("No phase records available.")
        else:
            for phase in phases:

                phase = dict(phase)

                start = phase["start_elapsed_seconds"]
                end = phase["end_elapsed_seconds"]

                matching_samples = [
                    sample
                    for sample in samples
                    if start <= sample["elapsed_seconds"] <= end
                ]

                print(
                    f"{phase['phase_name']}: "
                    f"{len(matching_samples)} samples "
                    f"within {start:.3f}s - {end:.3f}s"
                )

        # 5. Final verification.
        print("\n========== VERIFICATION RESULT ==========")

        if performance and len(phases) == 3 and len(samples) > 0:
            print("PASS: Performance record found.")
            print("PASS: Three inference phases found.")
            print("PASS: Hardware samples found.")
            print("PASS: All records use the same experiment ID.")
        else:
            print("CHECK REQUIRED: One or more expected records are missing.")

        print("\n=========================================")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
