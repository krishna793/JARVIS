
import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt


def main():

    # STEP 1: Locate database
    project_root = Path(__file__).resolve().parent
    database_path = project_root / "data" / "performance.db"

    # STEP 2: Connect to database
    connection = sqlite3.connect(database_path)

    try:
        cursor = connection.execute("""
            SELECT id, total_seconds
            FROM performance_runs
            ORDER BY id ASC
        """)

        records = cursor.fetchall()

    finally:
        connection.close()

    # STEP 3: Check records
    if not records:
        print("No performance records available.")
        return

    # STEP 4: Extract data
    run_numbers = [record[0] for record in records]
    response_times = [record[1] for record in records]

    # STEP 5: Calculate average
    average_time = sum(response_times) / len(response_times)

    # STEP 6: Create chart
    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        run_numbers,
        response_times,
        label="Response time"
    )

    # STEP 7: Display values above bars
    for bar in bars:

        height = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}s",
            ha="center",
            va="bottom"
        )

    # STEP 8: Add average reference line
    plt.axhline(
        average_time,
        linestyle="--",
        label=f"Average: {average_time:.2f}s"
    )

    # STEP 9: Format chart
    plt.title("JARVIS Response Time History")
    plt.xlabel("Performance Run")
    plt.ylabel("Response Time (seconds)")

    plt.xticks(run_numbers)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    plt.tight_layout()

    # STEP 10: Save chart
    output_path = project_root / "data" / "performance_chart.png"

    plt.savefig(output_path, dpi=150)

    print(f"Chart saved at: {output_path}")

    # STEP 11: Display chart
    plt.show()


if __name__ == "__main__":
    main()
