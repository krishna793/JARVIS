
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

class PerformanceTracker:

    def __init__(self):

        project_root = Path(__file__).resolve().parents[1]

        self.database_path = (
            project_root / "data" / "performance.db"
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()
        self.initialize_telemetry_schema()

    @contextmanager

    def _database_connection(self):
        """
        Manage SQLite connection lifecycle.

        Commits successful transactions, rolls back failures,
        and always closes the connection.
        """
        connection = sqlite3.connect(self.database_path)

        try:
            yield connection

        except BaseException:
            connection.rollback()
            raise

        else:
            connection.commit()

        finally:
            connection.close()
    # ==========================================
    # DATABASE INITIALIZATION
    # ==========================================

    def initialize_database(self):

        with self._database_connection() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS performance_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model TEXT NOT NULL,
                    ttft_seconds REAL,
                    total_seconds REAL,
                    generated_chunks INTEGER,
                    prompt_tokens INTEGER,
                    generated_tokens INTEGER,
                    prompt_seconds REAL,
                    generation_seconds REAL,
                    load_seconds REAL
                )
            """)

            cursor = connection.execute(
                "PRAGMA table_info(performance_runs)"
            )

            existing_columns = {
                column[1] for column in cursor.fetchall()
            }

            new_columns = {
                "prompt_tokens": "INTEGER",
                "generated_tokens": "INTEGER",
                "prompt_seconds": "REAL",
                "generation_seconds": "REAL",
                "load_seconds": "REAL",
                "run_id": "TEXT"
            }

            for column_name, data_type in new_columns.items():

                if column_name not in existing_columns:

                    connection.execute(
                        f"""
                        ALTER TABLE performance_runs
                        ADD COLUMN {column_name} {data_type}
                        """
                    )

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                idx_performance_runs_run_id
                ON performance_runs(run_id)
                WHERE run_id IS NOT NULL
            """)

    # ==========================================
    # RECORD PERFORMANCE
    # ==========================================

    def record_run(
        self,
        model,
        ttft_seconds,
        total_seconds,
        generated_chunks,
        prompt_tokens=None,
        generated_tokens=None,
        prompt_seconds=None,
        generation_seconds=None,
        load_seconds=None,
        run_id=None
    ):

        timestamp = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        with self._database_connection() as connection:

            connection.execute("""
                INSERT INTO performance_runs (
                    timestamp,
                    model,
                    ttft_seconds,
                    total_seconds,
                    generated_chunks,
                    prompt_tokens,
                    generated_tokens,
                    prompt_seconds,
                    generation_seconds,
                    load_seconds,
                    run_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                timestamp,
                model,
                ttft_seconds,
                total_seconds,
                generated_chunks,
                prompt_tokens,
                generated_tokens,
                prompt_seconds,
                generation_seconds,
                load_seconds,
                run_id
            ))

    # ==========================================
    # RETRIEVE RECENT PERFORMANCE RUNS
    # ==========================================

    def get_recent_runs(self, limit=10):

        with self._database_connection() as connection:

            cursor = connection.execute("""
                SELECT
                    timestamp,
                    model,
                    ttft_seconds,
                    total_seconds,
                    generated_chunks,
                    prompt_tokens,
                    generated_tokens,
                    prompt_seconds,
                    generation_seconds,
                    load_seconds
                FROM performance_runs
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))

            return cursor.fetchall()

    # ==========================================
    # DISPLAY PERFORMANCE HISTORY
    # ==========================================

    def display_history(self, limit=10):

        runs = self.get_recent_runs(limit)

        print("\n========== JARVIS PERFORMANCE HISTORY ==========")

        if not runs:

            print("No performance records found.")

        else:

            for run in runs:

                (
                    timestamp,
                    model,
                    ttft,
                    total,
                    chunks,
                    prompt_tokens,
                    generated_tokens,
                    prompt_seconds,
                    generation_seconds,
                    load_seconds
                ) = run

                print(f"\nDate: {timestamp}")
                print(f"Model: {model}")
                print(f"Time to first content: {ttft} seconds")
                print(f"Total time: {total} seconds")
                print(f"Generated chunks: {chunks}")
                print(f"Prompt tokens: {prompt_tokens}")
                print(f"Generated tokens: {generated_tokens}")
                print(f"Prompt processing: {prompt_seconds} seconds")
                print(f"Generation time: {generation_seconds} seconds")
                print(f"Model loading: {load_seconds} seconds")

        print("\n================================================")

    # ==========================================
    # PERFORMANCE STATISTICS
    # ==========================================

    def get_statistics(self):

        with self._database_connection() as connection:

            cursor = connection.execute("""
                SELECT
                    COUNT(*),
                    AVG(ttft_seconds),
                    AVG(total_seconds),
                    MIN(total_seconds),
                    MAX(total_seconds),
                    AVG(generation_seconds)
                FROM performance_runs
            """)

            result = cursor.fetchone()

            return {
                "total_runs": result[0],
                "average_ttft": result[1],
                "average_total": result[2],
                "fastest_run": result[3],
                "slowest_run": result[4],
                "average_generation": result[5]
            }

    # ==========================================
    # DISPLAY PERFORMANCE ANALYTICS
    # ==========================================

    def display_statistics(self):

        stats = self.get_statistics()

        print("\n========== JARVIS PERFORMANCE ANALYTICS ==========")

        if stats["total_runs"] == 0:

            print("No performance records available.")

        else:

            print(f"Total runs: {stats['total_runs']}")
            print(f"Average TTFC: {stats['average_ttft']:.3f} seconds")
            print(f"Average response: {stats['average_total']:.3f} seconds")
            print(f"Fastest response: {stats['fastest_run']:.3f} seconds")
            print(f"Slowest response: {stats['slowest_run']:.3f} seconds")

            if stats["average_generation"] is not None:

                print(
                    f"Average generation time: "
                    f"{stats['average_generation']:.3f} seconds"
                )

        print("==================================================")

    # ==========================================
    # TELEMETRY SCHEMA AND MIGRATIONS
    # ==========================================

    def initialize_telemetry_schema(self):

        with self._database_connection() as connection:

            cursor = connection.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hardware_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    elapsed_seconds REAL,
                    cpu_percent REAL,
                    ram_percent REAL,
                    gpu_percent REAL,
                    vram_used_mb REAL,
                    vram_total_mb REAL,
                    temperature_c REAL,
                    power_watts REAL
                )
            """)

            # Safely add new sample-window timestamp columns.
            cursor.execute("PRAGMA table_info(hardware_samples)")

            hardware_columns = {
                row[1] for row in cursor.fetchall()
            }

            if "sample_started_elapsed_seconds" not in hardware_columns:

                cursor.execute("""
                    ALTER TABLE hardware_samples
                    ADD COLUMN sample_started_elapsed_seconds REAL
                """)

            if "sample_completed_elapsed_seconds" not in hardware_columns:

                cursor.execute("""
                    ALTER TABLE hardware_samples
                    ADD COLUMN sample_completed_elapsed_seconds REAL
                """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_hardware_samples_run_id
                ON hardware_samples(run_id)
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS inference_phases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    phase_name TEXT NOT NULL,
                    start_elapsed_seconds REAL NOT NULL,
                    end_elapsed_seconds REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    timing_source TEXT NOT NULL,
                    boundary_type TEXT NOT NULL,
                    UNIQUE(run_id, phase_name)
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_inference_phases_run_id
                ON inference_phases(run_id)
            """)

    # ==========================================
    # RECORD HARDWARE SAMPLE
    # ==========================================

    def record_hardware_sample(
        self,
        run_id,
        report,
        elapsed_seconds=None,
        sample_started_elapsed_seconds=None,
        sample_completed_elapsed_seconds=None
    ):

        gpu = report.get("gpu", {})
        system = report.get("system", {})

        gpu_available = gpu.get("available", False)

        timestamp = datetime.now(timezone.utc).isoformat()

        gpu_percent = (
            gpu.get("utilization_percent") if gpu_available else None
        )

        vram_used = (
            gpu.get("vram_used_mb") if gpu_available else None
        )

        vram_total = (
            gpu.get("vram_total_mb") if gpu_available else None
        )

        temperature = (
            gpu.get("temperature_c") if gpu_available else None
        )

        power = (
            gpu.get("power_watts") if gpu_available else None
        )

        with self._database_connection() as connection:

            connection.execute("""
                INSERT INTO hardware_samples (
                    run_id,
                    timestamp,
                    elapsed_seconds,
                    sample_started_elapsed_seconds,
                    sample_completed_elapsed_seconds,
                    cpu_percent,
                    ram_percent,
                    gpu_percent,
                    vram_used_mb,
                    vram_total_mb,
                    temperature_c,
                    power_watts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                timestamp,
                elapsed_seconds,
                sample_started_elapsed_seconds,
                sample_completed_elapsed_seconds,
                system.get("cpu_percent"),
                system.get("ram_percent"),
                gpu_percent,
                vram_used,
                vram_total,
                temperature,
                power
            ))

    # ==========================================
    # RETRIEVE HARDWARE SAMPLES
    # ==========================================

    def get_hardware_samples(self, run_id):

        with self._database_connection() as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT *
                FROM hardware_samples
                WHERE run_id = ?
                ORDER BY elapsed_seconds ASC
            """, (run_id,))

            return [dict(row) for row in cursor.fetchall()]

    # ==========================================
    # HARDWARE STATISTICS
    # ==========================================

    def get_hardware_statistics(self, run_id):

        samples = self.get_hardware_samples(run_id)

        if not samples:

            return {
                "sample_count": 0,
                "message": "No hardware samples found."
            }

        def values(key):

            return [
                sample[key]
                for sample in samples
                if sample[key] is not None
            ]

        cpu = values("cpu_percent")
        ram = values("ram_percent")
        gpu = values("gpu_percent")
        vram = values("vram_used_mb")
        temperature = values("temperature_c")
        power = values("power_watts")

        def average(data):
            return sum(data) / len(data) if data else None

        def peak(data):
            return max(data) if data else None

        return {
            "sample_count": len(samples),
            "cpu_average": average(cpu),
            "cpu_peak": peak(cpu),
            "ram_average": average(ram),
            "ram_peak": peak(ram),
            "gpu_average": average(gpu),
            "gpu_peak": peak(gpu),
            "vram_average_mb": average(vram),
            "vram_peak_mb": peak(vram),
            "temperature_average": average(temperature),
            "temperature_peak": peak(temperature),
            "power_average_watts": average(power),
            "power_peak_watts": peak(power)
        }

    # ==========================================
    # COMPARE INFERENCE RUNS
    # ==========================================

    def get_run_comparison(self, limit=10):

        with self._database_connection() as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT
                    p.run_id,
                    p.timestamp,
                    p.model,
                    p.ttft_seconds,
                    p.total_seconds,
                    p.generated_tokens,
                    p.generation_seconds,

                    COUNT(h.id) AS sample_count,

                    AVG(h.cpu_percent) AS avg_cpu,
                    MAX(h.cpu_percent) AS peak_cpu,

                    AVG(h.ram_percent) AS avg_ram,
                    MAX(h.ram_percent) AS peak_ram,

                    AVG(h.gpu_percent) AS avg_gpu,
                    MAX(h.gpu_percent) AS peak_gpu,

                    AVG(h.vram_used_mb) AS avg_vram,
                    MAX(h.vram_used_mb) AS peak_vram

                FROM performance_runs p

                LEFT JOIN hardware_samples h
                    ON p.run_id = h.run_id

                WHERE p.run_id IS NOT NULL

                GROUP BY p.id

                ORDER BY p.id DESC

                LIMIT ?
            """, (limit,))

            return [dict(row) for row in cursor.fetchall()]

    # ==========================================
    # RECORD INFERENCE PHASE TIMINGS
    # ==========================================

    def record_phase_timings(self, run_id, phases):

        if not run_id:
            raise ValueError("A valid run_id is required.")

        with self._database_connection() as connection:

            for phase_name, details in phases.items():

                connection.execute("""
                    INSERT OR REPLACE INTO inference_phases (
                        run_id,
                        phase_name,
                        start_elapsed_seconds,
                        end_elapsed_seconds,
                        duration_seconds,
                        timing_source,
                        boundary_type
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    run_id,
                    phase_name,
                    details["start_elapsed_seconds"],
                    details["end_elapsed_seconds"],
                    details["duration_seconds"],
                    details["timing_source"],
                    details["boundary_type"]
                ))

    # ==========================================
    # RETRIEVE INFERENCE PHASE TIMINGS
    # ==========================================

    def get_phase_timings(self, run_id):

        with self._database_connection() as connection:

            connection.row_factory = sqlite3.Row

            rows = connection.execute("""
                SELECT *
                FROM inference_phases
                WHERE run_id = ?
                ORDER BY start_elapsed_seconds ASC
            """, (run_id,)).fetchall()

            return [dict(row) for row in rows]
