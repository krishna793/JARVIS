
import sqlite3
from statistics import mean, median


class RuntimeAnalytics:
    """
    Analyses historical JARVIS inference and hardware measurements.

    Uses the existing PerformanceTracker database.
    Does not record measurements or modify database schemas.
    """

    def __init__(self, performance_tracker):
        if performance_tracker is None:
            raise ValueError("A PerformanceTracker instance is required.")

        self.tracker = performance_tracker

    @staticmethod
    def _validate_limit(limit):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

    @staticmethod
    def _percentile(values, percentile):
        if not values:
            return None

        ordered = sorted(values)

        if len(ordered) == 1:
            return ordered[0]

        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower

        return (
            ordered[lower] * (1 - fraction)
            + ordered[upper] * fraction
        )

    def _fetch_runs(self, limit=100, model=None):
        self._validate_limit(limit)

        query = """
            SELECT
                id,
                run_id,
                timestamp,
                model,
                ttft_seconds,
                total_seconds,
                generated_tokens,
                prompt_seconds,
                generation_seconds,
                load_seconds
            FROM performance_runs
        """

        parameters = []

        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model must be a non-empty string.")

            query += " WHERE model = ?"
            parameters.append(model.strip())

        query += " ORDER BY id DESC LIMIT ?"
        parameters.append(limit)

        with self.tracker._database_connection() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, parameters).fetchall()

        return [dict(row) for row in rows]

    @staticmethod
    def _valid_values(runs, key):
        return [
            float(run[key])
            for run in runs
            if run[key] is not None
        ]

    def get_overview(self, limit=100, model=None):
        """
        Summarise the most recent inference runs.

        Throughput is calculated as total generated tokens divided
        by total generation time, rather than averaging run speeds.
        """

        runs = self._fetch_runs(limit=limit, model=model)

        if not runs:
            return {
                "sample_count": 0,
                "message": "No performance records available."
            }

        ttft = self._valid_values(runs, "ttft_seconds")
        total = self._valid_values(runs, "total_seconds")
        generation = self._valid_values(runs, "generation_seconds")
        loading = self._valid_values(runs, "load_seconds")

        throughput_runs = [
            run for run in runs
            if run["generated_tokens"] is not None
            and run["generation_seconds"] is not None
            and run["generation_seconds"] > 0
        ]

        generated_tokens = sum(
            run["generated_tokens"]
            for run in throughput_runs
        )

        generation_time = sum(
            run["generation_seconds"]
            for run in throughput_runs
        )

        return {
            "sample_count": len(runs),
            "model_filter": model,
            "average_ttft_seconds": mean(ttft) if ttft else None,
            "average_total_seconds": mean(total) if total else None,
            "median_total_seconds": median(total) if total else None,
            "p95_total_seconds": self._percentile(total, 0.95),
            "fastest_total_seconds": min(total) if total else None,
            "slowest_total_seconds": max(total) if total else None,
            "average_generation_seconds": (
                mean(generation) if generation else None
            ),
            "average_load_seconds": mean(loading) if loading else None,
            "generated_tokens": generated_tokens,
            "generation_time_seconds": generation_time,
            "overall_tokens_per_second": (
                generated_tokens / generation_time
                if generation_time > 0 else None
            )
        }

    def get_model_comparison(self, limit=500):
        """Compare recent performance measurements by model."""

        runs = self._fetch_runs(limit=limit)

        models = sorted({
            run["model"] for run in runs
        })

        comparison = {}

        for model in models:
            model_runs = [
                run for run in runs
                if run["model"] == model
            ]

            overview = self.get_overview_for_runs(model_runs)

            comparison[model] = overview

        return comparison

    def get_overview_for_runs(self, runs):
        """Calculate overview metrics for an already retrieved run group."""

        ttft = self._valid_values(runs, "ttft_seconds")
        total = self._valid_values(runs, "total_seconds")
        generation = self._valid_values(runs, "generation_seconds")

        throughput_runs = [
            run for run in runs
            if run["generated_tokens"] is not None
            and run["generation_seconds"] is not None
            and run["generation_seconds"] > 0
        ]

        token_count = sum(
            run["generated_tokens"] for run in throughput_runs
        )

        generation_time = sum(
            run["generation_seconds"] for run in throughput_runs
        )

        return {
            "sample_count": len(runs),
            "average_ttft_seconds": mean(ttft) if ttft else None,
            "average_total_seconds": mean(total) if total else None,
            "median_total_seconds": median(total) if total else None,
            "p95_total_seconds": self._percentile(total, 0.95),
            "average_generation_seconds": (
                mean(generation) if generation else None
            ),
            "overall_tokens_per_second": (
                token_count / generation_time
                if generation_time > 0 else None
            )
        }

    def get_phase_breakdown(self, limit=100):
        """Aggregate recorded inference phase durations."""

        self._validate_limit(limit)

        query = """
            SELECT
                phase_name,
                COUNT(*) AS sample_count,
                AVG(duration_seconds) AS average_seconds,
                MIN(duration_seconds) AS minimum_seconds,
                MAX(duration_seconds) AS maximum_seconds
            FROM inference_phases
            WHERE run_id IN (
                SELECT run_id
                FROM performance_runs
                WHERE run_id IS NOT NULL
                ORDER BY id DESC
                LIMIT ?
            )
            GROUP BY phase_name
            ORDER BY phase_name
        """

        with self.tracker._database_connection() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, (limit,)).fetchall()

        return {
            row["phase_name"]: {
                "sample_count": row["sample_count"],
                "average_seconds": row["average_seconds"],
                "minimum_seconds": row["minimum_seconds"],
                "maximum_seconds": row["maximum_seconds"]
            }
            for row in rows
        }

    def get_hardware_overview(self, limit=100):
        """Summarise hardware samples linked to recent inference runs."""

        self._validate_limit(limit)

        query = """
            SELECT
                COUNT(*) AS sample_count,
                AVG(h.cpu_percent) AS average_cpu_percent,
                MAX(h.cpu_percent) AS peak_cpu_percent,
                AVG(h.ram_percent) AS average_ram_percent,
                MAX(h.ram_percent) AS peak_ram_percent,
                AVG(h.gpu_percent) AS average_gpu_percent,
                MAX(h.gpu_percent) AS peak_gpu_percent,
                MAX(h.vram_used_mb) AS peak_vram_used_mb,
                MAX(h.temperature_c) AS peak_temperature_c,
                MAX(h.power_watts) AS peak_power_watts
            FROM hardware_samples h
            INNER JOIN (
                SELECT run_id
                FROM performance_runs
                WHERE run_id IS NOT NULL
                ORDER BY id DESC
                LIMIT ?
            ) recent_runs
            ON h.run_id = recent_runs.run_id
        """

        with self.tracker._database_connection() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(query, (limit,)).fetchone()

        return dict(row)
