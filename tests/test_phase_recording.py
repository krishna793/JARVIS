
import uuid

from services.performance_tracker import PerformanceTracker

tracker = PerformanceTracker()

test_run_id = "phase-test-" + str(uuid.uuid4())

test_phases = {

    "model_loading": {
        "start_elapsed_seconds": 0.0,
        "end_elapsed_seconds": 3.0,
        "duration_seconds": 3.0,
        "timing_source": "ollama_load_duration",
        "boundary_type": "estimated"
    },

    "prompt_processing": {
        "start_elapsed_seconds": 3.0,
        "end_elapsed_seconds": 3.1,
        "duration_seconds": 0.1,
        "timing_source": "ollama_prompt_eval_duration",
        "boundary_type": "estimated"
    },

    "token_generation": {
        "start_elapsed_seconds": 3.1,
        "end_elapsed_seconds": 9.1,
        "duration_seconds": 6.0,
        "timing_source": "ollama_eval_duration",
        "boundary_type": "estimated"
    }
}

tracker.record_phase_timings(
    run_id=test_run_id,
    phases=test_phases
)

saved_phases = tracker.get_phase_timings(test_run_id)

print("\n========== PHASE RECORDING TEST ==========")

for phase in saved_phases:
    print(
        phase["phase_name"],
        "| Start:", phase["start_elapsed_seconds"],
        "| End:", phase["end_elapsed_seconds"],
        "| Duration:", phase["duration_seconds"]
    )

print("\nSaved phase count:", len(saved_phases))

assert len(saved_phases) == 3

print("SUCCESS: Phase timing records saved and retrieved.")
