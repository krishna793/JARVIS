
import json
import logging
import time
import uuid

from services.performance_tracker import PerformanceTracker
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


logger = logging.getLogger(__name__)


class OllamaService:

    def __init__(self, model="qwen3.5:4b"):

        self.model = model
        self.url = "http://localhost:11434/api/chat"

        self.timeout = 180
        self.keep_alive = "30m"

        self.performance_tracker = PerformanceTracker()
        # Injected by JarvisAgent after it initializes the shared memory DB.
        self.runtime_observation_manager = None

    def get_running_models(self):
        """Return models currently loaded by the local Ollama server.

        Returns a list of model records, or None if Ollama cannot be queried.
        """
        request = Request(
            "http://localhost:11434/api/ps",
            method="GET",
        )
        try:
            with urlopen(request, timeout=10) as response:
                result = json.loads(response.read().decode("utf-8"))
            return result.get("models", [])
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            logger.warning("Could not inspect running Ollama models: %s", error)
        except Exception:
            logger.exception("Unexpected error while inspecting running Ollama models.")
        return None

    def unload_model(self):
        """Ask Ollama to unload this service's model from memory.

        Ollama interprets keep_alive=0 as an unload request. True means the
        unload request was accepted; verify actual state with get_running_models().
        """
        payload = {
            "model": self.model,
            "prompt": "",
            "keep_alive": 0,
            "stream": False,
        }
        request = Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                # Read the response so the HTTP request is fully consumed.
                response.read()
            return True
        except HTTPError as error:
            logger.error("Ollama unload request failed: HTTP %s - %s", error.code, error.reason)
        except URLError as error:
            logger.error("Could not connect to Ollama to unload model: %s", error.reason)
        except TimeoutError:
            logger.error("Ollama model unload request timed out.")
        except Exception:
            logger.exception("Unexpected error while requesting model unload.")
        return False

    def generate_response(self, messages):

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        start_time = time.perf_counter()

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            elapsed = time.perf_counter() - start_time

            total_duration = result.get("total_duration", 0)
            load_duration = result.get("load_duration", 0)
            prompt_tokens = result.get("prompt_eval_count", 0)
            prompt_duration = result.get("prompt_eval_duration", 0)
            generated_tokens = result.get("eval_count", 0)
            generation_duration = result.get("eval_duration", 0)

            total_seconds = total_duration / 1_000_000_000
            load_seconds = load_duration / 1_000_000_000
            prompt_seconds = prompt_duration / 1_000_000_000
            generation_seconds = generation_duration / 1_000_000_000

            prompt_speed = (
                prompt_tokens / prompt_seconds if prompt_seconds > 0 else 0
            )
            generation_speed = (
                generated_tokens / generation_seconds
                if generation_seconds > 0 else 0
            )

            print("\n========== JARVIS PERFORMANCE ==========")
            print(f"Python request time: {elapsed:.2f} seconds")
            print(f"Ollama total time:   {total_seconds:.2f} seconds")
            print(f"Model load time:     {load_seconds:.2f} seconds")
            print(f"\nPrompt tokens:       {prompt_tokens}")
            print(f"Prompt processing:   {prompt_seconds:.2f} seconds")
            print(f"Prompt speed:        {prompt_speed:.2f} tokens/sec")
            print(f"\nGenerated tokens:    {generated_tokens}")
            print(f"Generation time:     {generation_seconds:.2f} seconds")
            print(f"Generation speed:    {generation_speed:.2f} tokens/sec")
            print("========================================\n")

            return result["message"]["content"]

        except HTTPError as error:
            print(f"Ollama HTTP error: {error.code} - {error.reason}")
        except URLError as error:
            print(f"Could not connect to Ollama: {error.reason}")
        except TimeoutError:
            print("Ollama request timed out.")
        except json.JSONDecodeError:
            print("Ollama returned invalid JSON.")
        except (KeyError, TypeError) as error:
            print(f"Unexpected Ollama response format: {error}")
        except Exception as error:
            print(f"Unexpected error: {error}")

        return None

    def generate_response_with_tools(self, messages, tools):
        """Return the complete assistant message from a tool-enabled request.

        Unlike generate_response(), this preserves tool_calls so the agent
        can inspect and execute registered tools.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_time = time.perf_counter()

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            elapsed = time.perf_counter() - start_time

            message = result.get("message")

            if not isinstance(message, dict):
                logger.error("Ollama returned an invalid assistant message.")
                return None

            logger.info(
                "Ollama tool-enabled request completed in %.2f seconds.",
                elapsed,
            )

            return message

        except HTTPError as error:
            logger.error(
                "Ollama HTTP error: %s - %s",
                error.code,
                error.reason,
            )
        except URLError as error:
            logger.error(
                "Could not connect to Ollama: %s",
                error.reason,
            )
        except TimeoutError:
            logger.error("Ollama tool-enabled request timed out.")
        except json.JSONDecodeError:
            logger.error("Ollama returned invalid JSON.")
        except Exception:
            logger.exception(
                "Unexpected error during tool-enabled Ollama request."
            )

        return None

    def _record_runtime_observations(
        self,
        *,
        ttft_seconds,
        total_seconds,
        prompt_tokens,
        generated_tokens,
        prompt_seconds,
        generation_seconds,
        load_seconds,
        run_id,
        generated_chunks,
    ):
        """Persist measured streaming metrics without affecting the response."""
        manager = getattr(self, "runtime_observation_manager", None)
        if manager is None:
            return

        source = "OllamaService.generate_response_stream"
        metadata = {
            "run_id": run_id,
            "model": self.model,
            "generated_chunks": generated_chunks,
        }

        observations = [
            ("total_streaming_time", total_seconds, "seconds"),
            ("prompt_tokens", prompt_tokens, "tokens"),
            ("generated_tokens", generated_tokens, "tokens"),
            ("prompt_processing_time", prompt_seconds, "seconds"),
            ("generation_time", generation_seconds, "seconds"),
            ("model_load_time", load_seconds, "seconds"),
        ]

        if ttft_seconds is not None:
            observations.append((
                "time_to_first_token", ttft_seconds, "seconds"
            ))

        if generation_seconds > 0:
            observations.append((
                "generation_tokens_per_second",
                generated_tokens / generation_seconds,
                "tokens/second",
            ))

        try:
            for metric, value, unit in observations:
                manager.record_observation(
                    subject=self.model,
                    metric=metric,
                    value=value,
                    unit=unit,
                    source=source,
                    metadata=metadata,
                )
        except Exception:
            # Telemetry is best-effort. A storage issue must never discard
            # a generated answer or break the streaming caller.
            logger.exception(
                "Could not persist runtime observations for run %s.",
                run_id,
            )

    def generate_response_stream(self, messages, run_id=None):

        if run_id is None:
            run_id = str(uuid.uuid4())

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        request_start = time.perf_counter()
        first_token_time = None
        generated_chunks = 0
        final_metrics = {}
        received_done_marker = False

        try:
            with urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    line = line.decode("utf-8").strip()
                    if not line:
                        continue

                    chunk = json.loads(line)
                    message = chunk.get("message", {})
                    content = message.get("content", "")

                    if content:
                        if first_token_time is None:
                            first_token_time = (
                                time.perf_counter() - request_start
                            )
                        generated_chunks += 1
                        yield content

                    if chunk.get("done", False):
                        final_metrics = chunk
                        received_done_marker = True
                        break

            if not received_done_marker:
                raise RuntimeError(
                    "Ollama streaming response ended without a completion marker."
                )

            total_time = time.perf_counter() - request_start

            prompt_tokens = final_metrics.get("prompt_eval_count", 0)
            generated_tokens = final_metrics.get("eval_count", 0)
            prompt_duration = final_metrics.get("prompt_eval_duration", 0)
            generation_duration = final_metrics.get("eval_duration", 0)
            load_duration = final_metrics.get("load_duration", 0)

            prompt_seconds = prompt_duration / 1_000_000_000
            generation_seconds = generation_duration / 1_000_000_000
            load_seconds = load_duration / 1_000_000_000

            self.performance_tracker.record_run(
                model=self.model,
                ttft_seconds=first_token_time,
                total_seconds=total_time,
                generated_chunks=generated_chunks,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                prompt_seconds=prompt_seconds,
                generation_seconds=generation_seconds,
                load_seconds=load_seconds,
                run_id=run_id
            )

            # Ollama reports phase durations, not precise wall-clock boundaries.
            # Store cumulative boundaries derived from those reported durations.
            phases = {}

            if prompt_seconds > 0:
                phases["prompt_processing"] = {
                    "start_elapsed_seconds": 0.0,
                    "end_elapsed_seconds": prompt_seconds,
                    "duration_seconds": prompt_seconds,
                    "timing_source": "ollama_reported_duration",
                    "boundary_type": "derived_cumulative"
                }

            if generation_seconds > 0:
                generation_start = prompt_seconds if prompt_seconds > 0 else 0.0
                phases["generation"] = {
                    "start_elapsed_seconds": generation_start,
                    "end_elapsed_seconds": generation_start + generation_seconds,
                    "duration_seconds": generation_seconds,
                    "timing_source": "ollama_reported_duration",
                    "boundary_type": "derived_cumulative"
                }

            # Phase timing is an optional tracker capability.
            # Production PerformanceTracker supports it, but lightweight
            # test doubles and custom trackers may not.
            record_phase_timings = getattr(
                self.performance_tracker,
                "record_phase_timings",
                None,
            )

            if phases and callable(record_phase_timings):
                record_phase_timings(run_id, phases)

            self._record_runtime_observations(
                ttft_seconds=first_token_time,
                total_seconds=total_time,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                prompt_seconds=prompt_seconds,
                generation_seconds=generation_seconds,
                load_seconds=load_seconds,
                run_id=run_id,
                generated_chunks=generated_chunks,
            )

            generation_speed = (
                generated_tokens / generation_seconds
                if generation_seconds > 0 else 0
            )

            print("\n========== JARVIS STREAM PERFORMANCE ==========")
            ttft_display = (
                f"{first_token_time:.3f}"
                if first_token_time is not None else "N/A"
            )
            print(f"Time to first token: {ttft_display} seconds")
            print(f"Total streaming time: {total_time:.3f} seconds")
            print(f"Prompt tokens: {prompt_tokens}")
            print(f"Generated tokens: {generated_tokens}")
            print(f"Prompt processing: {prompt_seconds:.3f} seconds")
            print(f"Generation time: {generation_seconds:.3f} seconds")
            print(f"Model loading: {load_seconds:.3f} seconds")
            print(f"Generation speed: {generation_speed:.2f} tokens/sec")
            print(f"Generated text chunks: {generated_chunks}")
            print("================================================\n")

        except HTTPError as error:
            raise RuntimeError(
                f"Ollama HTTP error: {error.code} - {error.reason}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not connect to Ollama: {error.reason}"
            ) from error
        except TimeoutError as error:
            raise RuntimeError(
                "Ollama streaming request timed out."
            ) from error
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Ollama returned invalid streaming JSON."
            ) from error
