
import json
import logging
import time
import uuid

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from core.agent import JarvisAgent
from services.ollama_service import OllamaService


logger = logging.getLogger(__name__)


class ToolStreamingOllamaService(OllamaService):
    """Ollama streaming service that also captures native tool calls."""

    def __init__(self, model="qwen3.5:4b"):
        super().__init__(model=model)
        self.last_tool_calls = []

    def generate_response_stream_with_tools(
        self,
        messages,
        tools,
        run_id=None,
    ):
        if run_id is None:
            run_id = str(uuid.uuid4())

        self.last_tool_calls = []

        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive,
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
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

                    tool_calls = message.get("tool_calls") or []

                    if tool_calls:
                        self.last_tool_calls.extend(tool_calls)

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
                    "Ollama streaming response ended without "
                    "a completion marker."
                )

            total_time = time.perf_counter() - request_start

            prompt_tokens = final_metrics.get("prompt_eval_count", 0)
            generated_tokens = final_metrics.get("eval_count", 0)

            prompt_seconds = (
                final_metrics.get("prompt_eval_duration", 0)
                / 1_000_000_000
            )

            generation_seconds = (
                final_metrics.get("eval_duration", 0)
                / 1_000_000_000
            )

            load_seconds = (
                final_metrics.get("load_duration", 0)
                / 1_000_000_000
            )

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
                run_id=run_id,
            )

            phases = {}

            if prompt_seconds > 0:
                phases["prompt_processing"] = {
                    "start_elapsed_seconds": 0.0,
                    "end_elapsed_seconds": prompt_seconds,
                    "duration_seconds": prompt_seconds,
                    "timing_source": "ollama_reported_duration",
                    "boundary_type": "derived_cumulative",
                }

            if generation_seconds > 0:
                phases["generation"] = {
                    "start_elapsed_seconds": prompt_seconds,
                    "end_elapsed_seconds": (
                        prompt_seconds + generation_seconds
                    ),
                    "duration_seconds": generation_seconds,
                    "timing_source": "ollama_reported_duration",
                    "boundary_type": "derived_cumulative",
                }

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

            logger.info(
                "Streaming request completed. Tool calls: %s",
                len(self.last_tool_calls),
            )

            generation_speed = (
                generated_tokens / generation_seconds
                if generation_seconds > 0 else 0
            )

            print("\n========== JARVIS STREAM PERFORMANCE ==========")
            print(
                "Time to first token: "
                + (
                    f"{first_token_time:.3f} seconds"
                    if first_token_time is not None
                    else "N/A"
                )
            )
            print(f"Total streaming time: {total_time:.3f} seconds")
            print(f"Prompt tokens: {prompt_tokens}")
            print(f"Generated tokens: {generated_tokens}")
            print(f"Prompt processing: {prompt_seconds:.3f} seconds")
            print(f"Generation time: {generation_seconds:.3f} seconds")
            print(f"Model loading: {load_seconds:.3f} seconds")
            print(f"Generation speed: {generation_speed:.2f} tokens/sec")
            print(f"Generated text chunks: {generated_chunks}")
            print(f"Tool calls: {len(self.last_tool_calls)}")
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


class StreamingJarvisAgent(JarvisAgent):
    """JARVIS agent with native tool calling in streaming conversations."""

    def __init__(self):
        super().__init__()

        model = self.ollama.model

        self.ollama = ToolStreamingOllamaService(model=model)

        self.ollama.runtime_observation_manager = (
            self.runtime_observation_manager
        )

    def process_message_stream(self, user_input):
        memory_result = self.memory_commands.execute(user_input)

        if memory_result is not None:
            yield memory_result
            return

        user_message = {
            "role": "user",
            "content": user_input,
        }

        self.messages.append(user_message)

        try:
            retrieval_context = self.build_retrieval_context(user_input)

            request_messages = self._build_request_messages(
                retrieval_context
            )

            working_messages = list(request_messages)

            tools = self.tool_engine.get_tool_definitions()

            full_response = ""
            total_tool_calls = 0
            completed = False

            for round_number in range(self.MAX_TOOL_ROUNDS):
                assistant_content = ""

                for chunk in self.ollama.generate_response_stream_with_tools(
                    working_messages,
                    tools,
                ):
                    assistant_content += chunk
                    full_response += chunk
                    yield chunk

                tool_calls = self.ollama.last_tool_calls

                if not tool_calls:
                    completed = True
                    break

                working_messages.append({
                    "role": "assistant",
                    "content": assistant_content,
                    "tool_calls": tool_calls,
                })

                for tool_call in tool_calls:
                    total_tool_calls += 1

                    if total_tool_calls > self.MAX_TOOL_CALLS_PER_TURN:
                        full_response += (
                            "I've reached the tool-call limit "
                            "for this request."
                        )
                        yield (
                            "I've reached the tool-call limit "
                            "for this request."
                        )
                        completed = True
                        break

                    function = (
                        tool_call.get("function", {})
                        if isinstance(tool_call, dict)
                        else {}
                    )

                    tool_name = function.get("name")

                    try:
                        arguments = self._parse_tool_arguments(
                            function.get("arguments", {})
                        )

                        result = self.tool_engine.execute_tool(
                            tool_name,
                            arguments,
                        )

                    except (TypeError, ValueError) as error:
                        result = json.dumps({"error": str(error)})

                    except Exception:
                        logger.exception(
                            "Unexpected error preparing tool call."
                        )

                        result = json.dumps({
                            "error": "The requested tool could not be executed."
                        })

                    logger.info("Executed JARVIS tool: %s", tool_name)

                    working_messages.append({
                        "role": "tool",
                        "content": result,
                    })

                if completed:
                    break

            if not completed:
                logger.warning("Maximum streaming tool rounds reached.")

                limit_message = (
                    "I couldn't complete that request within "
                    "the permitted tool-call rounds."
                )

                full_response += limit_message
                yield limit_message

            assistant_message = {
                "role": "assistant",
                "content": full_response,
            }

            self.messages.append(assistant_message)

            self._archive_completed_turn(
                user_input,
                full_response,
            )

        except BaseException:
            self._remove_message(user_message)
            raise
