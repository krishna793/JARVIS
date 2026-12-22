
import json
import logging
import platform
from datetime import datetime, timezone

import psutil


logger = logging.getLogger(__name__)


class ToolEngine:

    def __init__(self):
        self.tools = {}

        self.register_tool(
            name="get_current_time",
            description="Get the computer's current local date, time, and timezone.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=self.get_current_time,
        )

        self.register_tool(
            name="get_system_info",
            description="Get basic information about the computer's operating system, CPU, and memory.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=self.get_system_info,
        )

    def register_tool(self, name, description, parameters, handler):
        """Register an explicitly approved tool."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string.")

        if name in self.tools:
            raise ValueError(f"Tool '{name}' is already registered.")

        if not callable(handler):
            raise TypeError("Tool handler must be callable.")

        if not isinstance(parameters, dict):
            raise TypeError("Tool parameters must be a dictionary.")

        self.tools[name] = {
            "description": description,
            "parameters": parameters,
            "handler": handler,
        }

    def get_tool_definitions(self):
        """Return registered tools in Ollama's function-tool format."""

        definitions = []

        for name, tool in self.tools.items():
            definitions.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            })

        return definitions

    def _validate_arguments(self, name, arguments):
        """Validate tool arguments against the registered parameter schema."""

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        schema = self.tools[name]["parameters"]

        properties = schema.get("properties", {})
        required = schema.get("required", [])
        allow_extra = schema.get("additionalProperties", True)

        for required_name in required:
            if required_name not in arguments:
                raise ValueError(
                    f"Missing required argument: {required_name}"
                )

        if not allow_extra:
            unexpected = set(arguments) - set(properties)

            if unexpected:
                raise ValueError(
                    "Unexpected arguments: "
                    + ", ".join(sorted(unexpected))
                )

        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "object": dict,
            "array": list,
        }

        for argument_name, value in arguments.items():
            if argument_name not in properties:
                continue

            expected_type = properties[argument_name].get("type")
            python_type = type_map.get(expected_type)

            if python_type is None:
                raise ValueError(
                    f"Unsupported schema type for '{argument_name}'."
                )

            if expected_type == "integer":
                valid = isinstance(value, int) and not isinstance(value, bool)
            elif expected_type == "number":
                valid = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
            else:
                valid = isinstance(value, python_type)

            if not valid:
                raise ValueError(
                    f"Argument '{argument_name}' must be "
                    f"of type {expected_type}."
                )

    def execute_tool(self, name, arguments=None):
        """Execute a registered tool and return a JSON result string."""

        if name not in self.tools:
            return json.dumps({
                "error": f"Unknown tool: {name}"
            })

        if arguments is None:
            arguments = {}

        try:
            self._validate_arguments(name, arguments)

            handler = self.tools[name]["handler"]
            result = handler(**arguments)

            return json.dumps(
                result,
                ensure_ascii=False,
                default=str,
            )

        except (ValueError, TypeError) as error:
            return json.dumps({
                "error": str(error)
            })

        except Exception:
            logger.exception("Tool execution failed: %s", name)

            return json.dumps({
                "error": f"Tool '{name}' failed during execution."
            })

    @staticmethod
    def get_current_time():
        """Return the computer's current local time."""

        now = datetime.now().astimezone()

        return {
            "local_datetime": now.isoformat(),
            "timezone": now.tzname(),
            "utc_datetime": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def get_system_info():
        """Return basic read-only computer information."""

        memory = psutil.virtual_memory()

        return {
            "operating_system": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "total_ram_gb": round(memory.total / (1024 ** 3), 2),
            "available_ram_gb": round(memory.available / (1024 ** 3), 2),
            "ram_usage_percent": memory.percent,
        }
