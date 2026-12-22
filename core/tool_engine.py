
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import psutil


logger = logging.getLogger(__name__)


class ToolEngine:

    MAX_DIRECTORY_ENTRIES = 100
    MAX_TEXT_FILE_SIZE = 1024 * 1024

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

        self.register_tool(
            name="list_directory",
            description="List files and subdirectories at any filesystem path accessible to the current user. Includes hidden entries. Returns at most 100 entries.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative directory path.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.list_directory,
        )

        self.register_tool(
            name="read_text_file",
            description="Read a UTF-8 text file at any filesystem path accessible to the current user. Maximum file size is 1 MB.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to a text file.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.read_text_file,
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

        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for name, tool in self.tools.items()
        ]

    def _validate_arguments(self, name, arguments):
        """Validate tool arguments against the registered parameter schema."""

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        schema = self.tools[name]["parameters"]
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for required_name in required:
            if required_name not in arguments:
                raise ValueError(
                    f"Missing required argument: {required_name}"
                )

        if not schema.get("additionalProperties", True):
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
            return json.dumps({"error": f"Unknown tool: {name}"})

        if arguments is None:
            arguments = {}

        try:
            self._validate_arguments(name, arguments)
            result = self.tools[name]["handler"](**arguments)

            return json.dumps(
                result,
                ensure_ascii=False,
                default=str,
            )

        except (ValueError, TypeError) as error:
            return json.dumps({"error": str(error)})

        except Exception:
            logger.exception("Tool execution failed: %s", name)
            return json.dumps({
                "error": f"Tool '{name}' failed during execution."
            })

    @staticmethod
    def list_directory(path):
        """List up to 100 entries in any accessible directory."""

        if not isinstance(path, str) or not path.strip():
            raise ValueError("Directory path must be a non-empty string.")

        directory = Path(path).expanduser()

        if not directory.exists():
            raise ValueError(f"Path does not exist: {path}")

        if not directory.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        entries = []
        truncated = False

        try:
            for entry in directory.iterdir():
                if len(entries) >= ToolEngine.MAX_DIRECTORY_ENTRIES:
                    truncated = True
                    break

                try:
                    is_directory = entry.is_dir()
                    is_file = entry.is_file()
                    stat = entry.stat()

                    entries.append({
                        "name": entry.name,
                        "path": str(entry),
                        "type": (
                            "directory" if is_directory
                            else "file" if is_file
                            else "other"
                        ),
                        "size_bytes": stat.st_size if is_file else None,
                        "modified": datetime.fromtimestamp(
                            stat.st_mtime
                        ).astimezone().isoformat(),
                    })

                except OSError:
                    entries.append({
                        "name": entry.name,
                        "path": str(entry),
                        "type": "unavailable",
                    })

        except OSError as error:
            raise ValueError(
                f"Cannot access directory '{path}': {error}"
            ) from error

        return {
            "directory": str(directory),
            "entries": entries,
            "entry_count": len(entries),
            "truncated": truncated,
        }

    @staticmethod
    def read_text_file(path):
        """Read a UTF-8 text file up to 1 MB."""

        if not isinstance(path, str) or not path.strip():
            raise ValueError("File path must be a non-empty string.")

        file_path = Path(path).expanduser()

        if not file_path.exists():
            raise ValueError(f"File does not exist: {path}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        try:
            if file_path.stat().st_size > ToolEngine.MAX_TEXT_FILE_SIZE:
                raise ValueError("File exceeds the 1 MB reading limit.")

            with file_path.open("rb") as file:
                content = file.read(ToolEngine.MAX_TEXT_FILE_SIZE + 1)

            if len(content) > ToolEngine.MAX_TEXT_FILE_SIZE:
                raise ValueError("File exceeds the 1 MB reading limit.")

            if b"\x00" in content:
                raise ValueError("File appears to be binary.")

            try:
                decoded_content = content.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError(
                    "File is not valid UTF-8 text."
                ) from error

            return {
                "file": str(file_path),
                "size_bytes": len(content),
                "content": decoded_content,
            }

        except OSError as error:
            raise ValueError(
                f"Cannot read file '{path}': {error}"
            ) from error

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
