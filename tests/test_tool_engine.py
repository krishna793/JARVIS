
import json

import pytest

from core.tool_engine import ToolEngine


@pytest.fixture
def engine():
    return ToolEngine()


@pytest.fixture
def temp_directory(tmp_path):
    return tmp_path


def execute(engine, name, arguments=None):
    return json.loads(engine.execute_tool(name, arguments))


# --------------------------------------------------
# Tool registration
# --------------------------------------------------

def test_default_tools_are_registered(engine):
    assert "get_current_time" in engine.tools
    assert "get_system_info" in engine.tools
    assert "list_directory" in engine.tools
    assert "read_text_file" in engine.tools


def test_tool_definitions_follow_ollama_format(engine):
    definitions = engine.get_tool_definitions()

    assert len(definitions) == 4

    for definition in definitions:
        assert definition["type"] == "function"
        assert "name" in definition["function"]
        assert "parameters" in definition["function"]


def test_duplicate_tool_registration_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.register_tool(
            name="get_current_time",
            description="Duplicate",
            parameters={},
            handler=lambda: {},
        )


# --------------------------------------------------
# Argument validation
# --------------------------------------------------

def test_unknown_tool_returns_error(engine):
    result = execute(engine, "unknown_tool")

    assert "error" in result


def test_missing_required_argument_returns_error(engine):
    result = execute(engine, "list_directory", {})

    assert "error" in result
    assert "Missing required argument" in result["error"]


def test_unexpected_argument_returns_error(engine):
    result = execute(
        engine,
        "list_directory",
        {
            "path": ".",
            "unexpected": True,
        },
    )

    assert "error" in result
    assert "Unexpected arguments" in result["error"]


def test_invalid_argument_type_returns_error(engine):
    result = execute(
        engine,
        "list_directory",
        {"path": 123},
    )

    assert "error" in result


# --------------------------------------------------
# Directory listing
# --------------------------------------------------

def test_list_directory_returns_files_and_folders(
    engine,
    temp_directory,
):
    (temp_directory / "example.txt").write_text("Hello")
    (temp_directory / "example_folder").mkdir()

    result = execute(
        engine,
        "list_directory",
        {"path": str(temp_directory)},
    )

    assert "error" not in result

    names = {
        entry["name"]
        for entry in result["entries"]
    }

    assert "example.txt" in names
    assert "example_folder" in names


def test_list_directory_returns_file_metadata(
    engine,
    temp_directory,
):
    file_path = temp_directory / "example.txt"
    file_path.write_text("Hello")

    result = execute(
        engine,
        "list_directory",
        {"path": str(temp_directory)},
    )

    entry = next(
        item for item in result["entries"]
        if item["name"] == "example.txt"
    )

    assert entry["type"] == "file"
    assert entry["size_bytes"] == 5


def test_list_directory_rejects_missing_path(engine):
    result = execute(
        engine,
        "list_directory",
        {"path": "Z:\\this_path_should_not_exist_jarvis"},
    )

    assert "error" in result


def test_list_directory_rejects_file_path(
    engine,
    temp_directory,
):
    file_path = temp_directory / "example.txt"
    file_path.write_text("Hello")

    result = execute(
        engine,
        "list_directory",
        {"path": str(file_path)},
    )

    assert "error" in result
    assert "not a directory" in result["error"]


def test_list_directory_enforces_entry_limit(
    engine,
    temp_directory,
):
    for index in range(
        ToolEngine.MAX_DIRECTORY_ENTRIES + 5
    ):
        (temp_directory / f"file_{index}.txt").write_text("test")

    result = execute(
        engine,
        "list_directory",
        {"path": str(temp_directory)},
    )

    assert "error" not in result
    assert result["entry_count"] == ToolEngine.MAX_DIRECTORY_ENTRIES
    assert result["truncated"] is True


# --------------------------------------------------
# Text file reading
# --------------------------------------------------

def test_read_text_file_returns_content(
    engine,
    temp_directory,
):
    file_path = temp_directory / "example.txt"
    file_path.write_text("Hello JARVIS!", encoding="utf-8")

    result = execute(
        engine,
        "read_text_file",
        {"path": str(file_path)},
    )

    assert "error" not in result
    assert result["content"] == "Hello JARVIS!"


def test_read_text_file_supports_utf8(
    engine,
    temp_directory,
):
    expected = "Hello, JARVIS! नमस्ते"

    file_path = temp_directory / "unicode.txt"
    file_path.write_text(expected, encoding="utf-8")

    result = execute(
        engine,
        "read_text_file",
        {"path": str(file_path)},
    )

    assert result["content"] == expected


def test_read_text_file_rejects_missing_file(engine):
    result = execute(
        engine,
        "read_text_file",
        {"path": "Z:\\missing_file_jarvis.txt"},
    )

    assert "error" in result


def test_read_text_file_rejects_directory(
    engine,
    temp_directory,
):
    result = execute(
        engine,
        "read_text_file",
        {"path": str(temp_directory)},
    )

    assert "error" in result
    assert "not a file" in result["error"]


def test_read_text_file_rejects_binary_file(
    engine,
    temp_directory,
):
    file_path = temp_directory / "binary.bin"
    file_path.write_bytes(b"\x00\x01\x02\x03")

    result = execute(
        engine,
        "read_text_file",
        {"path": str(file_path)},
    )

    assert "error" in result
    assert "binary" in result["error"]


def test_read_text_file_rejects_invalid_utf8(
    engine,
    temp_directory,
):
    file_path = temp_directory / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    result = execute(
        engine,
        "read_text_file",
        {"path": str(file_path)},
    )

    assert "error" in result
    assert "UTF-8" in result["error"]


def test_read_text_file_rejects_large_file(
    engine,
    temp_directory,
):
    file_path = temp_directory / "large.txt"

    file_path.write_bytes(
        b"A" * (ToolEngine.MAX_TEXT_FILE_SIZE + 1)
    )

    result = execute(
        engine,
        "read_text_file",
        {"path": str(file_path)},
    )

    assert "error" in result
    assert "1 MB" in result["error"]


# --------------------------------------------------
# Existing tool regression tests
# --------------------------------------------------

def test_current_time_returns_expected_fields(engine):
    result = execute(engine, "get_current_time")

    assert "local_datetime" in result
    assert "timezone" in result
    assert "utc_datetime" in result


def test_system_info_returns_expected_fields(engine):
    result = execute(engine, "get_system_info")

    assert "operating_system" in result
    assert "logical_cpu_count" in result
    assert "total_ram_gb" in result
