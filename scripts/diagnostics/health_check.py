
import urllib.request
import json

print("\n================================")
print("       JARVIS HEALTH CHECK")
print("================================\n")


# 1. Check Ollama API
print("[1] Checking Ollama API...")

try:
    with urllib.request.urlopen(
        "http://localhost:11434/api/tags",
        timeout=5
    ) as response:
        data = json.loads(response.read().decode("utf-8"))

    models = [
        item["name"]
        for item in data.get("models", [])
    ]

    print("PASS: Ollama API is online")
    print("Available models:", models)

except Exception as error:
    print("FAIL:", error)


# 2. Check SQLite
print("\n[2] Checking persistent memory...")

try:
    from memory.memory_manager import MemoryManager

    memory = MemoryManager()

    print("PASS: Database initialized")
    print("Database:", memory.database_path.resolve())
    print("Stored records:", memory.get_all_memories())

except Exception as error:
    print("FAIL:", error)


# 3. Check JarvisAgent
print("\n[3] Checking agent initialization...")

try:
    from core.agent import JarvisAgent

    jarvis = JarvisAgent()

    print("PASS: JarvisAgent initialized")

except Exception as error:
    print("FAIL:", error)
    jarvis = None


# 4. Check deterministic memory routing
print("\n[4] Checking memory commands...")

if jarvis is not None:

    try:
        result = jarvis.process_message("memories")

        print("Memory command output:")
        print(result)

    except Exception as error:
        print("FAIL:", error)


print("\n================================")
print("       CHECK COMPLETE")
print("================================")
