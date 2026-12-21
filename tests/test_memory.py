from memory.memory_manager import MemoryManager

memory = MemoryManager()

memory.save_memory("programming_language", "Java")
memory.save_memory("current_learning", "Python")

print("First memory:")
print(memory.get_memory("programming_language"))

print("\nAll memories:")
print(memory.get_all_memories())

memory.save_memory("programming_language", "Python")

print("\nUpdated memory:")
print(memory.get_memory("programming_language"))
from memory.memory_manager import MemoryManager

memory = MemoryManager()

memory.save_memory(
    "current_learning",
    "Python"
)

memory.save_memory(
    "project",
    "JARVIS"
)

print(memory.get_all_memories())