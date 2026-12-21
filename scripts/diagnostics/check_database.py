from memory.memory_manager import MemoryManager

memory = MemoryManager()

print("DATABASE LOCATION:")
print(memory.database_path.resolve())

print("\nALL STORED MEMORIES:")
print(memory.get_all_memories())

print("\nCURRENT LEARNING:")
print(memory.get_memory("current_learning"))