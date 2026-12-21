class MemoryCommands:

    def __init__(self, memory_manager):
        self.memory = memory_manager

    def execute(self, user_input):

        command = user_input.strip()

        if command.startswith("remember:"):

            data = command[len("remember:"):].strip()

            if "=" not in data:
                return "Use: remember: key = value"

            key, value = data.split("=", 1)

            key = key.strip()
            value = value.strip()

            if not key or not value:
                return "Memory key and value cannot be empty."

            self.memory.save_memory(key, value)

            return f"I have saved the memory: {key} = {value}"

        if command.startswith("recall:"):

            key = command[len("recall:"):].strip()

            if not key:
                return "Please provide a memory key."

            value = self.memory.get_memory(key)

            if value is None:
                return "I couldn't find that memory."

            return f"{key}: {value}"

        if command == "memories":

            memories = self.memory.get_all_memories()

            if not memories:
                return "No memories are currently stored."

            return "\n".join(
                f"{key}: {value}"
                for key, value in memories
            )

        if command.startswith("forget:"):

            key = command[len("forget:"):].strip()

            if not key:
                return "Please provide a memory key."

            if not self.memory.memory_exists(key):
                return "That memory does not exist."

            self.memory.delete_memory(key)

            return f"I have deleted the memory: {key}"

        return None