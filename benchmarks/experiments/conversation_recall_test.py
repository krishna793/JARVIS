
import tempfile
from pathlib import Path

from core.agent import JarvisAgent
from core.personality import SYSTEM_PROMPT
from memory.memory_manager import MemoryManager
from memory.memory_commands import MemoryCommands
from memory.retriever import MemoryRetriever
from memory.conversation_retriever import ConversationRetriever
from services.ollama_service import OllamaService


def main():

    with tempfile.TemporaryDirectory() as temp_directory:

        # 1. Create an isolated SQLite database.
        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = (
            Path(temp_directory) / "recall_test.db"
        )
        memory.initialize_database()

        # 2. Simulate an older conversation.
        old_conversation_id = memory.create_conversation(
            "Python Decorator Experiment"
        )

        memory.save_conversation_turn(
            old_conversation_id,
            "What are Python decorators?",
            "Decorators wrap functions to extend their behavior "
            "without modifying the original function directly."
        )

        print("\n========== ARCHIVED CONVERSATION ==========")
        print("Saved an earlier discussion about Python decorators.")

        # 3. Initialize a real agent using the temporary database.
        agent = JarvisAgent.__new__(JarvisAgent)

        agent.memory = memory
        agent.memory_commands = MemoryCommands(memory)
        agent.memory_retriever = MemoryRetriever(memory)
        agent.conversation_retriever = ConversationRetriever(memory)
        agent.ollama = OllamaService()

        # 4. Start a separate conversation.
        agent.conversation_id = memory.create_conversation(
            "Live Recall Test"
        )

        agent.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        # 5. Ask a question related to the older discussion.
        query = "What did we discuss about Python decorators?"

        print("\n========== RETRIEVAL RESULTS ==========")

        results = agent.conversation_retriever.retrieve(
            query,
            limit=3
        )

        for result in results:
            print("\nConversation:", result["title"])
            print("Role:", result["role"])
            print("Content:", result["content"])
            print("Score:", result["score"])

        if not results:
            print("No archived conversation was retrieved.")
            return

        # 6. Display the context that will be supplied to Qwen.
        print("\n========== CONTEXT SENT TO QWEN ==========")

        context = agent.build_retrieval_context(query)
        print(context)

        # 7. Perform real local inference.
        print("\n========== QWEN RESPONSE ==========")

        response = agent.process_message(query)

        if response is None:
            print("No response was generated.")
            return

        print(response)

        # 8. Verify that the new conversation was archived.
        archived = memory.get_conversation_messages(
            agent.conversation_id
        )

        print("\n========== NEW CONVERSATION ARCHIVE ==========")
        print(archived)

        print("\n========== EXPERIMENT FINISHED ==========")


if __name__ == "__main__":
    main()
