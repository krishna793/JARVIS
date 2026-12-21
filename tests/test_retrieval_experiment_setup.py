
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


# ==========================================================
# EXPERIMENT DATABASE
# ==========================================================

def create_experiment_memory():

    project_root = Path(__file__).resolve().parent

    database_path = (
        project_root
        / "data"
        / "retrieval_experiment_memory.db"
    )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Bypass the normal constructor.
    # This prevents access to production jarvis.db.
    memory = MemoryManager.__new__(MemoryManager)

    memory.database_path = database_path

    memory.initialize_database()

    # Reset only the isolated experimental database.
    with memory._database_connection() as connection:

        connection.execute(
            "DELETE FROM conversation_messages"
        )

        connection.execute(
            "DELETE FROM conversations"
        )

        connection.execute(
            "DELETE FROM memories"
        )

    return memory


# ==========================================================
# SEED SYNTHETIC ARCHIVED CONVERSATIONS
# ==========================================================

def seed_experiment_conversations(memory):

    # Important historical architectural decision.
    important_conversation = memory.create_conversation(
        "JARVIS Connectivity Architecture"
    )

    memory.save_conversation_turn(
        important_conversation,

        (
            "For JARVIS, the original connectivity requirement "
            "is completely offline operation, without depending "
            "on an internet connection."
        ),

        (
            "Understood. JARVIS must operate completely offline "
            "and must not depend on internet connectivity."
        )
    )

    # An unrelated archived exchange.
    unrelated_conversation = memory.create_conversation(
        "Software Module Organization"
    )

    memory.save_conversation_turn(
        unrelated_conversation,

        (
            "Explain how software modules should communicate "
            "through clearly defined interfaces."
        ),

        (
            "Modules should communicate through predictable "
            "interfaces with clear responsibilities."
        )
    )

    print("Synthetic archived conversations created.")

    return important_conversation


# ==========================================================
# VALIDATE RELEVANT RETRIEVAL
# ==========================================================

def validate_relevant_retrieval(retriever):

    query = (
        "What was the original connectivity requirement "
        "for JARVIS?"
    )

    print("\n========== RELEVANT RETRIEVAL TEST ==========")
    print(f"Query: {query}")

    results = retriever.retrieve_turns(
        query,
        limit=3
    )

    print(f"Results returned: {len(results)}")

    for result in results:

        print(f"\nConversation: {result['title']}")
        print(f"Score: {result['score']}")

        print(
            f"User asked: {result['user_content']}"
        )

        print(
            f"Assistant answered: "
            f"{result['assistant_content']}"
        )

    if len(results) != 1:
        raise AssertionError(
            "Expected exactly one relevant archived exchange."
        )

    expected_fact = "completely offline"

    combined_content = (
        results[0]["user_content"]
        + " "
        + results[0]["assistant_content"]
    ).lower()

    if expected_fact not in combined_content:
        raise AssertionError(
            "Retrieved exchange did not contain the expected fact."
        )

    print("\nPASS: Relevant archived information retrieved.")


# ==========================================================
# VALIDATE IRRELEVANT RETRIEVAL
# ==========================================================

def validate_irrelevant_retrieval(retriever):

    query = (
        "What database migration strategy did we choose?"
    )

    print("\n========== IRRELEVANT RETRIEVAL TEST ==========")
    print(f"Query: {query}")

    results = retriever.retrieve_turns(
        query,
        limit=3
    )

    print(f"Results returned: {len(results)}")

    if results:
        raise AssertionError(
            "Irrelevant archived information was returned."
        )

    print("PASS: No irrelevant archived exchange returned.")


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    memory = create_experiment_memory()

    seed_experiment_conversations(memory)

    retriever = ConversationRetriever(memory)

    validate_relevant_retrieval(retriever)

    validate_irrelevant_retrieval(retriever)

    print("\n==============================================")
    print("ALL RETRIEVAL SETUP CHECKS PASSED")
    print("==============================================")
