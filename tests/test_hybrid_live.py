from services.embedding_service import EmbeddingService
from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever
from memory.semantic_conversation_retriever import SemanticConversationRetriever
from memory.hybrid_conversation_retriever import HybridConversationRetriever


memory = MemoryManager()
embedding = EmbeddingService()

lexical = ConversationRetriever(memory)
semantic = SemanticConversationRetriever(memory, embedding)

hybrid = HybridConversationRetriever(lexical, semantic)

queries = [
    "What have I learned about Python?",
    "Explain how JARVIS stores memories.",
    "What did we discuss about GPU performance?",
    "Tell me about my Java programming questions."
]

for query in queries:

    print("\n" + "=" * 70)
    print("QUERY:", query)

    results = hybrid.retrieve(query, limit=5)

    if not results:
        print("No results found.")
        continue

    for index, result in enumerate(results, start=1):

        print(f"\nRank: {index}")
        print("RRF:", round(result["rrf_score"], 5))
        print("Lexical rank:", result["lexical_rank"])
        print("Semantic rank:", result["semantic_rank"])
        print("User:", result["user_content"][:150])
        print("Assistant:", result["assistant_content"][:150])