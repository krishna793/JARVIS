from services.embedding_service import EmbeddingService
from memory.memory_manager import MemoryManager
from services.conversation_indexer import ConversationIndexer

memory = MemoryManager()
embedding = EmbeddingService()

indexer = ConversationIndexer(memory, embedding)

print("\nINDEXING STATUS")
print(indexer.get_indexing_status())

print("\nARCHIVED CONVERSATIONS")
conversations = memory.get_conversations()
print("Total conversations:", len(conversations))

print("\nARCHIVED TURNS")
turns = memory.get_conversation_turns_for_embedding()
print("Total complete turns:", len(turns))