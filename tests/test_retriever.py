
from memory.memory_manager import MemoryManager
from memory.retriever import MemoryRetriever


memory = MemoryManager()

retriever = MemoryRetriever(memory)

query = "What programming language am I currently learning?"

results = retriever.retrieve(query)

print("\nQUERY:", query)
print("\nRETRIEVED MEMORIES:")

for key, value, score in results:
    print(f"{key}: {value} | Score: {score}")
