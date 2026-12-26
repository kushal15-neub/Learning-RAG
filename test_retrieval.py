from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

VECTOR_STORE_DIR = "db/chroma_db"

# Load the same embedding model used during ingestion
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# Connect to the existing ChromaDB
vectorstore = Chroma(
    persist_directory=VECTOR_STORE_DIR,
    embedding_function=embedding_model,
)

print("RAG Retrieval System Ready!")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    # Retrieve the 3 most relevant chunks
    results = vectorstore.similarity_search(
        query,
        k=3,
    )

    print("\n--- Retrieved Results ---")

    for i, doc in enumerate(results, 1):

        print(f"\nResult {i}")
        print("Source:", doc.metadata.get("source", "Unknown"))
        print("Content:", doc.page_content[:700])
        print("-" * 60)
