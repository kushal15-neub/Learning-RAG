import os
import shutil
import gc
import time

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(PROJECT_DIR, "docs")
VECTOR_STORE_DIR = os.path.join(PROJECT_DIR, "db", "chroma_db")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """Load a local Hugging Face embedding model."""

    print("Loading local Hugging Face embedding model...")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents(docs_path=DOCS_DIR):
    """Load all text files from the docs directory."""

    print(f"Loading documents from {docs_path}...")

    if not os.path.isdir(docs_path):
        raise FileNotFoundError(f"Documents directory does not exist: {docs_path}")

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8-sig"},
    )

    documents = loader.load()

    if not documents:
        raise FileNotFoundError(f"No .txt files found in {docs_path}")

    print(f"Successfully loaded {len(documents)} documents.")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i + 1}:")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Length: {len(doc.page_content)} characters")
        print(f"Preview: {doc.page_content[:150]}...")

    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=150):
    """Split documents into manageable overlapping chunks."""

    print("\nSplitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    print(f"Total chunks created: {len(chunks)}")

    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i + 1} ---")
        print(f"Source: {chunk.metadata.get('source', 'Unknown')}")
        print(f"Length: {len(chunk.page_content)}")
        print(f"Content: {chunk.page_content[:200]}...")

    return chunks


def close_vector_store(vectorstore):
    """Release ChromaDB resources."""

    if vectorstore is not None:
        try:
            vectorstore.delete_collection()
        except Exception:
            pass

        try:
            vectorstore._client.clear_system_cache()
        except Exception:
            pass

        del vectorstore

    gc.collect()


def remove_existing_database():
    """Safely remove an existing ChromaDB directory."""

    if not os.path.exists(VECTOR_STORE_DIR):
        return

    print("Removing existing empty database...")

    for attempt in range(5):
        try:
            shutil.rmtree(VECTOR_STORE_DIR)
            print("Old database removed successfully.")
            return

        except PermissionError:
            if attempt == 4:
                raise RuntimeError(
                    "Could not remove ChromaDB because a process "
                    "is still using chroma.sqlite3. Close other "
                    "Python processes, notebooks, or VS Code sessions "
                    "using this database, then try again."
                )

            print("Database is still locked. Retrying...")
            gc.collect()
            time.sleep(2)


def create_vector_store(chunks, persist_directory=VECTOR_STORE_DIR):
    """Generate local embeddings and save them in ChromaDB."""

    print("\nCreating local embeddings...")

    embedding_model = get_embedding_model()

    os.makedirs(persist_directory, exist_ok=True)

    print("\nStoring embeddings in ChromaDB...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )

    count = vectorstore._collection.count()

    print("\nVector database created successfully!")
    print(f"Stored chunks: {count}")
    print(f"Database location: {persist_directory}")

    return vectorstore


def main():
    """Execute the complete RAG ingestion pipeline."""

    print("=== RAG Document Ingestion Pipeline ===\n")

    os.makedirs(os.path.dirname(VECTOR_STORE_DIR), exist_ok=True)

    # Step 1: Load documents.
    documents = load_documents()

    # Step 2: Split documents.
    chunks = split_documents(documents)

    # Step 3: Load the embedding model once.
    embedding_model = get_embedding_model()

    # Step 4: Check whether an existing database is available.
    if os.path.exists(VECTOR_STORE_DIR):

        print("\nChecking existing ChromaDB...")

        vectorstore = Chroma(
            persist_directory=VECTOR_STORE_DIR,
            embedding_function=embedding_model,
        )

        count = vectorstore._collection.count()

        if count > 0:
            print(f"Existing vector store found: {count} chunks.")
            print("No need to re-process documents.")
            return vectorstore

        print("Existing database is empty.")
        print("Adding documents to the existing database...")

        # Add documents without deleting the database.
        vectorstore.add_documents(chunks)

    else:

        print("\nCreating a new ChromaDB database...")

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=VECTOR_STORE_DIR,
            collection_metadata={"hnsw:space": "cosine"},
        )

    # Step 5: Verify storage.
    final_count = vectorstore._collection.count()

    print("\n======================================")
    print(" INGESTION COMPLETED SUCCESSFULLY!")
    print("======================================")

    print(f"Total documents: {len(documents)}")
    print(f"Total chunks stored: {final_count}")
    print(f"Database location: {VECTOR_STORE_DIR}")

    return vectorstore


if __name__ == "__main__":
    main()


# documents = [
#    Document(
#        page_content="Google LLC is an American multinational corporation and technology company focusing on online advertising, search engine technology, cloud computing, computer software, quantum computing, e-commerce, consumer electronics, and artificial intelligence (AI).",
#        metadata={'source': 'docs/google.txt'}
#    ),
#    Document(
#        page_content="Microsoft Corporation is an American multinational corporation and technology conglomerate headquartered in Redmond, Washington.",
#        metadata={'source': 'docs/microsoft.txt'}
#    ),
#    Document(
#        page_content="Nvidia Corporation is an American technology company headquartered in Santa Clara, California.",
#        metadata={'source': 'docs/nvidia.txt'}
#    ),
#    Document(
#        page_content="Space Exploration Technologies Corp., commonly referred to as SpaceX, is an American space technology company headquartered at the Starbase development site in Starbase, Texas.",
#        metadata={'source': 'docs/spacex.txt'}
#    ),
#    Document(
#        page_content="Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas.",
#        metadata={'source': 'docs/tesla.txt'}
#    )
# ]
