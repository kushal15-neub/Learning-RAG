# Local RAG Document Search

A small, local retrieval-augmented generation (RAG) foundation built with LangChain, Hugging Face sentence embeddings, and ChromaDB. The project loads plain-text documents, splits them into searchable chunks, stores their embeddings locally, and lets you retrieve the most relevant passages for a question.

> **Current scope:** this project performs document retrieval and prints matching passages. It does not call a language model to generate an answer.

## Project Structure

```text
Learning RAG/
├── Docs/                    # Source .txt documents
├── db/
│   └── chroma_db/           # Generated local vector database
├── ingestion_pipeline.py    # Loads, chunks, embeds, and stores documents
├── test_retrieval.py        # Interactive similarity search
├── README.md
└── .gitignore
```

The ingestion script expects plain-text files in `Docs/` (for example, `Tesla.txt`). The database is created at `db/chroma_db/` next to the scripts.

## Requirements

- Python 3.10 or newer
- pip
- Internet access on the first run to download the Hugging Face embedding model

Python packages used by the scripts:

```text
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-chroma
sentence-transformers
```

## Setup

Open a terminal in the project directory and create a virtual environment:

```powershell
cd "D:\RAG\Learning RAG"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install langchain-community langchain-text-splitters langchain-huggingface langchain-chroma sentence-transformers
```

If PowerShell blocks activation, run the commands using the virtual environment's interpreter directly, such as `.\.venv\Scripts\python.exe -m pip install ...`.

## Add Documents

Place UTF-8 `.txt` files in the `Docs/` directory. The ingestion pipeline reads top-level `.txt` files from that directory. Keep each source document as a separate file so retrieved results retain a useful source path.

## Build the Vector Database

Run ingestion from the project directory:

```powershell
python ingestion_pipeline.py
```

The script loads documents, splits them into overlapping chunks (1,000 characters with 150 characters of overlap), generates normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` on the CPU, and stores the chunks in ChromaDB using cosine distance.

The first run downloads the embedding model if it is not already cached. Later runs reuse a non-empty database. If you add or change documents and want a fresh index, remove the generated `db/chroma_db/` directory while no other process is using it, then run ingestion again.

## Search the Documents

After ingestion completes, start the interactive retrieval script from the project directory:

```powershell
python test_retrieval.py
```

Enter a question or search phrase at the prompt. The script returns up to three matching chunks, shows each source, and prints up to 700 characters of each chunk. Enter `exit` to quit.

## Troubleshooting

- **No `.txt` files found:** check that files are in `Docs/`, have the `.txt` extension, and are not nested in a subdirectory.
- **Vector database does not exist or has no results:** run `python ingestion_pipeline.py` before starting retrieval.
- **Database is locked:** close other Python processes, notebooks, or IDE sessions that are using `db/chroma_db/`, then retry.
- **Model download or import errors:** confirm the virtual environment is active and that the packages above installed successfully. The embedding model may need to download on first use.

## Notes

- Documents and embeddings are stored locally in `db/chroma_db/`.
- The scripts use CPU embeddings for broad compatibility.
- `.env` is ignored by Git and is not required by the current ingestion or retrieval scripts.
- The retrieval script uses a relative database path, so run it from the project directory as shown above.
