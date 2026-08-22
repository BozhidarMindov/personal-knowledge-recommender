# Personal Knowledge Recommender

### A local app that indexes your personal files and recommends the most relevant notes, documents, and code for a query.

---

## Features

- Indexes local files into a persistent **ChromaDB** vector store
- Supports personal knowledge sources such as **markdown, PDFs, notes, and code**
- Parses rich documents with **Docling** and chunks content with **Chonkie**
- Embeds chunks and retrieves semantically relevant matches
- Uses **deterministic file-level reranking** instead of LLM-only recommendation logic
- Supports optional **query enhancement** before retrieval
- Supports optional **per-file recommendation explanations**
- Provides a local **Streamlit** interface for indexing and recommendation workflows

---

## Tech Stack

[![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-5A67D8?style=for-the-badge)](https://www.trychroma.com/)
[![Docling](https://img.shields.io/badge/Docling-0F766E?style=for-the-badge)](https://github.com/docling-project/docling)
[![Chonkie](https://img.shields.io/badge/Chonkie-1F2937?style=for-the-badge)](https://github.com/chonkie-ai/chonkie)
[![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/)
[![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)

- **Application Layer**: Streamlit
- **Document Parsing Layer**: Docling
- **Chunking Layer**: Chonkie
- **Storage Layer**: ChromaDB
- **Embedding Layer**: OpenAI embeddings
- **LLM Features**: query rewriting and recommendation explanation
- **Core Recommendation Logic**: deterministic Python retrieval and reranking
- **Runtime/Packaging**: Python 3.11 + uv
- **Quality Tooling**: Ruff + Pytest

OpenAI is currently used for embeddings and optional LLM-assisted features. The recommendation architecture is intentionally kept modular so that embedding and LLM providers can be replaced later.

---

## How It Works

1. The user uploads files or enters a local folder path for indexing.
2. Files are loaded and parsed, with rich document formats handled through Docling.
3. Parsed content is split into smaller chunks with Chonkie.
4. Each chunk is embedded and stored in ChromaDB with metadata such as source path, file name, file type, source kind, and chunk index.
5. At recommendation time, the user enters a query.
6. The app can optionally rewrite the query with an LLM to improve retrieval.
7. The query is embedded and used to retrieve relevant chunks from ChromaDB.
8. Retrieved chunks are grouped by source file.
9. Files are reranked using deterministic scoring logic.
10. The UI displays the top recommended files, their scores, and supporting evidence chunks.
11. If enabled, the app uses an LLM to generate a short explanation for each recommended file.

![how_it_works.png](assets/demo/how_it_works.png)

### Ranking Signals

The file-level reranker combines evidence from retrieved chunks instead of relying only on the top matching chunk or hardcoded file-type preferences.

The current scoring logic uses:
- semantic similarity of the strongest matching chunks
- evidence strength across retrieved chunks for the same file
- early chunk position as a light structural signal
- filesystem recency as a lightweight freshness signal

The final recommendation ranking remains deterministic for the same indexed data and query input.

---

## Quick Start

### Requirements

- Python 3.11
- `uv`
- An OpenAI API key for embeddings and optional LLM features

### Environment Variables (`.env`)

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=<your_api_key>
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_LLM_MODEL=gpt-5.4-nano
USE_PDF_VISION=false
OPENAI_VISION_MODEL=gpt-5.4-nano
OPENAI_BASE_URL=https://api.openai.com/v1
CHROMA_DB_DIR=./chroma_db
CHROMA_COLLECTION=personal_knowledge
DATA_DIR=./data
```

Only `OPENAI_API_KEY` is strictly required for the current implementation. The remaining values have sensible defaults and can be overridden when needed.

### Local Setup

1. Install dependencies:

   ```sh
   uv sync
   ```

2. Start the app:

   ```sh
   uv run streamlit run app.py
   ```

3. Open the local Streamlit URL shown in the terminal, usually:

   ```text
   http://localhost:8501
   ```

### Typical Usage

1. Open the `Upload files` tab to add individual files.
2. Or open the `Index folder` tab to index an existing local directory. You will have to provide the absolute path of the directory.
3. Go to the `Recommend` tab and enter a query.
4. Optionally enable:
   - `Enhance query`
   - `Include explanations`
5. Review the recommended files and inspect the evidence chunks under each result.

### Simple Evaluation

The project includes a small benchmark script for measuring recommendation quality on a small manually written query set.

1. Copy and adapt:

   ```text
   benchmarks/recommendation_benchmark.example.json
   ```

2. Fill it with realistic context-style queries and the relevant file names you expect for each query.

3. Run:

   ```sh
   uv run python -m src.evaluation.evaluate_recommendations benchmarks/recommendation_benchmark.example.json
   ```

To save a machine-readable result for later comparison:

```sh
uv run python -m src.evaluation.evaluate_recommendations benchmarks/recommendation_benchmark.example.json --top-k 5 --retrieval-top-k 15 --output evaluation_runs/run_01.json
```

The script reports:

- `Precision@k`: the fraction of the top `k` recommended files that are relevant
- `MRR`: how early the first relevant file appears in the ranked list; higher is better, with `1.0` meaning the first result is relevant
- `HitRate@k`: whether at least one relevant file appears in the top `k` results

Recommended evaluation workflow:

1. Create a small benchmark with around `5-15` realistic queries.
2. Use `1-3` clearly relevant files per query.
3. Run a baseline such as `--top-k 5 --retrieval-top-k 15`.
4. Optionally compare against a broader retrieval setting such as `--retrieval-top-k 30`.
5. Compare the saved JSON outputs in `evaluation_runs/`.

---

## Configuration

The main runtime settings are:

- `OPENAI_API_KEY`: API key used for embeddings and optional LLM features
- `OPENAI_EMBEDDING_MODEL`: embedding model used during indexing and retrieval
- `OPENAI_LLM_MODEL`: LLM used for query rewriting and recommendation explanations
- `OPENAI_BASE_URL`: base URL for OpenAI-compatible APIs
- `CHROMA_DB_DIR`: local ChromaDB persistence directory
- `CHROMA_COLLECTION`: ChromaDB collection name
- `DATA_DIR`: local directory for uploads and demo data
- `USE_PDF_VISION`: enables vision-assisted PDF handling when supported
- `OPENAI_VISION_MODEL`: model used for PDF vision workflows when enabled

---

## Project Structure

```text
src/
  config.py
  ingestion/
  recommendation/
  storage/
  ui/
app.py
tests/
  ingestion/
  recommendation/
  storage/
  ui/
```

- `src/ingestion/`: loading, parsing, and chunking source files
- `src/recommendation/`: retrieval, reranking, query rewriting, explanation, and recommendation orchestration
- `src/storage/`: Chroma-backed vector storage abstractions
- `src/ui/`: Streamlit tabs, dialogs, rendering, and file actions
- `app.py`: Streamlit entrypoint and top-level tab orchestration

---

## Demo

What the user sees after opening the app (on http://localhost:8501):

![home.png](assets/demo/home.png)

The user can go to the **Upload files** tab, pick some files and ingest them:

![uploading.png](assets/demo/uploading.png)

When the user clicks **Index**, they see a popup which tells them if the upload was successful.

![indexing.png](assets/demo/index_file.png)

In this example, the upload was skipped since the file has already been indexed.

Alternatively, a user can index a whole folder on their computer by going to the **Index folder** tab and pasting the absolute path of the desired folder. Example:

![index_folder.png](assets/demo/index_folder.png)

When a user wants to get recommendations, they have to go to the **Recommend** tab:

![recommend_tab.png](assets/demo/recommend_tab.png)

They can tweak the parameters, enter a query and get recommendations for useful files.

Example output:

![example_output_recommend_1.png](assets/demo/example_output_recommend_1.png)

![example_output_recommend_2.png](assets/demo/example_output_recommend_2.png)

We have 5 recommendations. The picture above shows that the top recommendations are relevant, and the LLM explanations help justify why they were selected.

---

## Future Improvements

- Add recommendation filters for file type, source kind, and recency
- Build a small evaluation benchmark with representative queries and expected relevant files
- Support more embedding and LLM providers through the existing abstraction layers
- Add proper index management so users can edit or delete already ingested files from the database
- Add better index management for deleting, refreshing, and selectively reindexing sources
- Add support for agentic workflows
- Add support for other embedding or LLM providers (other than **OpenAI**, which the app currently uses)
---

## Notes

- This is a local application intended to run on a single machine.
- Indexed files remain local, and ChromaDB persistence is stored locally.
- The current project setup is **uv-based**, not Docker-based.
- The app is best understood as a **semantic retrieval and recommendation hybrid** rather than a pure generative assistant or a keyword-only search tool.
- Recommendation ranking is intentionally **deterministic**. LLMs are used only for optional query rewriting and result explanation.
- `data/` is the folder that stores uploaded content
- `chroma_db/` stores local vector persistence.
- This project was completed as a final project for the **Recommender Systems course** in the **Big Data Technologies** master's program at **Sofia University**.
