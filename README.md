# J.A.R.V.I.S — Personal AI Companion

**JARVIS (Just A Rather Very Intelligent System)** is a locally operated personal AI companion built with Python and Ollama. It combines conversational AI with persistent memory, semantic conversation retrieval, project knowledge management, context management and runtime performance monitoring.

The project follows a modular architecture, prioritising local inference, persistent data storage, extensibility and privacy.

JARVIS is an actively developed project, with ongoing work focused on improving its intelligence, retrieval capabilities, performance and user experience.

---

## Features

### 1. Local LLM Integration

- Integrates with Ollama's local API.
- Uses `qwen3.5:4b` for conversational inference.
- Supports standard and streaming responses.
- Maintains conversation context across turns.
- Processes model responses through a modular service layer.

### 2. Persistent Memory

- Stores personal memories in SQLite.
- Supports saving, retrieving and deleting memories.
- Includes deterministic memory commands.
- Archives conversations for later retrieval.
- Maintains persistent information across application sessions.

### 3. Intelligent Conversation Retrieval

- Generates embeddings using `embeddinggemma:latest`.
- Stores conversation embeddings in SQLite.
- Supports keyword-based and semantic retrieval.
- Combines retrieval methods through hybrid retrieval.
- Uses a locally stored cross-encoder to rerank retrieved conversation candidates.
- Falls back to hybrid ranking if cross-encoder reranking fails.

### 4. Project Knowledge Management

- Stores structured facts about the JARVIS implementation.
- Maintains source information and verification status.
- Retrieves verified project facts separately from historical conversations and personal memories.
- Helps JARVIS distinguish established project information from conversational context.

### 5. Runtime Performance Monitoring

- Measures time to first token.
- Tracks total streaming time, prompt processing and generation time.
- Records token counts and generation speed.
- Monitors system hardware utilisation.
- Stores runtime observations separately from implementation knowledge.

### 6. Context Management

- Maintains recent conversation history.
- Retrieves relevant information from multiple knowledge sources.
- Applies a context-token budget before sending requests to the LLM.
- Helps manage the amount of information supplied to the conversational model.

---

## Architecture

JARVIS is organised into modular components, separating agent orchestration, model communication, memory management, retrieval, monitoring and benchmarking.

```text
JARVIS/
│
├── main.py
│   └── Command-line interface
│
├── core/
│   ├── agent.py
│   └── personality.py
│
├── services/
│   ├── ollama_service.py
│   ├── embedding_service.py
│   ├── performance_tracker.py
│   ├── hardware_monitor.py
│   ├── hardware_sampler.py
│   ├── conversation_indexer.py
│   ├── runtime_analytics.py
│   ├── vector_similarity.py
│   └── context_budget.py
│
├── memory/
│   ├── memory_manager.py
│   ├── memory_commands.py
│   ├── retriever.py
│   ├── conversation_retriever.py
│   ├── semantic_conversation_retriever.py
│   ├── hybrid_conversation_retriever.py
│   ├── cross_encoder_reranker.py
│   ├── project_knowledge_manager.py
│   ├── project_knowledge_retriever.py
│   └── runtime_observation_manager.py
│
├── config/
│   └── settings.py
│
├── benchmarks/
│   ├── experiments/
│   ├── performance/
│   ├── retrieval/
│   └── results/
│
├── scripts/
│   ├── diagnostics/
│   ├── backfill_embeddings.py
│   ├── diagnose_retrieval.py
│   ├── manage_project_knowledge.py
│   └── seed_project_knowledge.py
│
├── tests/
│
├── utils/
│   └── logger.py
│
├── data/          # Local SQLite database
├── models/        # Locally downloaded model files
├── logs/          # Runtime logs
│
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core application |
| Ollama | Local LLM and embedding inference |
| Qwen 3.5 4B | Conversational model |
| EmbeddingGemma | Text embeddings |
| SQLite | Persistent storage |
| PyTorch | Cross-encoder inference |
| Hugging Face Transformers | Cross-encoder model loading |
| psutil | System monitoring |
| Matplotlib | Benchmark visualisation |
| pytest | Automated testing |

---

## Requirements

Before installing JARVIS, ensure you have:

- Windows 10/11 or a compatible operating system.
- Python 3.12.
- Git.
- Ollama installed and running.
- Sufficient RAM and GPU resources for the selected local models.

An NVIDIA GPU is recommended for accelerated cross-encoder inference, but CPU execution is supported.

---

## Installation

### 1. Clone the Repository

```powershell
git clone <YOUR_REPOSITORY_URL>
cd JARVIS
```

Replace `<YOUR_REPOSITORY_URL>` with the actual GitHub repository URL.

### 2. Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks environment activation, use the virtual environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe
```

### 3. Install Dependencies

For the main application and development tools:

```powershell
python -m pip install -r requirements-dev.txt
```

Alternatively, install only the main application dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure PyTorch and GPU Acceleration

JARVIS uses PyTorch for cross-encoder inference.

For NVIDIA GPU acceleration, install a PyTorch build compatible with your CUDA environment.

Use the official PyTorch installation selector to obtain the appropriate installation command:

https://pytorch.org/get-started/locally/

If GPU acceleration is unavailable, the cross-encoder can run using CPU inference.

Verify GPU availability with:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### 5. Install and Configure Ollama

Install Ollama:

https://ollama.com/

Download the conversational and embedding models:

```powershell
ollama pull qwen3.5:4b
ollama pull embeddinggemma:latest
```

Ensure the Ollama server is running before starting JARVIS.

The application communicates with Ollama through its local API.

### 6. Configure the Cross-Encoder

JARVIS uses the following cross-encoder model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The model is loaded locally from:

```text
models/cross-encoder-ms-marco-MiniLM-L-6-v2/
```

Download the model using the Hugging Face CLI:

```powershell
hf download cross-encoder/ms-marco-MiniLM-L-6-v2 --local-dir models/cross-encoder-ms-marco-MiniLM-L-6-v2
```

If the `hf` command is unavailable, install or update Hugging Face Hub:

```powershell
python -m pip install -U huggingface_hub
```

The model is loaded lazily when reranking is first required.

JARVIS uses local model loading with `local_files_only=True`. If the model cannot be loaded or scoring fails, the system falls back to hybrid retrieval.

**Note:** Downloaded model weights are excluded from Git and must be obtained separately.

---

## Running JARVIS

Navigate to the project root and run:

```powershell
python main.py
```

The application starts an interactive terminal session.

Type the following commands to exit:

```text
exit
quit
```

---

## Memory Commands

JARVIS supports deterministic commands for managing persistent memories.

| Command | Purpose |
|---|---|
| `memories` | View stored memories |
| `remember: key = value` | Save or update a memory |
| `recall: key` | Retrieve a memory |
| `forget: key` | Delete a memory |

Memories and archived conversations are stored locally in SQLite.

---

## Testing

JARVIS uses pytest for automated testing.

Run the complete test suite:

```powershell
python -m pytest -q
```

The current development environment has previously achieved:

**210 passed, 10 subtests passed.**

Test results may vary as the project develops and new functionality is introduced.

---

## Benchmarks and Experiments

The `benchmarks/` directory contains scripts and experimental results used to evaluate JARVIS.

It is organised into:

- `experiments/` — Experimental implementations and investigations.
- `performance/` — Performance measurement and visualisation.
- `retrieval/` — Retrieval-related benchmarks.
- `results/` — Stored benchmark outputs and experimental data.

These resources help evaluate system performance and guide future optimisation.

---

## Local Data and Privacy

JARVIS is designed around local inference and local persistent storage.

Its core operation uses:

- A locally running Ollama instance.
- SQLite for persistent memories and conversation data.
- Locally stored embedding and cross-encoder models.

The following runtime resources are intentionally excluded from source control:

- Python virtual environments.
- Local databases and runtime logs.
- Downloaded model weights.
- Environment files and secrets.
- Temporary files, backups and generated artifacts.

Do not commit personal conversations, private database contents, API credentials or other sensitive information.

Local execution does not automatically guarantee that every future integration will remain offline. Any external services introduced later should be documented separately.

---

## Development Roadmap

JARVIS is under active development. Planned areas of work include:

### Intelligence and Agent Architecture

- [ ] Improve agent reasoning and task orchestration.
- [ ] Expand memory retrieval and contextual understanding.
- [ ] Improve context selection and management.
- [ ] Develop more advanced task execution capabilities.

### Memory and Retrieval

- [ ] Improve semantic retrieval accuracy.
- [ ] Optimise hybrid retrieval and reranking.
- [ ] Expand long-term memory management.
- [ ] Improve memory organisation and consolidation.

### Performance and Monitoring

- [ ] Optimise LLM response latency.
- [ ] Expand runtime analytics and benchmarking.
- [ ] Improve hardware monitoring integration.
- [ ] Investigate resource-aware model management.

### User Interfaces and Platform Support

- [ ] Develop a desktop interface.
- [ ] Develop an Android companion application.
- [ ] Explore communication between desktop and mobile components.

### Engineering and Reliability

- [ ] Improve configuration management.
- [ ] Expand automated testing.
- [ ] Improve installation and setup experience.
- [ ] Strengthen documentation and developer workflows.

The roadmap represents planned development goals and may evolve as the project progresses.

---

## Project Status

JARVIS is an actively developed personal AI companion.

Its current implementation includes local conversational inference, persistent memory, semantic conversation retrieval, project knowledge management, runtime telemetry, hardware monitoring and context-budget management.

The project is being developed incrementally, with an emphasis on modular architecture, measurable performance, reliability and extensibility.

---

## License

No license has been added yet.

Until a license is selected and included in the repository, the project remains under the default copyright protections. Reuse, modification and redistribution are not automatically permitted.

---

**J.A.R.V.I.S — An evolving personal AI companion.**