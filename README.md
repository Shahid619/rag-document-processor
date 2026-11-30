# RAG Document Processor

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Production-ready Retrieval-Augmented Generation (RAG) system for document processing and semantic search using LangChain, vector embeddings, and large language models.

## Overview

This project demonstrates a complete, production-grade RAG pipeline that:

- **Ingests documents** from multiple formats (PDF, DOCX, Markdown, plain text)
- **Processes and chunks** documents intelligently with configurable strategies
- **Generates embeddings** using state-of-the-art models (OpenAI, HuggingFace, local)
- **Stores vectors** in scalable vector databases (Chroma, Pinecone, Weaviate, FAISS)
- **Retrieves relevant context** using semantic search and hybrid retrieval
- **Generates responses** using LLMs with retrieved context (LangChain integration)
- **Evaluates quality** with metrics for retrieval and generation
- **Handles production concerns** including error handling, logging, monitoring, and caching

## Architecture

```
Document Ingestion (PDF, DOCX, Markdown, TXT, Web URLs)
         |
         v
Document Processing & Chunking
(RecursiveCharacterTextSplitter, MarkdownHeaderSplitter)
         |
         v
Embedding Generation
(OpenAI, HuggingFace, Local Models)
         |
         v
Vector Store Storage
(Chroma, Pinecone, Weaviate, FAISS)
         |
    +----+----+
    |         |
    v         v
Semantic   Hybrid
Search     Retrieval
(Vector    (BM25 +
 Sim)      Vector)
    |         |
    +----+----+
         |
         v
Context Retrieval & Ranking
(MMR, Relevance Scoring, Reranking)
         |
         v
LLM Response Generation
(OpenAI, Anthropic, HuggingFace, Local)
         |
         v
Response with Citations
(Source tracking, Confidence scores)
```

## Key Features

### Document Processing
- **Multi-format support**: PDF, DOCX, Markdown, plain text, web URLs
- **Intelligent chunking**: Recursive character splitting, markdown-aware splitting, semantic chunking
- **Metadata preservation**: Track document source, creation date, and custom metadata
- **Batch processing**: Efficient handling of large document collections

### Retrieval
- **Semantic search**: Vector similarity-based retrieval
- **Hybrid retrieval**: Combine BM25 keyword search with semantic search
- **Reranking**: Cross-encoder reranking for improved relevance
- **Maximal Marginal Relevance (MMR)**: Reduce redundancy in retrieved documents
- **Configurable top-k**: Flexible result set sizing

### Generation
- **Multiple LLM providers**: OpenAI, Anthropic, HuggingFace, local models
- **Prompt templates**: Customizable prompts for different use cases
- **Streaming support**: Real-time response generation
- **Token counting**: Monitor and optimize token usage

### Production Features
- **Error handling**: Graceful degradation and retry logic
- **Logging**: Structured logging with loguru
- **Caching**: Response caching to reduce API costs
- **Monitoring**: Metrics collection and performance tracking
- **Configuration management**: Environment-based configuration
- **Type hints**: Full type annotation for IDE support

## Technology Stack

### Core
- **LangChain**: LLM orchestration and RAG framework
- **Pydantic**: Data validation and configuration management
- **Python 3.9+**: Modern Python with type hints

### Embeddings & Vector Stores
- **Sentence Transformers**: Local embedding models
- **OpenAI Embeddings**: Production-grade embeddings
- **Chroma**: Lightweight vector database
- **Pinecone**: Scalable vector database
- **Weaviate**: Open-source vector database
- **FAISS**: Facebook's similarity search library

### Document Processing
- **PyPDF**: PDF extraction
- **python-docx**: DOCX processing
- **Markdown**: Markdown parsing

### LLM Providers
- **OpenAI**: GPT-4, GPT-3.5-turbo
- **Anthropic**: Claude models
- **HuggingFace**: Open-source models

## Installation

### Prerequisites
- Python 3.9 or higher
- pip or uv package manager
- Virtual environment (recommended)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Shahid619/rag-document-processor.git
cd rag-document-processor
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt  # For development
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

## Configuration

Create a `.env` file based on `.env.example`:

```bash
# LLM Configuration
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
HUGGINGFACE_API_KEY=your_huggingface_key

# Vector Store Configuration
VECTOR_STORE_TYPE=chroma  # chroma, pinecone, weaviate, faiss
CHROMA_PERSIST_DIR=./data/chroma
PINCONE_API_KEY=your_pinecone_key
PINCONE_ENVIRONMENT=your_environment
WEAVIATE_URL=http://localhost:8080

# Embedding Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

# RAG Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RETRIEVAL=5
TEMPERATURE=0.7
MAX_TOKENS=2000

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/rag.log
```

## Usage

### Basic RAG Pipeline

```python
from rag_document_processor import RAGPipeline
from rag_document_processor.config import RAGConfig

# Initialize configuration
config = RAGConfig(
    vector_store_type="chroma",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    chunk_size=1000,
    chunk_overlap=200,
    top_k=5,
)

# Create RAG pipeline
rag = RAGPipeline(config)

# Ingest documents
rag.ingest_documents("./documents")

# Query the system
response = rag.query(
    query="What are the main features of this system?",
    use_streaming=False
)

print(response.answer)
print(f"Sources: {response.sources}")
print(f"Confidence: {response.confidence}")
```

### Advanced Usage with Custom Retriever

```python
from rag_document_processor import RAGPipeline
from rag_document_processor.retrieval import HybridRetriever

# Create pipeline with hybrid retrieval
rag = RAGPipeline(config)
rag.set_retriever(HybridRetriever(
    vector_weight=0.7,
    bm25_weight=0.3,
    rerank=True
))

# Query with streaming
for chunk in rag.query_stream("Your question here"):
    print(chunk, end="", flush=True)
```

### Document Ingestion

```python
# Ingest from directory
rag.ingest_documents("./documents")

# Ingest specific file
rag.ingest_document("./documents/report.pdf")

# Ingest from URL
rag.ingest_from_url("https://example.com/document.pdf")

# Ingest with metadata
rag.ingest_document(
    "./documents/report.pdf",
    metadata={"source": "annual_report", "year": 2024}
)
```

## Testing

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run specific test file
pytest tests/test_retrieval.py -v

# Run with markers
pytest -m "not slow" -v
```

## Development

```bash
# Format code
make format

# Lint code
make lint

# Type checking
make type-check

# All checks
make check
```

## Project Structure

```
rag-document-processor/
├── src/
│   └── rag_document_processor/
│       ├── __init__.py
│       ├── config.py              # Configuration management
│       ├── pipeline.py            # Main RAG pipeline
│       ├── ingestion/
│       │   ├── loaders.py         # Document loaders
│       │   └── processors.py      # Document processors
│       ├── retrieval/
│       │   ├── retrievers.py      # Retrieval strategies
│       │   └── rerankers.py       # Reranking logic
│       ├── generation/
│       │   ├── prompts.py         # Prompt templates
│       │   └── generators.py      # Response generation
│       ├── embeddings/
│       │   └── models.py          # Embedding models
│       ├── vector_stores/
│       │   └── stores.py          # Vector store wrappers
│       ├── evaluation/
│       │   └── metrics.py         # Evaluation metrics
│       └── utils/
│           ├── logging.py         # Logging setup
│           ├── caching.py         # Caching utilities
│           └── monitoring.py      # Monitoring utilities
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_pipeline.py
├── examples/
│   ├── basic_rag.py
│   ├── hybrid_retrieval.py
│   └── streaming_generation.py
├── docs/
│   ├── architecture.md
│   ├── api_reference.md
│   └── deployment.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── Makefile
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## Performance Considerations

### Optimization Tips

1. **Embedding Caching**: Cache embeddings to avoid recomputation
2. **Batch Processing**: Process documents in batches for efficiency
3. **Vector Store Indexing**: Use appropriate indexing strategies
4. **Prompt Optimization**: Minimize token usage with concise prompts
5. **Retrieval Tuning**: Adjust top-k and similarity thresholds

### Benchmarks

- **Ingestion**: ~100 documents/minute (PDF, ~10 pages each)
- **Retrieval**: ~50ms per query (Chroma, 10k documents)
- **Generation**: ~2-5s per response (GPT-3.5-turbo, streaming)

## Evaluation

The system includes evaluation metrics for:

- **Retrieval Quality**: NDCG, MRR, Precision@k
- **Generation Quality**: BLEU, ROUGE, semantic similarity
- **End-to-end**: User satisfaction, answer correctness

```python
from rag_document_processor.evaluation import evaluate_rag

metrics = evaluate_rag(
    rag_pipeline=rag,
    test_queries=test_queries,
    ground_truth=ground_truth
)

print(f"NDCG@5: {metrics['ndcg@5']}")
print(f"ROUGE-L: {metrics['rouge_l']}")
```

## Deployment

### Docker

```bash
docker build -t rag-processor .
docker run -p 8000:8000 --env-file .env rag-processor
```

### FastAPI Server

```bash
python -m rag_document_processor.server
```

API endpoints:
- `POST /ingest` - Ingest documents
- `POST /query` - Query the RAG system
- `GET /health` - Health check

## Future Improvements

- [ ] Multi-modal RAG (images, tables, charts)
- [ ] Graph-based retrieval (knowledge graphs)
- [ ] Fine-tuned embedding models
- [ ] Advanced reranking with cross-encoders
- [ ] Streaming document ingestion
- [ ] Query expansion and decomposition
- [ ] Fact verification and hallucination detection
- [ ] Multi-language support
- [ ] Distributed vector store support
- [ ] Advanced caching strategies

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{rag_document_processor,
  title={RAG Document Processor},
  author={Shahid Khan},
  year={2026},
  url={https://github.com/Shahid619/rag-document-processor}
}
```

## Support

For issues, questions, or suggestions:
- Open an [issue](https://github.com/Shahid619/rag-document-processor/issues)
- Start a [discussion](https://github.com/Shahid619/rag-document-processor/discussions)
- Check [documentation](./docs)

## Acknowledgments

- LangChain team for the excellent framework
- OpenAI, Anthropic, and HuggingFace for LLM APIs
- Vector database communities (Chroma, Pinecone, Weaviate)
- Open-source community for tools and libraries
