"""RAG Document Processor - Production-grade RAG system.

This package provides a complete, production-ready Retrieval-Augmented Generation
(RAG) system for document processing and semantic search using LangChain, vector
embeddings, and large language models.

Main Components:
    - RAGPipeline: Main orchestrator for the RAG workflow
    - Configuration: Pydantic-based configuration management
    - Retrieval: Multiple retrieval strategies (semantic, hybrid, MMR, reranking)
    - Evaluation: Comprehensive evaluation metrics for RAG systems

Example:
    >>> from rag_document_processor import RAGPipeline
    >>> from rag_document_processor.config import RAGConfig
    >>> 
    >>> config = RAGConfig()
    >>> rag = RAGPipeline(
    ...     embeddings=embeddings,
    ...     vector_store=vector_store,
    ...     llm=llm
    ... )
    >>> response = rag.query("Your question here")
    >>> print(response.answer)
"""

__version__ = "0.1.0"
__author__ = "Shahid Khan"
__email__ = "shahid@example.com"
__license__ = "MIT"

from rag_document_processor.pipeline import RAGPipeline, RAGResponse
from rag_document_processor.config import (
    RAGConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    LLMConfig,
    RetrievalConfig,
    ChunkingConfig,
    LoggingConfig,
    get_config,
)
from rag_document_processor.retrieval import (
    BaseRetriever,
    SemanticRetriever,
    HybridRetriever,
    MMRRetriever,
    RerankingRetriever,
    RetrievalResult,
)
from rag_document_processor.evaluation import (
    RAGEvaluator,
    RetrievalEvaluator,
    GenerationEvaluator,
    EvaluationMetrics,
)

__all__ = [
    # Version
    "__version__",
    # Pipeline
    "RAGPipeline",
    "RAGResponse",
    # Configuration
    "RAGConfig",
    "EmbeddingConfig",
    "VectorStoreConfig",
    "LLMConfig",
    "RetrievalConfig",
    "ChunkingConfig",
    "LoggingConfig",
    "get_config",
    # Retrieval
    "BaseRetriever",
    "SemanticRetriever",
    "HybridRetriever",
    "MMRRetriever",
    "RerankingRetriever",
    "RetrievalResult",
    # Evaluation
    "RAGEvaluator",
    "RetrievalEvaluator",
    "GenerationEvaluator",
    "EvaluationMetrics",
]
