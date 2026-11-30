"""Configuration management for RAG system.

This module provides Pydantic-based configuration classes for managing
RAG pipeline settings, including embeddings, vector stores, LLMs, and
retrieval parameters.
"""

import os
from typing import Optional, Literal
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv


# Load environment variables
load_dotenv()


class EmbeddingConfig(BaseModel):
    """Configuration for embedding models.
    
    Attributes:
        model_name: Name of the embedding model
        provider: Embedding provider (openai, huggingface, local)
        dimension: Embedding dimension
        batch_size: Batch size for embedding generation
    """
    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Name of the embedding model"
    )
    provider: Literal["openai", "huggingface", "local"] = Field(
        default="huggingface",
        description="Embedding provider"
    )
    dimension: int = Field(
        default=384,
        description="Embedding dimension"
    )
    batch_size: int = Field(
        default=32,
        description="Batch size for embedding generation"
    )
    
    class Config:
        """Pydantic config."""
        env_prefix = "EMBEDDING_"


class VectorStoreConfig(BaseModel):
    """Configuration for vector stores.
    
    Attributes:
        store_type: Type of vector store (chroma, pinecone, weaviate, faiss)
        persist_directory: Directory for persistent storage
        collection_name: Name of the collection
    """
    store_type: Literal["chroma", "pinecone", "weaviate", "faiss"] = Field(
        default="chroma",
        description="Type of vector store"
    )
    persist_directory: str = Field(
        default="./data/chroma",
        description="Directory for persistent storage"
    )
    collection_name: str = Field(
        default="documents",
        description="Name of the collection"
    )
    
    class Config:
        """Pydantic config."""
        env_prefix = "VECTOR_STORE_"


class LLMConfig(BaseModel):
    """Configuration for language models.
    
    Attributes:
        provider: LLM provider (openai, anthropic, huggingface, local)
        model_name: Name of the model
        temperature: Temperature for generation
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling parameter
    """
    provider: Literal["openai", "anthropic", "huggingface", "local"] = Field(
        default="openai",
        description="LLM provider"
    )
    model_name: str = Field(
        default="gpt-3.5-turbo",
        description="Name of the model"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Temperature for generation"
    )
    max_tokens: int = Field(
        default=2000,
        ge=1,
        description="Maximum tokens to generate"
    )
    top_p: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Top-p sampling parameter"
    )
    
    class Config:
        """Pydantic config."""
        env_prefix = "LLM_"


class RetrievalConfig(BaseModel):
    """Configuration for retrieval.
    
    Attributes:
        top_k: Number of top documents to retrieve
        similarity_threshold: Minimum similarity threshold
        use_mmr: Whether to use Maximal Marginal Relevance
        use_reranking: Whether to use reranking
    """
    top_k: int = Field(
        default=5,
        ge=1,
        description="Number of top documents to retrieve"
    )
    similarity_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold"
    )
    use_mmr: bool = Field(
        default=False,
        description="Whether to use Maximal Marginal Relevance"
    )
    use_reranking: bool = Field(
        default=False,
        description="Whether to use reranking"
    )
    
    class Config:
        """Pydantic config."""
        env_prefix = "RETRIEVAL_"


class ChunkingConfig(BaseModel):
    """Configuration for document chunking.
    
    Attributes:
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between consecutive chunks
        separator: Separator for splitting
    """
    chunk_size: int = Field(
        default=1000,
        ge=100,
        description="Size of text chunks"
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Overlap between consecutive chunks"
    )
    separator: str = Field(
        default="\n\n",
        description="Separator for splitting"
    )
    
    @validator("chunk_overlap")
    def validate_overlap(cls, v, values):
        """Validate that overlap is less than chunk size."""
        if "chunk_size" in values and v >= values["chunk_size"]:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v
    
    class Config:
        """Pydantic config."""
        env_prefix = "CHUNKING_"


class LoggingConfig(BaseModel):
    """Configuration for logging.
    
    Attributes:
        level: Logging level
        file: Log file path
        format: Log format
    """
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level"
    )
    file: Optional[str] = Field(
        default="./logs/rag.log",
        description="Log file path"
    )
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )
    
    class Config:
        """Pydantic config."""
        env_prefix = "LOGGING_"


class RAGConfig(BaseModel):
    """Main configuration for RAG system.
    
    This class aggregates all configuration components for the RAG pipeline.
    
    Example:
        >>> config = RAGConfig(
        ...     embedding=EmbeddingConfig(model_name="sentence-transformers/all-MiniLM-L6-v2"),
        ...     vector_store=VectorStoreConfig(store_type="chroma"),
        ...     llm=LLMConfig(provider="openai", model_name="gpt-3.5-turbo"),
        ... )
    """
    embedding: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig,
        description="Embedding configuration"
    )
    vector_store: VectorStoreConfig = Field(
        default_factory=VectorStoreConfig,
        description="Vector store configuration"
    )
    llm: LLMConfig = Field(
        default_factory=LLMConfig,
        description="LLM configuration"
    )
    retrieval: RetrievalConfig = Field(
        default_factory=RetrievalConfig,
        description="Retrieval configuration"
    )
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig,
        description="Chunking configuration"
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration"
    )
    
    class Config:
        """Pydantic config."""
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Create configuration from environment variables.
        
        Returns:
            RAGConfig instance
        """
        return cls()
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary.
        
        Returns:
            Dictionary representation of configuration
        """
        return self.dict()
    
    def to_json(self) -> str:
        """Convert configuration to JSON.
        
        Returns:
            JSON representation of configuration
        """
        return self.json(indent=2)


def get_config() -> RAGConfig:
    """Get RAG configuration from environment.
    
    Returns:
        RAGConfig instance
    """
    return RAGConfig.from_env()
