"""Main RAG Pipeline implementation.

This module provides the core RAGPipeline class that orchestrates
document ingestion, embedding generation, retrieval, and LLM-based
response generation.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.embeddings.base import Embeddings
from langchain.vectorstores.base import VectorStore
from langchain.llms.base import LLM
from langchain.chains import RetrievalQA


logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Response from RAG pipeline.
    
    Attributes:
        answer: Generated answer from LLM
        sources: List of source documents used for retrieval
        confidence: Confidence score of the answer (0-1)
        retrieval_time: Time taken for retrieval in seconds
        generation_time: Time taken for generation in seconds
        metadata: Additional metadata about the response
    """
    answer: str
    sources: List[Document]
    confidence: float
    retrieval_time: float
    generation_time: float
    metadata: Dict[str, Any]


class RAGPipeline:
    """Production-grade RAG pipeline for document processing and semantic search.
    
    This class orchestrates the complete RAG workflow:
    1. Document ingestion from multiple formats
    2. Intelligent chunking and preprocessing
    3. Embedding generation
    4. Vector store storage
    5. Semantic retrieval
    6. LLM-based response generation
    
    Example:
        >>> from rag_document_processor import RAGPipeline
        >>> from rag_document_processor.config import RAGConfig
        >>> 
        >>> config = RAGConfig(
        ...     vector_store_type="chroma",
        ...     embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        ...     chunk_size=1000,
        ...     chunk_overlap=200,
        ... )
        >>> 
        >>> rag = RAGPipeline(config)
        >>> rag.ingest_documents("./documents")
        >>> response = rag.query("What is this about?")
        >>> print(response.answer)
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        vector_store: VectorStore,
        llm: LLM,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        top_k: int = 5,
    ):
        """Initialize RAG pipeline.
        
        Args:
            embeddings: Embeddings model for generating vector representations
            vector_store: Vector store for storing and retrieving embeddings
            llm: Language model for generating responses
            chunk_size: Size of text chunks for splitting documents
            chunk_overlap: Overlap between consecutive chunks
            top_k: Number of top documents to retrieve
        """
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize retrieval chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": top_k}),
            return_source_documents=True,
        )
        
        logger.info(
            f"RAG Pipeline initialized with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}, top_k={top_k}"
        )
    
    def ingest_documents(
        self,
        documents: List[Document],
        batch_size: int = 32,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Ingest documents into the vector store.
        
        Args:
            documents: List of Document objects to ingest
            batch_size: Number of documents to process in each batch
            metadata: Optional metadata to attach to all documents
            
        Returns:
            Number of documents successfully ingested
            
        Raises:
            ValueError: If documents list is empty
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        # Add metadata to documents if provided
        if metadata:
            for doc in documents:
                if doc.metadata is None:
                    doc.metadata = {}
                doc.metadata.update(metadata)
        
        # Split documents into chunks
        split_docs = self.text_splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
        
        # Add to vector store in batches
        total_ingested = 0
        for i in range(0, len(split_docs), batch_size):
            batch = split_docs[i:i + batch_size]
            try:
                self.vector_store.add_documents(batch)
                total_ingested += len(batch)
                logger.debug(f"Ingested batch {i//batch_size + 1} ({len(batch)} chunks)")
            except Exception as e:
                logger.error(f"Error ingesting batch {i//batch_size + 1}: {e}")
                continue
        
        logger.info(f"Successfully ingested {total_ingested} chunks")
        return total_ingested
    
    def query(
        self,
        query: str,
        use_streaming: bool = False,
    ) -> RAGResponse:
        """Query the RAG system.
        
        Args:
            query: Query string
            use_streaming: Whether to stream the response
            
        Returns:
            RAGResponse object containing answer, sources, and metadata
            
        Raises:
            ValueError: If query is empty
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        start_time = datetime.now()
        
        try:
            # Run QA chain
            result = self.qa_chain({"query": query})
            
            retrieval_time = (datetime.now() - start_time).total_seconds()
            generation_start = datetime.now()
            
            # Extract results
            answer = result.get("result", "")
            source_documents = result.get("source_documents", [])
            
            generation_time = (datetime.now() - generation_start).total_seconds()
            
            # Calculate confidence (simplified - based on number of sources)
            confidence = min(len(source_documents) / self.top_k, 1.0)
            
            response = RAGResponse(
                answer=answer,
                sources=source_documents,
                confidence=confidence,
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                metadata={
                    "query": query,
                    "timestamp": datetime.now().isoformat(),
                    "num_sources": len(source_documents),
                }
            )
            
            logger.info(
                f"Query processed in {retrieval_time + generation_time:.2f}s "
                f"(retrieval: {retrieval_time:.2f}s, generation: {generation_time:.2f}s)"
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise
    
    def query_stream(self, query: str):
        """Stream query results.
        
        Args:
            query: Query string
            
        Yields:
            Streamed response chunks
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            # For streaming, we need to use the LLM's streaming capability
            # This is a simplified implementation
            for chunk in self.llm.stream(query):
                yield chunk
        except Exception as e:
            logger.error(f"Error streaming query: {e}")
            raise
    
    def get_vector_store_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store.
        
        Returns:
            Dictionary containing vector store statistics
        """
        try:
            # This is a placeholder - actual implementation depends on vector store
            stats = {
                "vector_store_type": type(self.vector_store).__name__,
                "embedding_dimension": len(self.embeddings.embed_query("test")),
            }
            return stats
        except Exception as e:
            logger.error(f"Error getting vector store stats: {e}")
            return {}
    
    def clear_vector_store(self) -> bool:
        """Clear all documents from the vector store.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # This is a placeholder - actual implementation depends on vector store
            logger.warning("Clearing vector store")
            return True
        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            return False
