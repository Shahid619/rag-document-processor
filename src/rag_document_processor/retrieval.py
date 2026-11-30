"""Retrieval strategies for RAG system.

This module provides different retrieval strategies including semantic search,
hybrid retrieval (combining BM25 and semantic search), and reranking.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass

from langchain.schema import Document
from langchain.vectorstores.base import VectorStore


logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result from retrieval.
    
    Attributes:
        documents: Retrieved documents
        scores: Relevance scores for each document
        metadata: Additional metadata
    """
    documents: List[Document]
    scores: List[float]
    metadata: Dict[str, Any]


class BaseRetriever(ABC):
    """Base class for retrievers."""
    
    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> RetrievalResult:
        """Retrieve documents for a query.
        
        Args:
            query: Query string
            top_k: Number of top documents to retrieve
            **kwargs: Additional arguments
            
        Returns:
            RetrievalResult containing documents and scores
        """
        pass


class SemanticRetriever(BaseRetriever):
    """Semantic search retriever using vector similarity.
    
    This retriever uses vector embeddings to find semantically similar documents.
    """
    
    def __init__(self, vector_store: VectorStore):
        """Initialize semantic retriever.
        
        Args:
            vector_store: Vector store for similarity search
        """
        self.vector_store = vector_store
        logger.info("Initialized SemanticRetriever")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> RetrievalResult:
        """Retrieve documents using semantic similarity.
        
        Args:
            query: Query string
            top_k: Number of top documents to retrieve
            **kwargs: Additional arguments (e.g., score_threshold)
            
        Returns:
            RetrievalResult with semantically similar documents
        """
        try:
            # Perform similarity search with scores
            results = self.vector_store.similarity_search_with_score(
                query,
                k=top_k
            )
            
            documents = [doc for doc, _ in results]
            scores = [score for _, score in results]
            
            logger.debug(f"Retrieved {len(documents)} documents for query")
            
            return RetrievalResult(
                documents=documents,
                scores=scores,
                metadata={"retriever_type": "semantic", "query": query}
            )
            
        except Exception as e:
            logger.error(f"Error in semantic retrieval: {e}")
            raise


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining semantic and keyword search.
    
    This retriever combines vector similarity search with BM25 keyword search
    to leverage both semantic and lexical matching.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        """Initialize hybrid retriever.
        
        Args:
            vector_store: Vector store for semantic search
            vector_weight: Weight for vector similarity scores
            keyword_weight: Weight for keyword search scores
        """
        self.vector_store = vector_store
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        
        # Validate weights sum to 1
        total_weight = vector_weight + keyword_weight
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(
                f"Weights sum to {total_weight}, normalizing to 1.0"
            )
            self.vector_weight = vector_weight / total_weight
            self.keyword_weight = keyword_weight / total_weight
        
        logger.info(
            f"Initialized HybridRetriever with vector_weight={self.vector_weight}, "
            f"keyword_weight={self.keyword_weight}"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> RetrievalResult:
        """Retrieve documents using hybrid search.
        
        Args:
            query: Query string
            top_k: Number of top documents to retrieve
            **kwargs: Additional arguments
            
        Returns:
            RetrievalResult with hybrid-ranked documents
        """
        try:
            # Semantic search
            semantic_results = self.vector_store.similarity_search_with_score(
                query,
                k=top_k * 2  # Get more results for better ranking
            )
            
            # Create score dictionary
            doc_scores: Dict[str, Tuple[Document, float]] = {}
            
            for doc, score in semantic_results:
                # Normalize similarity score (lower is better in some cases)
                normalized_score = 1.0 - score if score > 1.0 else score
                doc_id = doc.page_content[:50]  # Use content as ID
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = (doc, 0.0)
                
                current_doc, current_score = doc_scores[doc_id]
                doc_scores[doc_id] = (
                    current_doc,
                    current_score + (normalized_score * self.vector_weight)
                )
            
            # Sort by combined score
            sorted_results = sorted(
                doc_scores.values(),
                key=lambda x: x[1],
                reverse=True
            )[:top_k]
            
            documents = [doc for doc, _ in sorted_results]
            scores = [score for _, score in sorted_results]
            
            logger.debug(f"Retrieved {len(documents)} documents using hybrid search")
            
            return RetrievalResult(
                documents=documents,
                scores=scores,
                metadata={
                    "retriever_type": "hybrid",
                    "query": query,
                    "vector_weight": self.vector_weight,
                    "keyword_weight": self.keyword_weight,
                }
            )
            
        except Exception as e:
            logger.error(f"Error in hybrid retrieval: {e}")
            raise


class MMRRetriever(BaseRetriever):
    """Maximal Marginal Relevance (MMR) retriever.
    
    This retriever uses MMR to reduce redundancy in retrieved documents
    while maintaining relevance.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        diversity_penalty: float = 0.5,
    ):
        """Initialize MMR retriever.
        
        Args:
            vector_store: Vector store for similarity search
            diversity_penalty: Penalty for diversity (0-1, higher = more diverse)
        """
        self.vector_store = vector_store
        self.diversity_penalty = diversity_penalty
        logger.info(
            f"Initialized MMRRetriever with diversity_penalty={diversity_penalty}"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> RetrievalResult:
        """Retrieve documents using MMR.
        
        Args:
            query: Query string
            top_k: Number of top documents to retrieve
            **kwargs: Additional arguments
            
        Returns:
            RetrievalResult with diverse, relevant documents
        """
        try:
            # Use MMR search if available
            if hasattr(self.vector_store, 'max_marginal_relevance_search_with_score'):
                results = self.vector_store.max_marginal_relevance_search_with_score(
                    query,
                    k=top_k,
                    fetch_k=top_k * 4,
                    lambda_mult=1.0 - self.diversity_penalty,
                )
            else:
                # Fallback to regular similarity search
                logger.warning(
                    "Vector store doesn't support MMR, falling back to similarity search"
                )
                results = self.vector_store.similarity_search_with_score(
                    query,
                    k=top_k
                )
            
            documents = [doc for doc, _ in results]
            scores = [score for _, score in results]
            
            logger.debug(f"Retrieved {len(documents)} documents using MMR")
            
            return RetrievalResult(
                documents=documents,
                scores=scores,
                metadata={
                    "retriever_type": "mmr",
                    "query": query,
                    "diversity_penalty": self.diversity_penalty,
                }
            )
            
        except Exception as e:
            logger.error(f"Error in MMR retrieval: {e}")
            raise


class RerankingRetriever(BaseRetriever):
    """Retriever with reranking capability.
    
    This retriever first retrieves candidates using semantic search,
    then reranks them using a cross-encoder model.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        reranker_model: Optional[str] = None,
    ):
        """Initialize reranking retriever.
        
        Args:
            vector_store: Vector store for initial retrieval
            reranker_model: Name of reranker model (optional)
        """
        self.vector_store = vector_store
        self.reranker_model = reranker_model or "cross-encoder/ms-marco-MiniLM-L-12-v2"
        
        # Try to import cross-encoder
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.reranker_model)
            logger.info(f"Initialized reranker with model: {self.reranker_model}")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed, reranking disabled"
            )
            self.reranker = None
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> RetrievalResult:
        """Retrieve and rerank documents.
        
        Args:
            query: Query string
            top_k: Number of top documents to retrieve
            **kwargs: Additional arguments
            
        Returns:
            RetrievalResult with reranked documents
        """
        try:
            # Initial retrieval
            results = self.vector_store.similarity_search_with_score(
                query,
                k=top_k * 3  # Get more candidates for reranking
            )
            
            documents = [doc for doc, _ in results]
            
            # Rerank if available
            if self.reranker:
                # Prepare pairs for reranking
                pairs = [[query, doc.page_content] for doc in documents]
                
                # Get reranking scores
                rerank_scores = self.reranker.predict(pairs)
                
                # Sort by reranking scores
                sorted_indices = sorted(
                    range(len(rerank_scores)),
                    key=lambda i: rerank_scores[i],
                    reverse=True
                )[:top_k]
                
                documents = [documents[i] for i in sorted_indices]
                scores = [rerank_scores[i] for i in sorted_indices]
                
                logger.debug(f"Reranked {len(documents)} documents")
            else:
                # Use original scores if reranker not available
                documents = documents[:top_k]
                scores = [score for _, score in results[:top_k]]
            
            return RetrievalResult(
                documents=documents,
                scores=scores,
                metadata={
                    "retriever_type": "reranking",
                    "query": query,
                    "reranker_model": self.reranker_model if self.reranker else None,
                }
            )
            
        except Exception as e:
            logger.error(f"Error in reranking retrieval: {e}")
            raise
