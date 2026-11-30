"""Unit tests for retrieval module.

This module contains tests for different retrieval strategies.
"""

import pytest
from unittest.mock import Mock, MagicMock
from langchain.schema import Document

from rag_document_processor.retrieval import (
    SemanticRetriever,
    HybridRetriever,
    MMRRetriever,
    RerankingRetriever,
    RetrievalResult,
)


class TestSemanticRetriever:
    """Tests for SemanticRetriever."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        mock_store = Mock()
        
        # Mock similarity search results
        mock_docs = [
            (Document(page_content="Doc 1", metadata={"id": "1"}), 0.9),
            (Document(page_content="Doc 2", metadata={"id": "2"}), 0.8),
            (Document(page_content="Doc 3", metadata={"id": "3"}), 0.7),
        ]
        mock_store.similarity_search_with_score.return_value = mock_docs
        
        return mock_store
    
    def test_initialization(self, mock_vector_store):
        """Test SemanticRetriever initialization."""
        retriever = SemanticRetriever(mock_vector_store)
        assert retriever.vector_store == mock_vector_store
    
    def test_retrieve(self, mock_vector_store):
        """Test document retrieval."""
        retriever = SemanticRetriever(mock_vector_store)
        
        result = retriever.retrieve("test query", top_k=3)
        
        assert isinstance(result, RetrievalResult)
        assert len(result.documents) == 3
        assert len(result.scores) == 3
        assert result.metadata["retriever_type"] == "semantic"
        assert result.metadata["query"] == "test query"
    
    def test_retrieve_empty_query(self, mock_vector_store):
        """Test retrieval with empty query."""
        retriever = SemanticRetriever(mock_vector_store)
        
        with pytest.raises(ValueError):
            retriever.retrieve("", top_k=3)
    
    def test_retrieve_calls_vector_store(self, mock_vector_store):
        """Test that retrieve calls vector store correctly."""
        retriever = SemanticRetriever(mock_vector_store)
        
        retriever.retrieve("test query", top_k=5)
        
        mock_vector_store.similarity_search_with_score.assert_called_once_with(
            "test query",
            k=5
        )


class TestHybridRetriever:
    """Tests for HybridRetriever."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        mock_store = Mock()
        
        # Mock similarity search results
        mock_docs = [
            (Document(page_content="Doc 1", metadata={"id": "1"}), 0.9),
            (Document(page_content="Doc 2", metadata={"id": "2"}), 0.8),
            (Document(page_content="Doc 3", metadata={"id": "3"}), 0.7),
            (Document(page_content="Doc 4", metadata={"id": "4"}), 0.6),
        ]
        mock_store.similarity_search_with_score.return_value = mock_docs
        
        return mock_store
    
    def test_initialization(self, mock_vector_store):
        """Test HybridRetriever initialization."""
        retriever = HybridRetriever(
            mock_vector_store,
            vector_weight=0.7,
            keyword_weight=0.3
        )
        
        assert retriever.vector_store == mock_vector_store
        assert retriever.vector_weight == 0.7
        assert retriever.keyword_weight == 0.3
    
    def test_weight_normalization(self, mock_vector_store):
        """Test that weights are normalized."""
        retriever = HybridRetriever(
            mock_vector_store,
            vector_weight=0.8,
            keyword_weight=0.4  # Sum > 1
        )
        
        # Weights should be normalized
        assert abs(retriever.vector_weight + retriever.keyword_weight - 1.0) < 0.01
    
    def test_retrieve(self, mock_vector_store):
        """Test hybrid retrieval."""
        retriever = HybridRetriever(mock_vector_store)
        
        result = retriever.retrieve("test query", top_k=3)
        
        assert isinstance(result, RetrievalResult)
        assert len(result.documents) <= 3
        assert result.metadata["retriever_type"] == "hybrid"


class TestMMRRetriever:
    """Tests for MMRRetriever."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        mock_store = Mock()
        
        # Mock MMR search results
        mock_docs = [
            (Document(page_content="Doc 1", metadata={"id": "1"}), 0.9),
            (Document(page_content="Doc 2", metadata={"id": "2"}), 0.8),
            (Document(page_content="Doc 3", metadata={"id": "3"}), 0.7),
        ]
        mock_store.max_marginal_relevance_search_with_score.return_value = mock_docs
        
        return mock_store
    
    def test_initialization(self, mock_vector_store):
        """Test MMRRetriever initialization."""
        retriever = MMRRetriever(
            mock_vector_store,
            diversity_penalty=0.5
        )
        
        assert retriever.vector_store == mock_vector_store
        assert retriever.diversity_penalty == 0.5
    
    def test_retrieve_with_mmr_support(self, mock_vector_store):
        """Test retrieval with MMR support."""
        retriever = MMRRetriever(mock_vector_store)
        
        result = retriever.retrieve("test query", top_k=3)
        
        assert isinstance(result, RetrievalResult)
        assert result.metadata["retriever_type"] == "mmr"
        mock_vector_store.max_marginal_relevance_search_with_score.assert_called_once()


class TestRerankingRetriever:
    """Tests for RerankingRetriever."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        mock_store = Mock()
        
        # Mock similarity search results
        mock_docs = [
            (Document(page_content="Doc 1", metadata={"id": "1"}), 0.9),
            (Document(page_content="Doc 2", metadata={"id": "2"}), 0.8),
            (Document(page_content="Doc 3", metadata={"id": "3"}), 0.7),
        ]
        mock_store.similarity_search_with_score.return_value = mock_docs
        
        return mock_store
    
    def test_initialization(self, mock_vector_store):
        """Test RerankingRetriever initialization."""
        retriever = RerankingRetriever(
            mock_vector_store,
            reranker_model="cross-encoder/ms-marco-MiniLM-L-12-v2"
        )
        
        assert retriever.vector_store == mock_vector_store
        assert retriever.reranker_model == "cross-encoder/ms-marco-MiniLM-L-12-v2"
    
    def test_retrieve_without_reranker(self, mock_vector_store):
        """Test retrieval when reranker is not available."""
        retriever = RerankingRetriever(mock_vector_store)
        retriever.reranker = None  # Simulate missing reranker
        
        result = retriever.retrieve("test query", top_k=3)
        
        assert isinstance(result, RetrievalResult)
        assert result.metadata["retriever_type"] == "reranking"
        assert result.metadata["reranker_model"] is None


class TestRetrievalResult:
    """Tests for RetrievalResult dataclass."""
    
    def test_creation(self):
        """Test RetrievalResult creation."""
        docs = [Document(page_content="Test")]
        scores = [0.9]
        metadata = {"test": "value"}
        
        result = RetrievalResult(
            documents=docs,
            scores=scores,
            metadata=metadata
        )
        
        assert result.documents == docs
        assert result.scores == scores
        assert result.metadata == metadata
    
    def test_empty_result(self):
        """Test empty RetrievalResult."""
        result = RetrievalResult(
            documents=[],
            scores=[],
            metadata={}
        )
        
        assert len(result.documents) == 0
        assert len(result.scores) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
