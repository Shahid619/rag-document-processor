"""Evaluation metrics for RAG systems.

This module provides evaluation metrics for assessing the quality of
retrieval and generation in RAG systems.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict

from langchain.schema import Document


logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for RAG system.
    
    Attributes:
        retrieval_metrics: Metrics for retrieval quality
        generation_metrics: Metrics for generation quality
        overall_metrics: Overall system metrics
    """
    retrieval_metrics: Dict[str, float]
    generation_metrics: Dict[str, float]
    overall_metrics: Dict[str, float]


class RetrievalEvaluator:
    """Evaluator for retrieval quality.
    
    This class provides metrics for evaluating the quality of document retrieval.
    """
    
    @staticmethod
    def precision_at_k(
        retrieved_docs: List[Document],
        relevant_docs: List[Document],
        k: int = 5,
    ) -> float:
        """Calculate Precision@k.
        
        Args:
            retrieved_docs: List of retrieved documents
            relevant_docs: List of relevant documents
            k: Number of top documents to consider
            
        Returns:
            Precision@k score (0-1)
        """
        if k == 0 or len(retrieved_docs) == 0:
            return 0.0
        
        top_k_docs = retrieved_docs[:k]
        relevant_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in relevant_docs}
        retrieved_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in top_k_docs}
        
        matches = len(relevant_ids & retrieved_ids)
        return matches / min(k, len(retrieved_docs))
    
    @staticmethod
    def recall_at_k(
        retrieved_docs: List[Document],
        relevant_docs: List[Document],
        k: int = 5,
    ) -> float:
        """Calculate Recall@k.
        
        Args:
            retrieved_docs: List of retrieved documents
            relevant_docs: List of relevant documents
            k: Number of top documents to consider
            
        Returns:
            Recall@k score (0-1)
        """
        if len(relevant_docs) == 0:
            return 0.0
        
        top_k_docs = retrieved_docs[:k]
        relevant_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in relevant_docs}
        retrieved_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in top_k_docs}
        
        matches = len(relevant_ids & retrieved_ids)
        return matches / len(relevant_docs)
    
    @staticmethod
    def mean_reciprocal_rank(
        retrieved_docs: List[Document],
        relevant_docs: List[Document],
    ) -> float:
        """Calculate Mean Reciprocal Rank (MRR).
        
        Args:
            retrieved_docs: List of retrieved documents
            relevant_docs: List of relevant documents
            
        Returns:
            MRR score (0-1)
        """
        if len(relevant_docs) == 0:
            return 0.0
        
        relevant_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in relevant_docs}
        
        for rank, doc in enumerate(retrieved_docs, 1):
            doc_id = doc.metadata.get('id', doc.page_content[:50])
            if doc_id in relevant_ids:
                return 1.0 / rank
        
        return 0.0
    
    @staticmethod
    def normalized_discounted_cumulative_gain(
        retrieved_docs: List[Document],
        relevant_docs: List[Document],
        k: int = 5,
    ) -> float:
        """Calculate Normalized Discounted Cumulative Gain (NDCG@k).
        
        Args:
            retrieved_docs: List of retrieved documents
            relevant_docs: List of relevant documents
            k: Number of top documents to consider
            
        Returns:
            NDCG@k score (0-1)
        """
        if len(relevant_docs) == 0:
            return 0.0
        
        # Calculate DCG
        dcg = 0.0
        relevant_ids = {doc.metadata.get('id', doc.page_content[:50]) for doc in relevant_docs}
        
        for rank, doc in enumerate(retrieved_docs[:k], 1):
            doc_id = doc.metadata.get('id', doc.page_content[:50])
            relevance = 1.0 if doc_id in relevant_ids else 0.0
            dcg += relevance / (1.0 + __import__('math').log2(rank))
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        for rank in range(1, min(k, len(relevant_docs)) + 1):
            idcg += 1.0 / (1.0 + __import__('math').log2(rank))
        
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def evaluate(
        retrieved_docs: List[Document],
        relevant_docs: List[Document],
        k: int = 5,
    ) -> Dict[str, float]:
        """Evaluate retrieval quality.
        
        Args:
            retrieved_docs: List of retrieved documents
            relevant_docs: List of relevant documents
            k: Number of top documents to consider
            
        Returns:
            Dictionary of evaluation metrics
        """
        return {
            "precision@k": RetrievalEvaluator.precision_at_k(retrieved_docs, relevant_docs, k),
            "recall@k": RetrievalEvaluator.recall_at_k(retrieved_docs, relevant_docs, k),
            "mrr": RetrievalEvaluator.mean_reciprocal_rank(retrieved_docs, relevant_docs),
            "ndcg@k": RetrievalEvaluator.normalized_discounted_cumulative_gain(
                retrieved_docs, relevant_docs, k
            ),
        }


class GenerationEvaluator:
    """Evaluator for generation quality.
    
    This class provides metrics for evaluating the quality of generated responses.
    """
    
    @staticmethod
    def exact_match(
        generated: str,
        reference: str,
    ) -> float:
        """Calculate Exact Match score.
        
        Args:
            generated: Generated text
            reference: Reference text
            
        Returns:
            Exact Match score (0 or 1)
        """
        return 1.0 if generated.strip().lower() == reference.strip().lower() else 0.0
    
    @staticmethod
    def bleu_score(
        generated: str,
        reference: str,
        n_gram: int = 4,
    ) -> float:
        """Calculate BLEU score (simplified).
        
        Args:
            generated: Generated text
            reference: Reference text
            n_gram: N-gram size
            
        Returns:
            BLEU score (0-1)
        """
        try:
            from nltk.translate.bleu_score import sentence_bleu
            from nltk.tokenize import word_tokenize
            
            reference_tokens = word_tokenize(reference.lower())
            generated_tokens = word_tokenize(generated.lower())
            
            # Calculate BLEU score
            weights = tuple([1.0 / n_gram] * n_gram)
            score = sentence_bleu(
                [reference_tokens],
                generated_tokens,
                weights=weights
            )
            return score
        except ImportError:
            logger.warning("NLTK not installed, returning 0 for BLEU score")
            return 0.0
    
    @staticmethod
    def rouge_score(
        generated: str,
        reference: str,
        rouge_type: str = "L",
    ) -> float:
        """Calculate ROUGE score (simplified).
        
        Args:
            generated: Generated text
            reference: Reference text
            rouge_type: Type of ROUGE score (L, 1, 2)
            
        Returns:
            ROUGE score (0-1)
        """
        try:
            from rouge_score import rouge_scorer
            
            scorer = rouge_scorer.RougeScorer([f"rouge{rouge_type}"], use_stemmer=True)
            scores = scorer.score(reference, generated)
            
            return scores[f"rouge{rouge_type}"].fmeasure
        except ImportError:
            logger.warning("rouge-score not installed, returning 0 for ROUGE score")
            return 0.0
    
    @staticmethod
    def semantic_similarity(
        generated: str,
        reference: str,
    ) -> float:
        """Calculate semantic similarity using embeddings.
        
        Args:
            generated: Generated text
            reference: Reference text
            
        Returns:
            Semantic similarity score (0-1)
        """
        try:
            from sentence_transformers import SentenceTransformer, util
            
            model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Encode texts
            generated_embedding = model.encode(generated, convert_to_tensor=True)
            reference_embedding = model.encode(reference, convert_to_tensor=True)
            
            # Calculate cosine similarity
            similarity = util.pytorch_cos_sim(generated_embedding, reference_embedding)
            return float(similarity[0][0])
        except ImportError:
            logger.warning(
                "sentence-transformers not installed, returning 0 for semantic similarity"
            )
            return 0.0
    
    @staticmethod
    def evaluate(
        generated: str,
        reference: str,
    ) -> Dict[str, float]:
        """Evaluate generation quality.
        
        Args:
            generated: Generated text
            reference: Reference text
            
        Returns:
            Dictionary of evaluation metrics
        """
        return {
            "exact_match": GenerationEvaluator.exact_match(generated, reference),
            "bleu": GenerationEvaluator.bleu_score(generated, reference),
            "rouge_l": GenerationEvaluator.rouge_score(generated, reference, "L"),
            "semantic_similarity": GenerationEvaluator.semantic_similarity(generated, reference),
        }


class RAGEvaluator:
    """Evaluator for complete RAG system.
    
    This class provides end-to-end evaluation of RAG systems.
    """
    
    def __init__(
        self,
        retrieval_k: int = 5,
    ):
        """Initialize RAG evaluator.
        
        Args:
            retrieval_k: Number of top documents for retrieval evaluation
        """
        self.retrieval_k = retrieval_k
        self.retrieval_evaluator = RetrievalEvaluator()
        self.generation_evaluator = GenerationEvaluator()
    
    def evaluate(
        self,
        retrieved_docs: List[Document],
        generated_text: str,
        relevant_docs: List[Document],
        reference_text: str,
    ) -> EvaluationMetrics:
        """Evaluate complete RAG system.
        
        Args:
            retrieved_docs: Retrieved documents
            generated_text: Generated response
            relevant_docs: Relevant documents (ground truth)
            reference_text: Reference response (ground truth)
            
        Returns:
            EvaluationMetrics object
        """
        # Evaluate retrieval
        retrieval_metrics = self.retrieval_evaluator.evaluate(
            retrieved_docs,
            relevant_docs,
            self.retrieval_k
        )
        
        # Evaluate generation
        generation_metrics = self.generation_evaluator.evaluate(
            generated_text,
            reference_text
        )
        
        # Calculate overall metrics
        overall_metrics = {
            "retrieval_score": sum(retrieval_metrics.values()) / len(retrieval_metrics),
            "generation_score": sum(generation_metrics.values()) / len(generation_metrics),
        }
        overall_metrics["overall_score"] = (
            overall_metrics["retrieval_score"] + overall_metrics["generation_score"]
        ) / 2
        
        return EvaluationMetrics(
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            overall_metrics=overall_metrics,
        )
    
    def batch_evaluate(
        self,
        test_cases: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluate multiple test cases.
        
        Args:
            test_cases: List of test cases with retrieved_docs, generated_text,
                       relevant_docs, and reference_text
                       
        Returns:
            Dictionary with aggregated metrics
        """
        results = []
        
        for test_case in test_cases:
            metrics = self.evaluate(
                test_case["retrieved_docs"],
                test_case["generated_text"],
                test_case["relevant_docs"],
                test_case["reference_text"],
            )
            results.append(metrics)
        
        # Aggregate metrics
        aggregated = defaultdict(list)
        
        for result in results:
            for key, value in result.retrieval_metrics.items():
                aggregated[f"retrieval_{key}"].append(value)
            for key, value in result.generation_metrics.items():
                aggregated[f"generation_{key}"].append(value)
            for key, value in result.overall_metrics.items():
                aggregated[f"overall_{key}"].append(value)
        
        # Calculate averages
        averaged = {}
        for key, values in aggregated.items():
            averaged[key] = sum(values) / len(values) if values else 0.0
        
        return averaged
