"""Basic RAG Pipeline Example.

This example demonstrates how to use the RAG Document Processor
to build a simple retrieval-augmented generation system.

Usage:
    python examples/basic_rag_example.py
"""

import logging
from pathlib import Path

from langchain.document_loaders import TextLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import OpenAI

from rag_document_processor.pipeline import RAGPipeline
from rag_document_processor.config import RAGConfig
from rag_document_processor.retrieval import SemanticRetriever, HybridRetriever


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_sample_documents():
    """Load sample documents for demonstration.
    
    Returns:
        List of Document objects
    """
    from langchain.schema import Document
    
    # Create sample documents
    documents = [
        Document(
            page_content="""Python is a high-level, interpreted programming language known for its 
            simplicity and readability. It supports multiple programming paradigms including 
            procedural, object-oriented, and functional programming.""",
            metadata={"source": "python_intro", "id": "doc_1"}
        ),
        Document(
            page_content="""Machine Learning is a subset of Artificial Intelligence that enables 
            systems to learn and improve from experience without being explicitly programmed. 
            It uses algorithms to analyze data and make predictions.""",
            metadata={"source": "ml_intro", "id": "doc_2"}
        ),
        Document(
            page_content="""Natural Language Processing (NLP) is a branch of AI that focuses on 
            enabling computers to understand, interpret, and generate human language in a 
            meaningful and useful way.""",
            metadata={"source": "nlp_intro", "id": "doc_3"}
        ),
        Document(
            page_content="""Deep Learning is a subset of Machine Learning based on artificial neural 
            networks with multiple layers. It has revolutionized computer vision, natural language 
            processing, and speech recognition.""",
            metadata={"source": "dl_intro", "id": "doc_4"}
        ),
        Document(
            page_content="""Retrieval-Augmented Generation (RAG) combines information retrieval with 
            generative models to provide more accurate and contextual responses. It retrieves 
            relevant documents and uses them to augment the generation process.""",
            metadata={"source": "rag_intro", "id": "doc_5"}
        ),
    ]
    
    return documents


def example_basic_rag():
    """Example: Basic RAG pipeline."""
    logger.info("Starting basic RAG example...")
    
    # Load sample documents
    documents = load_sample_documents()
    logger.info(f"Loaded {len(documents)} sample documents")
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    logger.info("Initialized embeddings model")
    
    # Initialize vector store
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./data/chroma"
    )
    logger.info("Initialized vector store")
    
    # Initialize LLM (using a mock for demonstration)
    # In production, use: llm = OpenAI(api_key="your-key")
    from langchain.llms import FakeListLLM
    llm = FakeListLLM(responses=[
        "RAG combines retrieval and generation for better responses.",
        "Machine Learning enables systems to learn from data.",
        "Python is widely used in AI and data science."
    ])
    logger.info("Initialized LLM")
    
    # Create RAG pipeline
    rag = RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
        chunk_size=500,
        chunk_overlap=100,
        top_k=3
    )
    logger.info("Created RAG pipeline")
    
    # Example queries
    queries = [
        "What is RAG?",
        "Tell me about Machine Learning",
        "How is Python used in AI?"
    ]
    
    # Process queries
    for query in queries:
        logger.info(f"\nProcessing query: {query}")
        try:
            response = rag.query(query)
            
            logger.info(f"Answer: {response.answer}")
            logger.info(f"Confidence: {response.confidence:.2f}")
            logger.info(f"Retrieval time: {response.retrieval_time:.3f}s")
            logger.info(f"Generation time: {response.generation_time:.3f}s")
            logger.info(f"Number of sources: {len(response.sources)}")
            
            # Print sources
            for i, source in enumerate(response.sources, 1):
                logger.info(f"  Source {i}: {source.metadata.get('source', 'unknown')}")
                
        except Exception as e:
            logger.error(f"Error processing query: {e}")


def example_semantic_retriever():
    """Example: Using semantic retriever."""
    logger.info("\n" + "="*50)
    logger.info("Starting semantic retriever example...")
    
    # Load documents
    documents = load_sample_documents()
    
    # Initialize embeddings and vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./data/chroma_semantic"
    )
    
    # Create semantic retriever
    retriever = SemanticRetriever(vector_store)
    logger.info("Created semantic retriever")
    
    # Retrieve documents
    query = "What is artificial intelligence?"
    result = retriever.retrieve(query, top_k=3)
    
    logger.info(f"Query: {query}")
    logger.info(f"Retrieved {len(result.documents)} documents")
    
    for i, (doc, score) in enumerate(zip(result.documents, result.scores), 1):
        logger.info(f"\nResult {i}:")
        logger.info(f"  Score: {score:.4f}")
        logger.info(f"  Source: {doc.metadata.get('source', 'unknown')}")
        logger.info(f"  Content: {doc.page_content[:100]}...")


def example_hybrid_retriever():
    """Example: Using hybrid retriever."""
    logger.info("\n" + "="*50)
    logger.info("Starting hybrid retriever example...")
    
    # Load documents
    documents = load_sample_documents()
    
    # Initialize embeddings and vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./data/chroma_hybrid"
    )
    
    # Create hybrid retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        vector_weight=0.7,
        keyword_weight=0.3
    )
    logger.info("Created hybrid retriever")
    
    # Retrieve documents
    query = "machine learning and neural networks"
    result = retriever.retrieve(query, top_k=3)
    
    logger.info(f"Query: {query}")
    logger.info(f"Retrieved {len(result.documents)} documents")
    logger.info(f"Retriever type: {result.metadata['retriever_type']}")
    
    for i, (doc, score) in enumerate(zip(result.documents, result.scores), 1):
        logger.info(f"\nResult {i}:")
        logger.info(f"  Score: {score:.4f}")
        logger.info(f"  Source: {doc.metadata.get('source', 'unknown')}")
        logger.info(f"  Content: {doc.page_content[:100]}...")


def example_evaluation():
    """Example: Evaluating RAG system."""
    logger.info("\n" + "="*50)
    logger.info("Starting evaluation example...")
    
    from rag_document_processor.evaluation import RAGEvaluator
    from langchain.schema import Document
    
    # Create test data
    retrieved_docs = [
        Document(page_content="Machine Learning is a subset of AI", metadata={"id": "doc_1"}),
        Document(page_content="Deep Learning uses neural networks", metadata={"id": "doc_2"}),
        Document(page_content="NLP processes human language", metadata={"id": "doc_3"}),
    ]
    
    relevant_docs = [
        Document(page_content="Machine Learning is a subset of AI", metadata={"id": "doc_1"}),
        Document(page_content="Deep Learning uses neural networks", metadata={"id": "doc_2"}),
    ]
    
    generated_text = "Machine Learning is a subset of AI that enables systems to learn from data."
    reference_text = "Machine Learning is a subset of Artificial Intelligence that enables systems to learn from experience."
    
    # Evaluate
    evaluator = RAGEvaluator(retrieval_k=5)
    metrics = evaluator.evaluate(
        retrieved_docs=retrieved_docs,
        generated_text=generated_text,
        relevant_docs=relevant_docs,
        reference_text=reference_text
    )
    
    logger.info("Evaluation Results:")
    logger.info(f"\nRetrieval Metrics:")
    for key, value in metrics.retrieval_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    logger.info(f"\nGeneration Metrics:")
    for key, value in metrics.generation_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    logger.info(f"\nOverall Metrics:")
    for key, value in metrics.overall_metrics.items():
        logger.info(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    # Run examples
    example_basic_rag()
    example_semantic_retriever()
    example_hybrid_retriever()
    example_evaluation()
    
    logger.info("\n" + "="*50)
    logger.info("All examples completed successfully!")
