import os
import sys

# Add parent directory to path so we can import rag modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunker import DocumentChunker
from rag.embedder import Embedder
from rag.vectordb import VectorDatabase

class RAGRetriever:
    """
    Combines chunking, embedding, and vector search to retrieve relevant context.

    How retrieval works:
    1. User asks a question
    2. Convert question to embedding
    3. Search vector DB for most similar chunks
    4. Return top-k chunks as context for the LLM
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize all components.

        Args:
            embedding_model: HuggingFace model for embeddings
        """
        self.chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        self.embedder = Embedder(model_name=embedding_model)
        self.vector_db = VectorDatabase(
            embedding_dim=self.embedder.get_embedding_dimension()
        )

        self.is_indexed = False

    def index_documents(self, data_folder: str = "data"):
        """
        Load all text files from a folder, chunk them, embed them, and store in vector DB.

        Args:
            data_folder: Path to folder containing .txt files
        """
        print(f"\n=== Indexing documents from {data_folder} ===")

        all_chunks = []
        all_metadata = []

        # Get all .txt files
        for filename in os.listdir(data_folder):
            if filename.endswith(".txt"):
                filepath = os.path.join(data_folder, filename)
                print(f"Processing: {filename}")

                # Read file
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()

                # Chunk the text
                chunks = self.chunker.chunk_document(text)

                # Create metadata for each chunk
                for chunk_text in chunks:
                    all_chunks.append(chunk_text)
                    all_metadata.append({
                        "text": chunk_text,
                        "source": filename,
                        "chunk_id": len(all_chunks)
                    })

        # Embed all chunks
        print(f"\nEmbedding {len(all_chunks)} chunks...")
        embeddings = self.embedder.encode_texts(all_chunks)

        # Add to vector DB
        self.vector_db.add_embeddings(embeddings, all_metadata)

        # Save the index
        self.vector_db.save()

        self.is_indexed = True
        print(f"\n=== Indexing complete! {len(all_chunks)} chunks indexed ===\n")

    def load_index(self, index_path: str = "rag/vector_index.faiss"):
        """Load a pre-built index from disk."""
        self.vector_db.index_path = index_path
        self.vector_db.metadata_path = index_path.replace(".faiss", "_metadata.pkl")
        self.vector_db.load()
        self.is_indexed = True

    def retrieve(self, query: str, top_k: int = 3) -> list:
        """
        Find the most relevant chunks for a query.

        Args:
            query: User's question or search query
            top_k: Number of results to return

        Returns:
            List of dicts with text, source, and similarity score
        """
        if not self.is_indexed:
            return [{"error": "No index loaded. Call index_documents() or load_index() first."}]

        # Convert query to embedding
        query_embedding = self.embedder.encode_text(query)

        # Search vector DB
        results = self.vector_db.search(query_embedding, top_k=top_k)

        # Format results
        formatted_results = []
        for result in results:
            formatted_results.append({
                "text": result["metadata"]["text"],
                "source": result["metadata"]["source"],
                "similarity": result["similarity"]
            })

        return formatted_results

    def retrieve_as_context(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve chunks and format them as context for an LLM prompt.

        Args:
            query: User's question
            top_k: Number of chunks to include

        Returns:
            Formatted string of retrieved context
        """
        results = self.retrieve(query, top_k)

        if "error" in results[0]:
            return results[0]["error"]

        context = "=== Retrieved QA Knowledge ===\n\n"
        for i, result in enumerate(results, 1):
            context += f"[{i}] From {result['source']} (similarity: {result['similarity']:.2f}):\n"
            context += f"{result['text']}\n\n"

        return context


# Example usage and testing
if __name__ == "__main__":
    # Initialize retriever
    retriever = RAGRetriever()

    # Index all documents in data/ folder
    retriever.index_documents("data")

    # Test retrieval
    query = "How do I fix wait problems in Selenium?"
    print(f"\nQuery: {query}\n")

    context = retriever.retrieve_as_context(query, top_k=3)
    print(context)