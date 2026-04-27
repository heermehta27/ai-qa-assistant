import faiss
import numpy as np
import pickle
import os

class VectorDatabase:
    """
    Stores embeddings and enables fast similarity search.

    What is a Vector Database?
    - A special database optimized for storing and searching embeddings
    - Regular database: "Find documents with 'Selenium' in them"
    - Vector DB: "Find documents about 'element not found errors'" (semantic search)

    How FAISS works:
    - FAISS = Facebook AI Similarity Search
    - Indexes embeddings for fast nearest-neighbor search
    - Given a query vector, finds the most similar stored vectors
    """

    def __init__(self, embedding_dim: int = 384, index_path: str = "rag/vector_index.faiss"):
        """
        Initialize the vector database.

        Args:
            embedding_dim: Dimension of embedding vectors (384 for all-MiniLM-L6-v2)
            index_path: File path to save/load the index
        """
        self.index_path = index_path
        self.metadata_path = index_path.replace(".faiss", "_metadata.pkl")

        # Create FAISS index (IndexFlatL2 = exact nearest neighbor search)
        self.index = faiss.IndexFlatL2(embedding_dim)

        # Store metadata (original text, source file, chunk id)
        self.metadata = []

        print(f"Vector Database initialized (embedding dim: {embedding_dim})")

    def add_embeddings(self, embeddings: np.ndarray, metadata_list: list):
        """
        Add embeddings and their metadata to the index.

        Args:
            embeddings: 2D numpy array of shape (n_samples, embedding_dim)
            metadata_list: List of dicts with metadata for each embedding
                          Example: [{"text": "...", "source": "selenium_notes.txt", "chunk_id": 1}, ...]
        """
        # Convert to float32 (FAISS requirement)
        embeddings = embeddings.astype(np.float32)

        # Add to FAISS index
        start_idx = self.index.ntotal  # Current number of vectors
        self.index.add(embeddings)

        # Add metadata
        for i, meta in enumerate(metadata_list):
            meta["chunk_id"] = start_idx + i
            meta["embedding_index"] = start_idx + i
            self.metadata.append(meta)

        print(f"Added {len(embeddings)} vectors to index (total: {self.index.ntotal})")

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list:
        """
        Find the most similar embeddings to a query.

        Args:
            query_embedding: The query vector (1D array)
            top_k: Number of results to return (default: 3)

        Returns:
            List of tuples: (similarity_score, metadata) sorted by similarity
        """
        # Convert to float32 and reshape
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        # Search the index
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

        # Build results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):  # Valid index
                # Lower distance = more similar (FAISS uses L2 distance)
                similarity = 1 / (1 + dist)  # Convert to similarity score (0-1)
                results.append({
                    "similarity": float(similarity),
                    "distance": float(dist),
                    "metadata": self.metadata[idx]
                })

        return results

    def save(self):
        """Save the index and metadata to disk."""
        # Save FAISS index
        faiss.write_index(self.index, self.index_path)

        # Save metadata
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"Vector Database saved to {self.index_path}")

    def load(self):
        """Load the index and metadata from disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            # Load FAISS index
            self.index = faiss.read_index(self.index_path)

            # Load metadata
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)

            print(f"Vector Database loaded from {self.index_path}")
            print(f"Total vectors: {self.index.ntotal}")
        else:
            print(f"Warning: No saved index found at {self.index_path}")

    def clear(self):
        """Clear all data from the index."""
        self.index = faiss.IndexFlatL2(self.index.ntotal if hasattr(self.index, 'd') else 384)
        self.metadata = []
        print("Vector Database cleared")


# Example usage and testing
if __name__ == "__main__":
    # Create sample embeddings
    embeddings = np.array([
        [0.1, 0.2, 0.3, 0.4],
        [0.9, 0.8, 0.7, 0.6],
        [0.15, 0.25, 0.35, 0.45],  # Similar to first
        [0.85, 0.75, 0.65, 0.55],  # Similar to second
    ], dtype=np.float32)

    metadata = [
        {"text": "Selenium wait problems", "source": "notes.txt"},
        {"text": "Python programming", "source": "notes.txt"},
        {"text": "WebDriverWait examples", "source": "notes.txt"},
        {"text": "Python functions", "source": "notes.txt"},
    ]

    # Create and populate database
    db = VectorDatabase(embedding_dim=4)
    db.add_embeddings(embeddings, metadata)

    # Search for something similar to first embedding
    query = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    results = db.search(query, top_k=2)

    print("Search results:")
    for i, result in enumerate(results, 1):
        print(f"{i}. Similarity: {result['similarity']:.3f} - {result['metadata']['text']}")