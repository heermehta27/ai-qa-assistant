from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    """
    Converts text into numerical embeddings (vectors).

    What are embeddings?
    - Embeddings are lists of numbers that represent text meaning
    - Similar text = similar numbers (vectors are close in space)
    - Example: "cat" → [0.2, 0.8, 0.1, 0.9, ...] (512 or 768 numbers)
    - AI can mathematically compare embeddings to find similar text

    Why we need embeddings:
    - Computers can't understand "similar meaning" directly
    - Embeddings turn meaning into math we can compare
    - Enables semantic search (finding related content, not just keywords)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize with a pre-trained sentence transformer model.

        Args:
            model_name: HuggingFace model for generating embeddings
                       "all-MiniLM-L6-v2" is fast and accurate for search
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Embedding model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """
        Convert a single text to an embedding vector.

        Args:
            text: The text to embed

        Returns:
            Numpy array of numbers (the embedding vector)
        """
        embedding = self.model.encode(text)
        return embedding

    def encode_texts(self, texts: list) -> np.ndarray:
        """
        Convert multiple texts to embeddings (batch processing).

        Args:
            texts: List of texts to embed

        Returns:
            2D numpy array where each row is an embedding vector
        """
        embeddings = self.model.encode(texts)
        return embeddings

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings (number of values per vector).

        Returns:
            Integer dimension (e.g., 384 for all-MiniLM-L6-v2)
        """
        return self.model.get_sentence_embedding_dimension()


# Example usage and testing
if __name__ == "__main__":
    embedder = Embedder()

    # Test with similar and different texts
    texts = [
        "Selenium wait problems can be solved with WebDriverWait",
        "Using time.sleep() is bad practice in automation",
        "How do I fix NoSuchElementException?",
        "Python is a programming language",
        "WebDriverWait element_to_be_clickable example"
    ]

    embeddings = embedder.encode_texts(texts)

    print(f"Embedding dimension: {embedder.get_embedding_dimension()}")
    print(f"Generated {len(embeddings)} embeddings\n")

    # Show that similar texts have similar embeddings
    print("First 10 values of each embedding:")
    for i, (text, emb) in enumerate(zip(texts, embeddings)):
        print(f"{i+1}. {text[:50]}... → {emb[:10].round(3)}")