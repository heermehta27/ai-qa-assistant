import re

class DocumentChunker:
    """
    Splits large documents into smaller, manageable chunks.

    Why chunking is needed:
    - LLMs have token limits (can't process entire books at once)
    - Smaller chunks = more precise retrieval
    - Easier to find exactly what's relevant
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize chunker with size settings.

        Args:
            chunk_size: Maximum characters per chunk (default: 500)
            chunk_overlap: Characters to overlap between chunks (default: 50)
                          Overlap ensures context isn't lost at chunk boundaries
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_by_section(self, text: str, section_delimiter: str = "\n\n") -> list:
        """
        Split text by natural section delimiters (like paragraphs).

        Args:
            text: Full document text
            section_delimiter: How sections are separated (default: double newline)

        Returns:
            List of text chunks
        """
        # Split by sections first
        sections = text.split(section_delimiter)
        chunks = []
        current_chunk = ""

        for section in sections:
            # If adding this section exceeds chunk size, save current chunk
            if len(current_chunk) + len(section) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = section
            else:
                # Add section to current chunk
                if current_chunk:
                    current_chunk += section_delimiter + section
                else:
                    current_chunk = section

        # Don't forget the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def chunk_by_characters(self, text: str) -> list:
        """
        Split text into fixed-size character chunks with overlap.

        Use this when text has no natural section breaks.

        Args:
            text: Full document text

        Returns:
            List of character-based chunks
        """
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap  # Overlap ensures context continuity

        return chunks

    def chunk_document(self, text: str, use_sections: bool = True) -> list:
        """
        Main method to chunk a document intelligently.

        Args:
            text: Full document text
            use_sections: If True, try section-based chunking first

        Returns:
            List of text chunks
        """
        if use_sections:
            # Try section-based chunking first (preserves meaning better)
            chunks = self.chunk_by_section(text)
            # If chunks are still too large, fall back to character-based
            final_chunks = []
            for chunk in chunks:
                if len(chunk) > self.chunk_size:
                    final_chunks.extend(self.chunk_by_characters(chunk))
                else:
                    final_chunks.append(chunk)
            return final_chunks
        else:
            return self.chunk_by_characters(text)


# Example usage and testing
if __name__ == "__main__":
    # Sample text to test
    sample_text = """
    SELENIUM COMMON ISSUES AND SOLUTIONS

    1. WAIT PROBLEMS
    - Always use Explicit Waits (WebDriverWait) instead of implicit waits
    - Common wait conditions: element_to_be_clickable, visibility_of_element_located
    - Never use time.sleep() in production tests

    2. STALE ELEMENT REFERENCE
    - Happens when the DOM refreshes and your element reference becomes invalid
    - Solution: Re-find the element or use retry logic
    - Use WebDriverWait with expected_conditions

    3. FRAGILE LOCATORS
    - Avoid absolute XPath like: /html/body/div[2]/div[3]/button
    - Avoid index-based locators: //div[2]/ul/li[3]
    - Prefer: data-testid, stable IDs, or relative XPath
    """

    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.chunk_document(sample_text)

    print(f"Created {len(chunks)} chunks:\n")
    for i, chunk in enumerate(chunks, 1):
        print(f"--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()