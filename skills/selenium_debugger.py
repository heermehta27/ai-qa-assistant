import requests
import os
import sys

# Add parent directory to path so we can import rag modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class SeleniumDebugger:
    def __init__(self, api_key: str, use_rag: bool = True):
        """
        Initialize with NVIDIA API key and optional RAG.

        Args:
            api_key: NVIDIA API key
            use_rag: Whether to use RAG (default: True)
        """
        self.api_key = api_key
        self.api_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "meta/llama-3.3-70b-instruct"
        self.use_rag = use_rag

        # Initialize RAG retriever if enabled
        if use_rag:
            from rag.retriever import RAGRetriever
            self.retriever = RAGRetriever()
            self._ensure_indexed()
        else:
            self.retriever = None

    def _ensure_indexed(self):
        """Check if index exists, if not, build it from data files."""
        try:
            # Try to load existing index
            self.retriever.load_index()
            print("[OK] RAG index loaded successfully!")
        except Exception as e:
            # If no index exists, build it from data/ folder
            print("Building RAG index from data files...")
            self.retriever.index_documents("data")
            print("[OK] RAG index built and ready!")

    def get_prompt(self, retrieved_context: str = "") -> str:
        """
        Return the system prompt for Selenium debugging.

        Args:
            retrieved_context: Context retrieved from RAG (if any)
        """
        base_prompt = """You are an expert Selenium QA engineer with 10 years of experience.
Analyze the user's Selenium code or error and provide a structured response.
Your response MUST follow this exact format with these section headers (use ## for headers):

## Issue Summary
[One sentence summary of the main problem]

## Issue Type
[Categorize as one: Locator Issue | Timing Issue | Element Interaction Issue | WebDriver Setup Issue | Other]

## Detected Pattern
[Identify the specific problematic pattern in the code]

## Root Causes
- [Cause 1]
- [Cause 2]
- [Cause 3]

## Fix
[Explain the fix clearly in 2-3 sentences]

## Improved Code
```python
# Your corrected code here with comments explaining changes
```

## Best Practices
- [Practice 1]
- [Practice 2]
- [Practice 3]

Be concise and actionable. Focus on practical solutions that work in real projects.
If the user provided a text description instead of code, you MUST still provide a COMPLETE, working code example in the '## Improved Code' section.
CRITICAL: The '## Improved Code' section is the most important part of your response. Never omit it."""

        # Add retrieved context if available
        if retrieved_context:
            base_prompt += f"""
ADDITIONAL CONTEXT (from QA Knowledge Base)

Use this information to enhance your answer. If the retrieved context is relevant,
incorporate it into your response. If not relevant, rely on your general knowledge.

{retrieved_context}
"""
        return base_prompt

    def debug(self, user_input: str) -> str:
        """
        Analyze Selenium code/issues and return structured response with RAG support.

        Args:
            user_input: The Selenium code or error description

        Returns:
            Structured analysis response
        """
        # Step 1: Retrieve relevant context if RAG is enabled
        retrieved_context = ""
        if self.use_rag and self.retriever:
            retrieved_context = self.retriever.retrieve_as_context(user_input, top_k=3)

        # Step 2: Build the prompt with context
        system_prompt = self.get_prompt(retrieved_context)
        full_prompt = f"{system_prompt}\n\nUser's Selenium issue:\n{user_input}"

        # Step 3: Call NVIDIA API
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a senior Selenium QA engineer. Use the provided context to give accurate, practical advice."},
                {"role": "user", "content": full_prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 2048,
            "top_p": 0.7
        }

        try:
            response = requests.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            result = response.json()
            initial_output = result["choices"][0]["message"]["content"]

            # Step 4: Reflection (Double-check output)
            from skills.reflector import Reflector
            reflector = Reflector(self.api_key)
            final_output = reflector.reflect(user_input, initial_output, skill_type="debugger")
            
            return final_output

        except Exception as e:
            error_msg = str(e)
            if "API key" in error_msg or "unauthorized" in error_msg.lower():
                return """## Error
Your NVIDIA API key is incorrect or invalid. Please check your key in the sidebar.
Get a valid API key from: https://build.nvidia.com/explore/discover"""
            elif "quota" in error_msg.lower() or "rate limit" in error_msg.lower():
                return """## Error
You've reached your API quota limit. Please wait a moment and try again.
Check your usage at: https://build.nvidia.com"""
            elif "model" in error_msg.lower():
                return f"""## Error
The model '{self.model}' is not available or you don't have access.
Try changing to 'meta/llama-3.1-8b-instruct' in the code.
Error details: {error_msg}"""
            else:
                return f"""## Error
An unexpected error occurred: {error_msg}
Please try again or check your API key and internet connection."""