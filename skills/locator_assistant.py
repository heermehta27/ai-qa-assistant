import textwrap
import requests
from rag.retriever import RAGRetriever

class LocatorAssistant:
    def __init__(self, api_key: str, use_rag: bool = True):
        """Initialize with NVIDIA API key and optional RAG."""
        self.api_key = api_key
        self.api_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "meta/llama-3.3-70b-instruct"
        self.use_rag = use_rag

        if use_rag:
            self.retriever = RAGRetriever()
            self._ensure_indexed()
        else:
            self.retriever = None

    def _ensure_indexed(self):
        """Check if index exists, if not, build it from data files."""
        try:
            self.retriever.load_index()
            print("[OK] RAG index loaded successfully for Locator Analyzer!")
        except Exception as e:
            print("Building RAG index from data files...")
            self.retriever.index_documents("data")
            print("[OK] RAG index built and ready!")

    def get_prompt(self, retrieved_context: str = "") -> str:
        """Return the system prompt for locator stability analysis."""
        base_prompt = textwrap.dedent("""\
            You are an expert Selenium QA engineer. Analyze the user's locator and provide a stability assessment. Your response MUST
            follow this EXACT structure. Do not omit any section.

            ## Locator Analysis
            [Brief description of what the locator targets]

            ## Issues
            - [Issue 1]
            - [Issue 2]
            - [Issue 3]


            ## Code Solutions
            You MUST provide exactly 2 DIFFERENT, COMPLETE, and VALID Python code snippets.
            They must use DIFFERENT strategies (e.g., one CSS Selector, one XPath).
            Do NOT write text descriptions. Do NOT use placeholders like 'your-locator-here'.
            Use this EXACT format with REAL locators:

            ### Option 1:
            ```python
            driver.find_element(By.CSS_SELECTOR, ".product-list button")
            ```

            ### Option 2:
            ```python
            driver.find_element(By.XPATH, "//button[@data-testid='add-to-cart']")
            ```

            ## Best Practices
            - [Practice 1]
            - [Practice 2]
            - [Practice 3]

            IMPORTANT RULES:
            1. You MUST include TWO separate ```python blocks under "## Code Solutions".
            2. Option 1 must be a CSS Selector.
            3. Option 2 must be an XPath.
            4. Do NOT skip either option.
            5. Do NOT write "Use data-testid" as text. Write the actual code.
            6. Do NOT use placeholders like 'your-locator' or '[data-testid='. Use REAL values like '[data-testid="add-to-cart"]'.
            7. Ensure both options are complete, valid Python code with closing quotes and parentheses.""")

        if retrieved_context:
            base_prompt += textwrap.dedent(f"""\
                
                Additional Context (Use this to improve your answer):

                {retrieved_context}
                """)
        return base_prompt

    def analyze(self, user_input: str) -> str:
        """Analyze locator stability with RAG."""
        # Step 1: Retrieve relevant context if RAG is enabled
        retrieved_context = ""
        if self.use_rag and self.retriever:
            retrieved_context = self.retriever.retrieve_as_context(user_input, top_k=3)

        # Step 2: Build the prompt with context
        system_prompt = self.get_prompt(retrieved_context)
        full_prompt = f"{system_prompt}\n\nUser's Locator Input:\n{user_input}"

        # Step 3: Call NVIDIA API
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a senior Selenium engineer. You MUST output TWO distinct valid Python code snippets. Follow the format exactly. Do not skip sections."
                },
                {"role": "user", "content": full_prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 1500,
            "top_p": 0.9
        }

        try:
            response = requests.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            initial_output = response.json()["choices"][0]["message"]["content"]

            # Step 4: Reflection (Double-check output)
            from skills.reflector import Reflector
            reflector = Reflector(self.api_key)
            final_output = reflector.reflect(user_input, initial_output, skill_type="analyzer")

            return final_output
        except Exception as e:
            error_msg = str(e)
            if "API key" in error_msg or "unauthorized" in error_msg.lower():
                return "## Error\nYour NVIDIA API key is invalid."
            elif "quota" in error_msg.lower():
                return "## Error\nAPI quota limit reached."
            else:
                return f"## Error\n{error_msg}"