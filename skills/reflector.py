import requests
import textwrap

class Reflector:
    """
    An agent that reviews and improves the output of other AI skills.
    
    The Reflector ensures that:
    1. The code is syntactically correct.
    2. The formatting matches the requested structure.
    3. The logic follows Selenium best practices.
    4. The response is grounded in the retrieved context.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.api_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        self.model = "meta/llama-3.3-70b-instruct"

    def reflect(self, user_query: str, initial_response: str, skill_type: str) -> str:
        """
        Review the initial response and return a refined, higher-quality version.
        
        Args:
            user_query: The original question from the user.
            initial_response: The first draft from the AI.
            skill_type: 'debugger' or 'analyzer' to guide the reflection logic.
        """
        reflection_prompt = textwrap.dedent(f"""\
            You are a Senior QA Automation Architect. Your job is to peer-review the output of a junior AI assistant.
            
            ORIGINAL USER QUERY:
            {user_query}
            
            INITIAL AI RESPONSE:
            {initial_response}
            
            CRITICAL REVIEW TASK:
            1. Check if the code snippets are complete and use correct Selenium syntax (e.g., By.CSS_SELECTOR, By.XPATH).
            2. Verify if the 'Root Causes' or 'Issues' identified are actually logical based on the code provided.
            3. Ensure the formatting follows the ## Header structure strictly.
            4. If the response is already perfect, return it exactly as is.
            5. If there are errors, hallucinated locators, or missing sections, REWRITE the entire response to be perfect.
            6. You MUST ensure code sections contain valid, complete code blocks (```python ... ```).
            7. Ensure every section starts with a '## ' header.
            
            SPECIFIC SKILL RULES ({skill_type}):
            {self._get_skill_rules(skill_type)}
            
            Return ONLY the final, polished, and corrected version of the response. Do not include your own thoughts or "Here is the refined version". Just the final content.
            """)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a perfectionist QA Architect. You fix errors in Selenium code and documentation."},
                {"role": "user", "content": reflection_prompt}
            ],
            "temperature": 0.1, # Low temperature for consistency
            "max_tokens": 2048
        }

        try:
            response = requests.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception:
            # If reflection fails, fallback to the initial response
            return initial_response

    def _get_skill_rules(self, skill_type: str) -> str:
        if skill_type == "debugger":
            return """
            - Must have headers: ## Issue Summary, ## Issue Type, ## Detected Pattern, ## Root Causes, ## Fix, ## Improved Code, ## Best Practices.
            - Improved Code must be in a ```python block.
            """
        elif skill_type == "analyzer":
            return """
            - Must have headers: ## Locator Analysis, ## Issues, ## Code Solutions.
            - Must provide EXACTLY 2 code snippets (CSS and XPath) under ## Code Solutions.
            - Code snippets must be complete: driver.find_element(By.XXX, '...')
            """
        return ""
