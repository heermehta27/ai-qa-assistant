# 🤖 AI QA RAG Assistant

An intelligent, RAG-powered assistant designed to help QA engineers build more stable automation and debug Selenium issues faster. This tool combines the power of Large Language Models (LLMs) with a curated knowledge base of automation best practices.

## 🚀 Features

### 🔍 Selenium Debugger
- **Root Cause Analysis**: Paste your failing code or stack trace to identify exactly why it's failing.
- **Automated Fixes**: Get corrected code snippets that implement robust patterns like explicit waits.
- **Best Practice Guidance**: Learn the "why" behind the fix to improve your coding skills.

### 📍 Locator Stability Analyzer
- **Fragility Detection**: Identifies brittle locators (e.g., long absolute XPaths) that are likely to break.
- **Robust Suggestions**: Recommends stable alternatives using data attributes, IDs, or semantic selectors.
- **Maintainability Rating**: Get instant feedback on how easy your locators will be to maintain over time.

### 🧠 RAG (Retrieval-Augmented Generation)
- **Local Knowledge Base**: Responses are grounded in actual documentation and best practices stored in the `data/` directory.
- **Semantic Search**: Uses FAISS and Sentence-Transformers to find the most relevant context for your specific problem.

### 🛡️ Reflection Agent
- **Double-Check Logic**: A secondary "Architect" agent reviews every response before you see it.
- **Quality Control**: Ensures code syntax is perfect, formatting is consistent, and advice follows senior-level standards.
- **Auto-Correction**: Automatically fixes hallucinations or formatting errors in the initial AI draft.

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **LLM**: NVIDIA Nemotron-70B (High-efficiency reasoning)
- **Vector Database**: [FAISS](https://github.com/facebookresearch/faiss)
- **Embeddings**: [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- **Language**: Python 3.9+

## 📥 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/ai-qa-rag-assistant.git
   cd ai-qa-rag-assistant
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your API Key**:
   Open `app.py` and ensure your NVIDIA API Key is configured in the sidebar (or set it via environment variables).

## 🎮 Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Select a Skill**: Use the sidebar to choose between the **Selenium Debugger** or **Locator Stability Analyzer**.
3. **Input your code/locator**: Paste your Selenium snippet or the element locator you want to analyze.
4. **Get Insights**: Review the AI-generated analysis, fixes, and recommendations.

## 📂 Project Structure

- `app.py`: Main Streamlit application entry point.
- `skills/`: Modular AI logic for different QA tasks.
  - `selenium_debugger.py`: Logic for analyzing and fixing Selenium code.
  - `locator_assistant.py`: Logic for analyzing element locators.
- `rag/`: The Retrieval-Augmented Generation engine.
  - `vectordb.py`: FAISS index management.
  - `embedder.py`: Text-to-vector conversion.
  - `retriever.py`: Context retrieval logic.
- `data/`: The "Brain" of the assistant (text files with best practices).
- `prompts/`: Structured prompt templates for consistent AI output.

## 💡 Best Practices for RAG
To improve the assistant's knowledge, simply add more `.txt` or `.md` files to the `data/` directory and re-index the vector database. This allows the tool to grow with your team's specific standards and framework requirements.

---
Built with ❤️ for the QA Community.
