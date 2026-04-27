import streamlit as st
import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI QA Assistant",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 AI QA Assistant with RAG")
st.markdown("Your intelligent partner for Selenium debugging and locator analysis.")

# Sidebar for API key input
st.sidebar.header("⚙️ Settings")
api_key = os.getenv("NVIDIA_API_KEY")

# If not in environment, allow manual input in sidebar
if not api_key:
    api_key = st.sidebar.text_input("Enter NVIDIA API Key:", type="password")

# Sidebar for skill selection
st.sidebar.header("Select Skill")
skill = st.sidebar.selectbox(
    "Choose an AI skill:",
    [
        "Select a skill...",
        "Selenium Debugger",
        "Locator Stability Analyzer"
    ]
)

# Main content area
st.markdown("---")

if skill == "Select a skill...":
    st.info("👈 Please select a skill from the sidebar to get started!")

elif skill == "Selenium Debugger":
    st.header("🔍 Selenium Debugger")
    st.write("Paste your Selenium code and describe the issue.")
    user_input = st.text_area(
        "Enter your code or describe your problem:",
        height=200,
        placeholder="Example: My Selenium script fails to find elements using XPath '//div[@class=\"product\"]'. I get NoSuchElementException..."
    )

    if st.button("🔍 Debug My Code"):
        if not api_key:
            st.error("⚠️ Please enter your NVIDIA API Key in the sidebar first!")
        elif not user_input.strip():
            st.warning("⚠️ Please enter some code or describe your problem.")
        else:
            from skills.selenium_debugger import SeleniumDebugger
            with st.spinner("🤖 Analyzing with RAG..."):
                debugger = SeleniumDebugger(api_key, use_rag=True)
                response = debugger.debug(user_input)

                # Display the results
                st.markdown("### 📋 Analysis & Solutions")
                
                # Split by headers (supporting both # and ##)
                import re
                # Split by '## ' headers specifically to avoid splitting on code comments (#)
                sections = re.split(r'\n##\s+', "\n" + response)
                
                found_sections = False
                for section in sections:
                    section = section.strip()
                    if not section:
                        continue
                    
                    lines = section.split("\n")
                    title = lines[0].strip().lower()
                    content = "\n".join(lines[1:]).strip()

                    if title == "error":
                        st.error(content)
                        found_sections = True
                        continue

                    if not content:
                        continue

                    # Skip internal headers
                    if "issue summary" in title or "issue type" in title:
                        continue

                    if "detected pattern" in title or "pattern" in title:
                        st.markdown(f"**🔍 Pattern:** {content}")
                        found_sections = True
                    elif "root causes" in title:
                        st.markdown(f"**🚨 Root Causes:**")
                        st.markdown(content)
                        found_sections = True
                    elif "fix" in title and title != "best practices":
                        st.success(f"**✅ Fix:** {content}")
                        found_sections = True
                    elif "improved code" in title or "code" in title:
                        # Extract ALL code blocks and join them (more lenient regex)
                        code_blocks = re.findall(r'```(?:python)?\s*(.*?)\s*```', content, re.DOTALL)
                        if code_blocks:
                            full_code = "\n\n".join([b.strip() for b in code_blocks])
                            st.code(full_code, language="python")
                            found_sections = True
                        elif "#" in content or "driver" in content:
                             # Fallback if no code blocks but it clearly contains code
                             st.code(content.strip(), language="python")
                             found_sections = True
                    elif "best practices" in title:
                        st.markdown(f"**💡 Best Practices:**")
                        st.markdown(content)
                        found_sections = True
                    else:
                        # FAIL-SAFE: If the section wasn't recognized but contains a code block, show it anyway!
                        code_blocks = re.findall(r'```(?:python)?\s*(.*?)\s*```', content, re.DOTALL)
                        if code_blocks:
                            st.markdown(f"**📝 {title.title()}:**")
                            full_code = "\n\n".join([b.strip() for b in code_blocks])
                            st.code(full_code, language="python")
                            found_sections = True

                # If no structured sections found, show raw response
                if not found_sections:
                    st.markdown(response)

elif skill == "Locator Stability Analyzer":
    st.header("📍 Locator Stability Analyzer")
    st.write("Analyze your element locators for stability and maintainability.")
    user_input = st.text_area(
        "Enter your locator or describe your strategy:",
        height=200,
        placeholder="Example: driver.find_element(By.XPATH, \"//div[@class='container'][2]/ul/li[3]/a\")"
    )
    if st.button("🔍 Analyze Locators"):
        if not api_key:
            st.error("⚠️ Please enter your NVIDIA API Key in the sidebar first!")
        elif not user_input.strip():
            st.warning("⚠️ Please enter a locator or describe your strategy.")
        else:
            from skills.locator_assistant import LocatorAssistant
            import re
            with st.spinner("🤖 Analyzing with RAG..."):
                assistant = LocatorAssistant(api_key, use_rag=True)
                response = assistant.analyze(user_input)
                
                st.markdown("### 📋 Analysis & Recommendations")

                # 1. Parse and display standard sections
                # Split by '## ' headers
                sections = re.split(r'\n##\s+', "\n" + response)
                
                found_sections = False
                for section in sections:
                    section = section.strip()
                    if not section:
                        continue
                    
                    lines = section.split("\n")
                    title = lines[0].strip().lower()
                    content = "\n".join(lines[1:]).strip()

                    if title == "error":
                        st.error(content)
                        found_sections = True
                        continue

                    if not content:
                        continue

                    if "locator analysis" in title:
                        continue
                    elif "issues" in title:
                        st.markdown(f"**⚠️ Issues:**")
                        st.markdown(content)
                        found_sections = True
                    elif "best practices" in title:
                        st.markdown(f"**💡 Best Practices:**")
                        st.markdown(content)
                        found_sections = True

                # 2. ROBUST CODE EXTRACTION
                st.markdown("### 📋 Suggested Locators")
                
                # Regex for COMPLETE driver.find_element(...)
                pattern_full = r'driver\.find_element\s*\(\s*(By\.\w+)\s*,\s*["\']([^"\']+)["\']\s*\)'
                matches_full = re.findall(pattern_full, response)

                if matches_full:
                    for i, (by_type, locator) in enumerate(matches_full, 1):
                        if len(locator) > 3:
                            st.markdown(f"**Option {i}:**")
                            st.code(f"driver.find_element({by_type}, '{locator}')", language="python")
                    found_sections = True
                else:
                    # Fallback for manual code blocks
                    code_blocks = re.findall(r'```python\n(.*?)\n```', response, re.DOTALL)
                    if code_blocks:
                        for i, block in enumerate(code_blocks, 1):
                            st.markdown(f"**Option {i}:**")
                            st.code(block.strip(), language="python")
                        found_sections = True

                if not found_sections:
                    st.markdown(response)

# Footer
st.markdown("---")
st.caption("Built with Streamlit, RAG, and NVIDIA AI")