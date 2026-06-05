# PromptForge — Multi-Mode AI Assistant 🚀

PromptForge is a Python-based Gradio web application featuring 4 selectable AI personas. Each mode utilizes a specialized system prompt, custom few-shot conversational context injections, and localized data rendering routines.

This project was built to satisfy the structural design requirements of the **GenAI Mini-Project (Week 1)**.

---

##  Homework Rubric Compliance

* **4 Distinct Personas (Step 2):** Configured with tailored `system_prompt`, `few_shot_examples`, and explicit `output_format` tokens (`text` or `json`).
    * *Technical Explainer:* Clear, jargon-free explanations.
    * *Debate Coach:* Argues both sides of any question with core rebuttals.
    * *Code Reviewer:* Strictly produces JSON output describing code quality profiles.
    * *Creative Writer:* Vivid narrative storytelling style.
* **Few-Shot Context Injection (Step 3):** Uses a robust prepending engine to feed historical examples directly into the message array before the primary user queries run.
* **Streaming Responses (Step 4):** Leverages `stream=True` via the Groq SDK to yield token-by-token processing on text-based targets.
* **Advanced Gradio UI Layout (Step 5):** Features a structured interface built via `gr.Blocks()`, incorporating an interactive `gr.Dropdown` menu, a `gr.Slider` for temperature (bounded `0.0` - `1.5`), and an expandable `gr.Accordion("Active System Prompt")`.
* **Structural JSON Extraction (Step 6):** Intercepts raw inference files from the *Code Reviewer*, cleanly runs them through a `json.loads()` validation framework, and renders clean Markdown tables/bullet outputs directly in the chat window.

---

## 🛠️ Prerequisites & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/genai-soc-2026.git](https://github.com/yourusername/genai-soc-2026.git)
cd genai-soc-2026/week1-promptforge
2. Install Dependencies
Ensure you have Python 3.9+ installed, then install the required core packages:

Bash
pip install -r requirements.txt
3. Environment Setups
Create a file named .env in your root directory and map your private API key string:

Code snippet
GROQ_API_KEY=your_actual_groq_api_key_here
(Reference .env.example inside the directory for layout configurations).

🚀 Running the Application
Execute the main program script to start your local web server:

Bash
python app.py
Open your web browser and navigate to http://127.0.0.1:7860.

---> Persona Showcases & Screenshots
---> Student Notice: Per Step 7 guidelines, replace the placeholder paths below with real local screenshots of each distinctive operational mode running on your computer before turning the assignment in!

1. Technical Explainer Mode
Displays clear, jargon-free tech breakdowns using streaming responses.

2. Debate Coach Mode
Provides balanced pros and cons arguments for given prompts.

3. Code Reviewer Mode
Intercepts and evaluates code structures, displaying processed Markdown data directly inside the chat wrapper instead of ugly raw JSON strings.

4. Creative Writer Mode
Generates storytelling prose with high narrative fluency.

----> Project Structure
├── week1-promptforge/
│   ├── app.py              # Main application source code
│   ├── requirements.txt    # Application package dependencies 
│   ├── .env.example        # Reference file for environment variables
│   └── README.md           # Project documentation and submission report