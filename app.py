import os
import json
import gradio as gr
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

User = Groq(api_key=os.getenv("GROQ_API_KEY"))

PERSONAS = {
    "Technical Explainer": {
        "system_prompt": "You are an expert teacher. Explain technical concepts clearly with examples, jargon-free.",
        "output_format": "text",
        "few_shot_examples": [
            ("What is recursion?", "Recursion is a function calling itself until a base condition is met.")
        ]
    },
    "Debate Coach": {
        "system_prompt": "You are a debate coach. Provide arguments, counterarguments, and rebuttals for both sides of any question.",
        "output_format": "text",
        "few_shot_examples": [
            ("Should homework be banned?", "Arguments For: Less stress. Arguments Against: Less practice.")
        ]
    },
    "Code Reviewer": {
        "system_prompt": (
            "You are an expert code reviewer. Always return valid JSON only. "
            "Do not include any markdown wrappers like ```json in your raw output.\n"
            "Format:\n{\n  \"issues\": [],\n  \"suggestions\": [],\n  \"severity\": \"low\"\n}"
        ),
        "output_format": "json",
        "few_shot_examples": [
            (
                "print('Hello')", 
                "{\n  \"issues\":[\"No issue found\"],\n  \"suggestions\":[\"Add comments if needed\"],\n  \"severity\":\"low\"\n}"
            )
        ]
    },
    "Creative Writer": {
        "system_prompt": "You are a creative storyteller who writes vivid and engaging content in a narrative style.",
        "output_format": "text",
        "few_shot_examples": [
            ("Write about a dragon", "A silver dragon soared above the clouds, its scales catching the morning sun...")
        ]
    }
}

def build_messages(message, history, persona_name):
    persona = PERSONAS[persona_name]
    
    messages = [
        {"role": "system", "content": persona["system_prompt"]}
    ]
    
    # Prepend few-shot context
    for user_example, assistant_example in persona["few_shot_examples"]:
        messages.append({"role": "user", "content": user_example})
        messages.append({"role": "assistant", "content": assistant_example})
        
    # Append historical logs dynamically (Handles Gradio 4 list of lists format)
    for user_msg, assistant_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            # If it's a code review markdown preview, we strip it back out or leave it 
            messages.append({"role": "assistant", "content": assistant_msg})
            
    # Add current user prompt
    messages.append({"role": "user", "content": message})
    return messages

# 3. JSON parsing fallback mechanics for Code Reviewer (Step 6)
def format_code_review(content):
    try:
        # Strip potential markdown fence strings if the LLM hallucinated them
        clean_content = content.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_content)
        
        output = f"# 🛠️ Code Review Report\n\n"
        output += f"### ⚠️ Severity Level\n`{data.get('severity', 'unknown').upper()}`\n\n"
        
        output += "### 🔍 Issues Found\n"
        issues = data.get("issues", [])
        if issues:
            for issue in issues:
                output += f"- {issue}\n"
        else:
            output += "- No major issues detected.\n"
            
        output += "\n### 💡 Suggestions\n"
        suggestions = data.get("suggestions", [])
        if suggestions:
            for suggestion in suggestions:
                output += f"- {suggestion}\n"
        else:
            output += "- No suggestions required.\n"
            
        return output
    except Exception:
        # Warning fall-back text for raw JSON parse errors
        return f" **Warning: Failed to parse structural JSON from assistant.**\n\n### Raw Output:\n{content}"

def respond(message, history, persona_name, temperature_value):
    messages = build_messages(message, history, persona_name)
    persona = PERSONAS[persona_name]
    
    # Check if we expect standard streaming text or non-streamed structural JSON
    if persona["output_format"] == "json":
        # JSON patterns usually require full responses before evaluation
        response = User.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=temperature_value,
            stream=False
        )
        raw_content = response.choices[0].message.content
        yield format_code_review(raw_content)
    else:
        # Implement streaming response processing (Step 4)
        stream = User.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=temperature_value,
            stream=True
        )
        
        partial_response = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                partial_response += delta
                yield partial_response

with gr.Blocks(title="PromptForge") as demo:
    gr.Markdown("# PromptForge — Multi-Mode AI Assistant")
    
    with gr.Row():
        persona = gr.Dropdown(
            choices=list(PERSONAS.keys()),
            value="Technical Explainer",
            label="Select AI Persona"
        )
        temperature = gr.Slider(
            minimum=0.0,
            maximum=1.5, # Rubric requests bounds up to 1.5
            value=0.7,
            step=0.1,
            label="Temperature Control"
        )
        
    with gr.Accordion("Active System Prompt", open=False):
        prompt_display = gr.Markdown(PERSONAS["Technical Explainer"]["system_prompt"])
        
    def update_prompt(selected):
        return PERSONAS[selected]["system_prompt"]
        
    persona.change(
        update_prompt,
        inputs=persona,
        outputs=prompt_display
    )
    
    chatbot = gr.ChatInterface(
        fn=respond,
        additional_inputs=[persona, temperature]
    )

if __name__ == "__main__":
    demo.launch()