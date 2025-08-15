

import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_PATH = "./model"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
print("Model loaded.")

def chat_with_bot(message, history):
    history_text = ""
    for user, bot in history:
        history_text += f"User: {user}\nBot: {bot}\n"
    history_text += f"User: {message}\nBot:"

    inputs = tokenizer(history_text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the bot's latest reply
    reply = response.split("Bot:")[-1].strip()
    return reply


with gr.Blocks() as demo:
    gr.ChatInterface(
        fn=chat_with_bot,
        title="GPT-OSS Chatbot",
        description="Offline Chatbot running locally"
    )

demo.launch()
