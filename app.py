import os
import fitz
import faiss
import gradio as gr
import numpy as np

from groq import Groq
from sentence_transformers import SentenceTransformer

# ==========================================
# CONFIG
# ==========================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

client = Groq(api_key=GROQ_API_KEY)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Global storage
chunks = []
index = None


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_text(pdf_file):
    text = ""
    pdf = fitz.open(pdf_file.name)
    for page in pdf:
        text += page.get_text()
    return text


# ==========================================
# CHUNKING
# ==========================================

def chunk_text(text, chunk_size=500):
    chunk_list = []
    for i in range(0, len(text), chunk_size):
        chunk_list.append(text[i:i + chunk_size])
    return chunk_list


# ==========================================
# BUILD VECTOR DATABASE
# ==========================================

def process_pdf(pdf_file):
    global chunks
    global index

    if pdf_file is None:
        return "❌ Please upload a PDF."

    text = extract_text(pdf_file)
    chunks = chunk_text(text)
    embeddings = embedding_model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return f"✅ PDF processed. Total chunks: {len(chunks)}"


# ==========================================
# RAG QUERY
# ==========================================

def ask_question(question, history):
    global chunks
    global index

    if not question.strip():
        return history, ""

    if index is None:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ Please upload and process a PDF first."})
        return history, ""

    query_embedding = embedding_model.encode([question])
    D, I = index.search(np.array(query_embedding), k=3)
    retrieved_chunks = [chunks[i] for i in I[0]]
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer only using the context.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content

    # Append using modern OpenAI-style message dictionary structure
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    source_text = "\n\n".join(retrieved_chunks)
    return history, source_text

# ==========================================
# UI & THEME SETUP
# ==========================================

# Custom CSS for custom button color and professional spacing overrides
custom_css = """
.action-btn { background-color: #2563EB !important; color: white !important; }
.action-btn:hover { background-color: #1D4ED8 !important; }
.process-btn { background-color: #10B981 !important; color: white !important; }
.process-btn:hover { background-color: #059669 !important; }
"""

# Theme and CSS are removed from gr.Blocks() to prevent Gradio 6 deprecation warnings
with gr.Blocks(title="PDF RAG Chatbot") as demo:

    gr.Markdown(
        """
        # 📄 Enterprise PDF RAG Chatbot
        *Upload your document knowledge base and extract answers instantly powered by Llama 3 & FAISS.*
        """
    )

    with gr.Row():
        # Left Workspace: Configuration & Sources
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ Setup & Reference Data")
            pdf_file = gr.File(
                label="Upload PDF Document",
                file_types=[".pdf"]
            )
            upload_status = gr.Textbox(
                label="Status Logs",
                placeholder="Awaiting system upload..."
            )
            process_btn = gr.Button(
                "Process Document Vectors",
                elem_classes="process-btn"
            )
            
            source_chunks = gr.Textbox(
                label="Retrieved Context (Source Chunks)",
                lines=11,
                max_lines=15
            )

        # Right Workspace: Conversational Chat Interface
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Chat Interface")
            chatbot = gr.Chatbot(
                height=530
                # 'type="messages"' removed here since it's the mandatory default in Gradio 6
            )
            
            with gr.Row():
                question = gr.Textbox(
                    label="Your Question",
                    placeholder="Type something here... (e.g., What is this document about?)",
                    scale=4
                )
                ask_btn = gr.Button(
                    "Submit Ask",
                    variant="primary",
                    scale=1,
                    elem_classes="action-btn"
                )

    # Event handlers
    process_btn.click(
        fn=process_pdf,
        inputs=pdf_file,
        outputs=upload_status
    )

    # Combined action chain: process response, then immediately clear textbox input
    ask_btn.click(
        fn=ask_question,
        inputs=[question, chatbot],
        outputs=[chatbot, source_chunks]
    ).then(
        fn=lambda: "", 
        inputs=None, 
        outputs=question
    )
    
    # Also submit if user hits Enter inside the text block
    question.submit(
        fn=ask_question,
        inputs=[question, chatbot],
        outputs=[chatbot, source_chunks]
    ).then(
        fn=lambda: "", 
        inputs=None, 
        outputs=question
    )

# Gradio 6 standardizes passing theme and custom CSS directly inside the launch method
demo.launch(
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    css=custom_css
)