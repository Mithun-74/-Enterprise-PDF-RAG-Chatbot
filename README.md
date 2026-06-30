# 📄 RAG PDF ChatBot

A powerful Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDF documents and ask intelligent questions about their content. This application uses advanced AI models to understand your PDFs and provide accurate, context-aware answers.

---

## 🌟 Features

- **📤 PDF Upload & Processing**: Seamlessly upload and process PDF documents
- **🔍 Intelligent Search**: Vector-based semantic search to find relevant content
- **💬 Natural Language Q&A**: Ask questions in natural language and get accurate answers
- **📚 Context-Aware Responses**: Answers grounded in your PDF content with source references
- **⚡ Fast Processing**: Powered by FAISS for efficient vector similarity search
- **🎯 Multi-Turn Conversations**: Maintain chat history for continuous dialogue
- **🖥️ User-Friendly Interface**: Built with Gradio for an intuitive web UI

---

## 🖼️ Screenshot

![RAG PDF ChatBot screenshot](screenshots/chatbot_screenshot.png)

> Add your screenshot file to `screenshots/chatbot_screenshot.png` and update the image path if needed.

---

## 🏗️ Architecture

The application follows a **Retrieval-Augmented Generation (RAG)** pattern:

```
PDF Upload
    ↓
Text Extraction (PyMuPDF)
    ↓
Text Chunking (500 chars)
    ↓
Vector Embeddings (Sentence-Transformers)
    ↓
Vector Database (FAISS)
    ↓
Semantic Search (Top 3 chunks)
    ↓
Context + Query → LLM (Groq Llama3)
    ↓
Answer + Source References
```

### Key Components:

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **PDF Processing** | PyMuPDF (fitz) | Extract text from PDF files |
| **Text Embeddings** | Sentence-Transformers | Convert text to vectors |
| **Vector Database** | FAISS | Fast similarity search |
| **LLM API** | Groq (Llama3-8B) | Generate intelligent answers |
| **Frontend** | Gradio | Interactive web interface |

---

## 📋 Requirements

- Python 3.8 or higher
- GROQ API Key (get it free at [console.groq.com](https://console.groq.com))
- 4GB RAM minimum
- Internet connection (for API calls)

---

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Groq API Key
```bash
# On Windows PowerShell:
$env:GROQ_API_KEY = "your-api-key-here"

# On Windows CMD:
set GROQ_API_KEY=your-api-key-here

# On macOS/Linux:
export GROQ_API_KEY="your-api-key-here"
```

**Get your free Groq API Key:**
1. Visit [console.groq.com](https://console.groq.com)
2. Sign up for a free account
3. Navigate to API Keys
4. Copy your API key

---

## 💻 Usage

### Start the Application
```bash
python app.py
```

The application will launch a local Gradio web interface (typically at `http://localhost:7860`)

### How to Use:

1. **Upload PDF**: Click the upload button and select a PDF file
2. **Wait for Processing**: The system will extract text and build a vector database
3. **Ask Questions**: Type your question in the chat box
4. **View Answers**: Get AI-generated answers with source references
5. **Check Sources**: See which PDF chunks were used to answer your question

### Example Questions:
- "What is the main topic of this document?"
- "Summarize the key points in chapter 2"
- "How does [specific process] work?"
- "What are the benefits of [specific topic]?"

---

## 📦 Dependencies

```
gradio          - Interactive web interface
groq            - LLM API client
sentence-transformers - Text embedding model
faiss-cpu       - Vector similarity search
PyMuPDF         - PDF text extraction
numpy           - Numerical operations
torch           - ML framework (required by transformers)
```

---

## 🔧 Configuration

You can customize these parameters in `app.py`:

```python
# Chunk size for text splitting (in characters)
chunk_size = 500  # Adjust based on your needs

# Number of relevant chunks to retrieve
k = 3  # Increase for more context, decrease for speed

# LLM Model
model = "llama3"  # Other options available on Groq
```

---

## 📊 How RAG Works

**RAG (Retrieval-Augmented Generation)** combines retrieval and generation:

1. **Retrieval Phase**: 
   - Your question is converted to a vector embedding
   - FAISS searches for the 3 most similar chunks in your PDF
   - Relevant context is extracted

2. **Generation Phase**:
   - The LLM receives your question + relevant context
   - It generates an answer grounded in your PDF content
   - Source references are provided for verification

This ensures answers are accurate and traceable to your document!

---

## 🎯 Use Cases

- 📚 **Research Papers**: Ask questions about academic papers and research documents
- 📖 **Book Analysis**: Analyze books chapter by chapter
- 📋 **Documentation**: Query technical documentation and manuals
- 🏢 **Business Reports**: Extract insights from business documents
- 🔬 **Scientific Data**: Analyze scientific papers and datasets
- 📝 **Legal Documents**: Review and query legal contracts

---

## ⚠️ Important Notes

- **API Rate Limits**: Groq has free tier limits. Check your usage in the console
- **PDF Quality**: Text extraction works best with standard PDFs (avoid scanned images)
- **Privacy**: PDFs are processed locally; only queries are sent to Groq API
- **Token Limits**: Very long documents may exceed LLM token limits

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| "GROQ_API_KEY not found" | Ensure API key is set in environment variables |
| PDF upload fails | Check file is valid PDF (not scanned image) |
| Slow responses | Reduce chunk_size or number of retrieved chunks (k) |
| Poor answer quality | Ensure PDF has good text extraction and relevant content |
| Memory error | Reduce chunk count or use FAISS GPU version |

---

## 🎓 Learning Resources

- [RAG Explained](https://python.langchain.com/docs/use_cases/question_answering/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Groq API Docs](https://console.groq.com/docs)

---

## 📧 Support

For issues, questions, or suggestions, feel free to reach out or create an issue in the repository.

---

**Happy Chatting! 🚀**
