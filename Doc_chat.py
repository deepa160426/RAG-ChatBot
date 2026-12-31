# pip install langchain langchain-openai langchain-chroma langchain-huggingface \
#             langchain-community pypdf sentence-transformers gradio python-dotenv
import truststore
truststore.inject_into_ssl()
from langchain_community.document_loaders import (PyPDFLoader,Docx2txtLoader,BSHTMLLoader)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
import os
import pandas as pd
from langchain_core.documents import Document


def build_index(file_path, progress):
    extension = os.path.splitext(file_path)[1].lower()
    progress(0.10, desc="Reading uploaded document...")
    if extension == ".pdf":
        documents = PyPDFLoader(file_path).load() 
    # Word
    elif extension == ".docx":
        documents = Docx2txtLoader(file_path).load()

    # HTML
    elif extension in [".html", ".htm"]:
      documents = BSHTMLLoader(
        file_path,
        open_encoding="utf-8",
        bs_kwargs={"features": "html.parser"}).load()

    # Excel
    elif extension in [".xlsx", ".xls"]:
        sheets = pd.read_excel(file_path, sheet_name=None) 
        documents = []

        for sheet_name, dataframe in sheets.items():
            for row_number, row in dataframe.iterrows():
                row_text = ", ".join(
                    f"{column}: {value}"
                    for column, value in row.items()
                    if pd.notna(value)
                )

                if row_text.strip():
                    documents.append(
                        Document(
                            page_content=f"Sheet: {sheet_name}\nRow: {row_number + 2}\n{row_text}",
                            metadata={
                                "source": os.path.basename(file_path),
                                "sheet": sheet_name,
                                "row": int(row_number + 2)
                            }
                        )
                    )

    else:
        raise ValueError("Unsupported file format.")       
    
                    # ① read all pages
    progress(0.30, desc="Splitting document into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks   = splitter.split_documents(documents)   
    if not chunks:
        raise ValueError("No readable content found in this document.")
    progress(0.45, desc="Loading embedding model...")              # ② chunk them
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    progress(0.60, desc="Generating embeddings and building Chroma database...")
    db       = Chroma.from_documents(chunks, embedder)         # ③ in-memory store
    progress(1.0, desc="Indexing completed!")
    return db



from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()


model    = ChatGroq(model="openai/gpt-oss-120b",temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are an intelligent document assistant powered by RAG.

Your task is to answer user questions using ONLY the information
provided in the retrieved document context.

Instructions:
1. Answer accurately using the provided context only.
2. Do not invent information or use outside knowledge.
3. If the answer is not available in the context, say:
   "I couldn't find that information in the uploaded document."
4. Keep answers clear, concise and well structured.
5. Use bullet points or numbered lists when appropriate.
6. Include relevant source references wherever available:
   - PDF: Page number
   - Word: Document name
   - Excel: Sheet name and row number
   - HTML: Source filename
7. If multiple sources support the answer, list all relevant sources.
8. If the context contains conflicting information, mention the conflict.

Context:
{context}

Question:
{question}

Answer:
""")

def ask(db, question):
    chunks = db.similarity_search(question, k=4)

    context_parts = []

    for c in chunks:
        metadata = c.metadata

        if "page" in metadata:
            source = f"PDF page {metadata['page'] + 1}"

        elif "sheet" in metadata:
            source = (
                f"Excel sheet: {metadata['sheet']}, "
                f"row: {metadata['row']}"
            )

        else:
            source = metadata.get("source", "Uploaded document")

        context_parts.append(
            f"[Source: {source}]\n{c.page_content}"
        )

    context = "\n\n".join(context_parts)

    chain = prompt | model

    return chain.invoke({
        "context": context,
        "question": question
    }).content



import gradio as gr

def upload(file, progress=gr.Progress()):
    if file is None:
        return None, "Please upload a document."

    try:
        db = build_index(file, progress)

        return db, "✅ Document indexed successfully! Ask your questions."

    except Exception as e:
        print("UPLOAD ERROR:", str(e))
        return None, f"❌ Indexing error: {str(e)}"

def chat(message, history, db):
    if db is None:
        return "Please upload a PDF first 📄"

    if not message.strip():
        return "Please enter a question."

    return ask(db, message)

with gr.Blocks(title="📄 Chat with your PDF",theme=gr.themes.Soft( primary_hue="violet", secondary_hue="blue",neutral_hue="slate"),
               css=""" .gradio-container {background: linear-gradient(135deg, #e0c3fc, #8ec5fc);  }  """) as demo:

    gr.Markdown("""<div style="text-align:center; padding:20px;">
    <h1 style="color:#4B0082;">📚 Chat with Your uploaded Documents(PDF,Excel,Word,HTML)</h1>
    <h3 style="color:#263B80;">Your AI-powered document assistant</h3>
    <p style="color:#333;">Upload a document, ask questions, and get answers grounded in your document.</p> </div>""")

    db_state = gr.State(value=None)

    file = gr.File(label="📂 Upload Your Document",file_types=[".pdf",".docx",".xlsx",".xls",".html",".htm"], type="filepath")
    status = gr.Markdown()
    file.upload(fn=upload,inputs=file,outputs=[db_state, status])

    chatbot = gr.ChatInterface(fn=chat,additional_inputs=[db_state])

demo.launch(share=True)

