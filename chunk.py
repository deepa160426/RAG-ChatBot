from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample document
your_long_document = """
LangChain is a framework for developing applications powered by
language models. It provides components for document loading,
text splitting, embeddings, vector stores, and retrieval.

Retrieval Augmented Generation (RAG) combines document retrieval
with language model generation. Documents are divided into smaller
chunks, converted into embeddings, and stored in a vector database.
When a user asks a question, relevant chunks are retrieved and
provided to the language model as context.
""" * 20

splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,        # aim for ~800 chars per chunk
    chunk_overlap=10,     # adjacent chunks share 100 chars (context glue)
)

chunks = splitter.split_text(your_long_document)
print("Total chunks:", len(chunks))   # → e.g. 47 chunks ready to embed
