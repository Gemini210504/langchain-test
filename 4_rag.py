from langchain.vectorstores import FAISS              # For storing embeddings and searching
from langchain.embeddings import HuggingFaceEmbeddings # To convert text into vector embeddings
from langchain.chains import RetrievalQA             # Combines LLM + retriever for RAG
from langchain_community.llms import HuggingFacePipeline # Wrap HuggingFace model for LangChain
from transformers import pipeline                    # For loading HuggingFace models

# -------------------------------
# Step 1: Load LLM
# -------------------------------
llm = HuggingFacePipeline(
    pipeline=pipeline(
        "text2text-generation",  # Task type
        model="google/flan-t5-large"  # Model name
    )
)

# -------------------------------
# Step 2: Prepare your documents
# -------------------------------
docs = [
    "LangChain is a framework to connect LLMs with apps.",
    "FAISS is a library for fast vector similarity search."
]

# -------------------------------
# Step 3: Convert docs to embeddings and create FAISS vector store
# -------------------------------
embeddings = HuggingFaceEmbeddings()  # Convert text to vectors
vectorstore = FAISS.from_texts(docs, embeddings)  # Store vectors in FAISS

# -------------------------------
# Step 4: Create a retriever
# -------------------------------
retriever = vectorstore.as_retriever()  # Search vectors for relevant info

# -------------------------------
# Step 5: Combine LLM + retriever (RAG)
# -------------------------------
qa = RetrievalQA.from_chain_type(
    llm=llm,           # The language model
    retriever=retriever # Retrieves relevant documents
)

# -------------------------------
# Step 6: Ask a question
# -------------------------------
answer = qa.run("What is FAISS?")
print("Answer from AI is:", answer)
