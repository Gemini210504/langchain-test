from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline

# Load the text-to-text model
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",  # can also use flan-t5-small for faster demo
    max_length=150
)

# Wrap with LangChain
llm = HuggingFacePipeline(pipeline=generator)

# Basic call
prompt = "Explain about Computer Science."
response = llm.invoke(prompt)
print("Answer:", response)
