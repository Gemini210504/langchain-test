from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

# Load LLM
llm = HuggingFacePipeline(pipeline=pipeline(
    "text2text-generation", model="google/flan-t5-large", max_length=100
))

# Memory stores full conversation
memory = ConversationBufferMemory()

# Conversation chain
conversation = ConversationChain(llm=llm, memory=memory)

# Ask a question and store AI response
first_answer = conversation.run("What is apple?")
print("First answer:", first_answer)

# Ask the AI to recall your previous input using memory
second_answer = conversation.run("Please tell me what I asked first.")
print("Second answer:", second_answer)

# Show the stored conversation in memory
print("\n--- Conversation Memory ---")
print(memory.buffer)  # This contains all User + AI messages
