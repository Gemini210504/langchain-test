from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

generator = pipeline("text2text-generation", model="google/flan-t5-large", max_length=50)
llm = HuggingFacePipeline(pipeline=generator)

# Define a prompt template
template = "Summarize the following topic in one sentence: {topic}"
prompt = PromptTemplate(template=template, input_variables=["topic"])

# Create a chain
chain = LLMChain(llm=llm, prompt=prompt)

result = chain.run({"topic": "LangChain is a framework that helps you build applications using large language models."})
print("Answer:", result)
