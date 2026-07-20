from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(
    model="qwen2.5:7b",
    temperature=0.7,
    base_url="http://172.25.176.1:11434/v1",
    api_key="ollama"
)

def chat_stream(message: str):
    for chunk in llm.stream([HumanMessage(content=message)]):
        if chunk.content:
            yield chunk.content