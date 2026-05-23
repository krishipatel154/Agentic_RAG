from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st 

load_dotenv()

path = "Web_development_Book.pdf"

loader = PyPDFLoader(path)
docs = loader.load()
print(len(docs))

# chunking the documents
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = splitter.split_documents(docs)

# embedding the documents
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vector_db = InMemoryVectorStore.from_documents(
    documents=docs, 
    embedding=embeddings
)

@tool
def retriver_tool(query:str):
    """retriever tool to fetch relevant documents from the vector database"""
    documents = vector_db.similarity_search(query=query, k=3)
    context = ""
    for doc in documents:
        context += doc.page_content + "\n"

    return context

system_prompt = """You are a helpful assistant for answering questions related to web development. 
Use the retriever tool to fetch relevant information from the documents to answer the user's query."""

memory = InMemorySaver()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.9)
agent = create_agent(model=llm, tools=[retriver_tool], system_prompt=system_prompt, checkpointer=memory)

def call_agent(query:str):
    response = agent.invoke({
        "messages":[
            {"role":"user", "content": query},
        ]
    },{
        "configurable":{"thread_id":"rag-agent"}
    })

    print(response["messages"][-1].content)

while True:
    query = input("Enter your query: ")
    if query.lower() == "exit":
        break

    call_agent(query)