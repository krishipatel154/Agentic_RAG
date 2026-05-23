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

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "agent" not in st.session_state:
    st.session_state.agent = None

def process_documents(path):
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

    st.session_state.vector_db = vector_db
                                                

def create_retriever_tool(vector_db):

    @tool
    def retriver_tool(query: str):
        """Retriever tool to fetch relevant documents from the vector database"""
        documents = vector_db.similarity_search(query=query, k=3)
        context = ""
        for doc in documents:
            context += doc.page_content + "\n"
        return context

    return retriver_tool

def get_agent(vector_db):
    system_prompt = """
        You are a helpful AI assistant.

        Answer ONLY from the retrieved context.
        if user send the greeting message, reply with a greeting message.

        If the answer is not present in the context, say:
        'I could not find this information in the uploaded document.'

        Keep answers concise and accurate.
    """

    memory = InMemorySaver()
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
    retriever = create_retriever_tool(vector_db)
    agent = create_agent(
        model=llm,
        tools=[retriever],
        system_prompt=system_prompt,
        checkpointer=memory
    )
    
    return agent

def call_agent(query:str):
    response = st.session_state.agent.invoke({
        "messages":[
            {"role":"user", "content": query},
        ]
    },{
        "configurable":{"thread_id":"rag-agent"}
    })

    return response["messages"][-1].content

# SESSION STATE
if "is_uploaded" not in st.session_state:
    st.session_state.is_uploaded = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# PAGE UI
st.set_page_config(
    page_title="Agentic RAG",
    page_icon="📖",
    layout="wide"
)
st.title("Agentic RAG Chatbot")

# SIDEBAR
with st.sidebar:
    st.header("Document Upload")
    if not st.session_state.is_uploaded:
        file = st.file_uploader(
            "Upload a PDF file",
            type=["pdf"]
        )

        if file:
            with open("document.pdf", "wb") as f:
                f.write(file.getvalue())

            with st.spinner("Processing document..."):
                process_documents("document.pdf")
                st.session_state.agent = get_agent(
                    st.session_state.vector_db
                )

            st.session_state.is_uploaded = True
            st.success("File uploaded successfully!")
            st.rerun()

    else:
        st.success("Document Uploaded")

    st.divider()
    st.header("Chat History")

    if len(st.session_state.chat_history) == 0:
        st.info("No conversations yet.")

    else:
        for i, chat in enumerate(st.session_state.chat_history):
            question = chat["user"]
            preview = (
                question[:40] + "..."
                if len(question) > 40
                else question
            )
            st.markdown(f"**Q{i+1}:** {preview}")

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# MAIN CHAT AREA
if st.session_state.is_uploaded and st.session_state.vector_db:
    st.subheader("Ask Questions From Your PDF")

    # render previous conversation
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(chat["user"])

        with st.chat_message("assistant"):
            st.markdown(chat["assistant"])


    # user input
    query = st.chat_input(
        "Ask a question from the uploaded document..."
    )

    if query:
        # show user message instantly
        with st.chat_message("user"):
            st.markdown(query)

        # generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = call_agent(query)
                st.markdown(response)

        # save history
        st.session_state.chat_history.append({
            "user": query,
            "assistant": response
        })
