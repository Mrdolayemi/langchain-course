import os
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain_core.documents import Document
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_voyageai import VoyageAIEmbeddings

# ------------------------------------------------------------------------------
# Load environment variables (.env)
#
# This makes values like:
#   - VOYAGE_API_KEY
#   - ANTHROPIC_API_KEY
#   - PINECONE_API_KEY
#   - INDEX_NAME
#
# available through os.getenv().
# ------------------------------------------------------------------------------

load_dotenv()

# ------------------------------------------------------------------------------
# Embedding Model
#
# The embedding model converts text into vectors.
#
# Both ingestion.py and retrieval.py MUST use the same embedding model.
# Otherwise similarity search will not work correctly.
# ------------------------------------------------------------------------------

embedding_model = VoyageAIEmbeddings(model="voyage-3.5-lite")

# ------------------------------------------------------------------------------
# Vector Store
#
# Pinecone stores all embedded document chunks.
#
# This object is responsible for talking to Pinecone.
# ------------------------------------------------------------------------------

vector_store = PineconeVectorStore(
    index_name=os.getenv("INDEX_NAME"),
    embedding=embedding_model,
)

# ------------------------------------------------------------------------------
# Retriever
#
# A Retriever is simply a search interface built on top of the vector store.
#
# Instead of repeatedly writing:
#
#     vector_store.as_retriever().invoke(...)
#
# we create it once and reuse it.
#
# search_kwargs={"k":4}
#
# means:
#     "Return the four most similar chunks."
# ------------------------------------------------------------------------------

retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 4,
    }
)

# ------------------------------------------------------------------------------
# Chat Model
#
# This is the LLM that will answer the user's question.
# ------------------------------------------------------------------------------

model = init_chat_model(
    "claude-sonnet-4-6",
    model_provider="anthropic",
)
# ------------------------------------------------------------------------------
# Retrieval Tool
#
# This tool allows the agent to search the vector database.
#
# response_format="content_and_artifact"
#
# tells LangChain to return:
#
# 1. A string for the LLM to read.
# 2. The original Document objects for our Python code.
#
# ------------------------------------------------------------------------------


@tool(response_format="content_and_artifact")
def retrieve_context(
    query: str,
) -> tuple[str, list[Document]]:
    """
    Search the vector store for documentation relevant
    to the user's question.
    """

    # ----------------------------------------------------------
    # Perform semantic search.
    #
    # Returns the four most similar Document objects.
    # ----------------------------------------------------------

    retrieved_documents = retriever.invoke(query)

    # ----------------------------------------------------------
    # Convert Documents into plain text.
    #
    # The LLM cannot directly understand Document objects.
    #
    # It needs text.
    # ----------------------------------------------------------

    serialized_context = "\n\n".join(
        (
            f"Document {i}\n"
            f"Source: {doc.metadata.get('source', 'Unknown')}\n\n"
            f"{doc.page_content}"
        )
        for i, doc in enumerate(retrieved_documents, start=1)
    )

    # ----------------------------------------------------------
    # Return BOTH:
    #
    # serialized_context
    #     → goes to the LLM
    #
    # retrieved_documents
    #     → becomes ToolMessage.artifact
    # ----------------------------------------------------------

    return serialized_context, retrieved_documents


# ------------------------------------------------------------------------------
# System Prompt
#
# The system prompt rarely changes.
#
# So create it once instead of rebuilding the string every query.
# ------------------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a helpful AI assistant that answers questions about LangChain.

Always use the retrieval tool before answering documentation questions.

Base your answers only on the retrieved documentation.

Always cite the documentation sources.

If the retrieved documentation does not contain the answer,
say that the documentation does not contain enough information.
"""

# ------------------------------------------------------------------------------
# Agent
#
# Creating an agent is relatively expensive.
#
# We create it once and reuse it for every query.
# ------------------------------------------------------------------------------

agent = create_agent(
    model=model,
    tools=[retrieve_context],
    system_prompt=SYSTEM_PROMPT,
)

# ------------------------------------------------------------------------------
# Public Function
#
# This is the only function the rest of the application
# needs to call.
# ------------------------------------------------------------------------------


def extract_documents(messages) -> list[Document]:
    retrieved_documents = []

    for message in messages:
        if isinstance(message, ToolMessage) and isinstance(message.artifact, list):
            retrieved_documents.extend(message.artifact)

    return retrieved_documents


def run_llm(query: str) -> dict[str, Any]:
    """
    Ask the agent a question.

    Returns
    -------
    {
        "answer": str,
        "context": list[Document]
    }
    """

    # ----------------------------------------------------------
    # Send the user's message to the agent.
    # ----------------------------------------------------------

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query,
                }
            ]
        }
    )

    # ----------------------------------------------------------
    # The final AI message is always the answer.
    # ----------------------------------------------------------

    answer = response["messages"][-1].content

    # ----------------------------------------------------------
    # Recover the original Document objects that came
    # back from the retrieval tool.
    #
    # LangChain stores them inside:
    #
    # ToolMessage.artifact
    # ----------------------------------------------------------
    context = extract_documents(response["messages"])
    return {
        "answer": answer,
        "context": context,
    }


# ------------------------------------------------------------------------------
# Example
# ------------------------------------------------------------------------------

if __name__ == "__main__":

    result = run_llm("What are Deep Agents?")

    print(result["answer"])
