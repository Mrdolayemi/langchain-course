import os
from xml.parsers.expat import model

from click import prompt
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_voyageai import VoyageAIEmbeddings
from pinecone import Pinecone

load_dotenv()


def create_llm():
    return ChatAnthropic(model="claude-sonnet-5")


def create_vector_store():
    embeddings = VoyageAIEmbeddings(
        model="voyage-3",
    )

    pc = Pinecone(
        api_key=os.environ["PINECONE_API_KEY"],
    )

    index = pc.Index(os.environ["INDEX_NAME"])

    return PineconeVectorStore(
        index=index,
        embedding=embeddings,
    )

def combine_documents(documents):
    return "\n\n".join(doc.page_content for doc in documents)


PROMPT = ChatPromptTemplate.from_template("""
You are an AI assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context,
say you don't know.

Context:
{context}

Question:
{question}

Answer:
""")

# without lcel runnablepassthrough 
# def rag(query: str):

#     vector_store = create_vector_store()

#     retriever = vector_store.as_retriever(
#         search_type="mmr",
#         search_kwargs={
#             "k": 4,
#             "fetch_k": 20,
#         },
#     )

#     documents = retriever.invoke(query)

#     context = combine_documents(documents)

#     messages = PROMPT.format_messages(
#         context=context,
#         question=query,
#     )

#     llm = create_llm()

#     response = llm.invoke(messages)

#     return {
#     "answer": response.content,
#     "documents": documents,
# }

def rag(query: str):

    vector_store = create_vector_store()

    llm = create_llm()
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 20,
        },
    )
        
    chain = ({
        "context": retriever|combine_documents,
        "question": RunnablePassthrough(), 
    }
    |PROMPT
    |llm
    )
   

    response = chain.invoke(query)

    return response.content


if __name__ == "__main__":

    question = "What is Pinecone?"

    result = rag(question)

    print("=" * 80)
    print("QUESTION")
    print("=" * 80)
    print(question)

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(result)

    print("\n" + "=" * 80)
    print("SOURCES")
    print("=" * 80)

    # for i, doc in enumerate(result["documents"], start=1):
    #     print(f"{i}. {doc.metadata.get('source', 'Unknown')}")


