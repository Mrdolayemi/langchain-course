import os

from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_voyageai import VoyageAIEmbeddings
from pinecone import Pinecone

load_dotenv()

# To create a new index, uncomment the following code and run this script once. Make sure to set the INDEX_NAME environment variable in your .env file.
# from pinecone import Pinecone, ServerlessSpecß
# pc.create_index(
#     name=os.environ["INDEX_NAME"],
#     dimension=1024,  # voyage-3 embedding size
#     metric="cosine",
#     spec=ServerlessSpec(
#         cloud="aws",
#         region="us-east-1",
#     ),
# )


def main():
    print("Loading document...")

    # 1. Load the document using UnstructuredLoader
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1_000_000,
    )

    documents = loader.load()

    print(f"Loaded {len(documents)} document(s)")

    print("Splitting document...")

    # 2. Split the document into chunks using RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    print("Initializing embeddings...")

    # 3. Initialize the VoyageAIEmbeddings
    embeddings = VoyageAIEmbeddings(
        model="voyage-3", api_key=os.environ["VOYAGE_API_KEY"]
    )

    print("Connecting to Pinecone...")

    # 4. Connect to Pinecone and create a PineconeVectorStore
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    index = pc.Index(os.environ["INDEX_NAME"])

    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
    )

    print("Uploading vectors...")

    vector_store.add_documents(chunks)

    print("Ingestion complete!")


if __name__ == "__main__":
    main()
