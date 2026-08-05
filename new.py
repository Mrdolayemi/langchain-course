import asyncio
import os
import ssl

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_tavily import TavilyCrawl

from logger import (
    Colors,
    log_error,
    log_header,
    log_info,
    log_success,
    log_warning,
)

load_dotenv()

# ------------------------------------------------------------------------------
# SSL Configuration
# ------------------------------------------------------------------------------

ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

CRAWL_URL = "https://python.langchain.com/docs/"
MAX_DEPTH = 2

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

BATCH_SIZE = 500
MAX_CONCURRENT_BATCHES = 5

# ------------------------------------------------------------------------------
# Models / Services
# ------------------------------------------------------------------------------

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    chunk_size=50,
    show_progress_bar=False,
    retry_min_seconds=10,
)

vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embedding_model,
)

tavily_crawl = TavilyCrawl()

# ------------------------------------------------------------------------------
# Vector Store
# ------------------------------------------------------------------------------


async def index_documents_async(
    documents: list[Document],
    batch_size: int = BATCH_SIZE,
):
    log_header("VECTOR STORAGE PHASE")

    log_info(
        f"Preparing {len(documents)} documents for indexing.",
        Colors.DARKCYAN,
    )

    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(f"Created {len(batches)} batches " f"(batch size = {batch_size}).")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

    async def add_batch(batch: list[Document], batch_number: int):

        async with semaphore:

            try:
                await vector_store.aadd_documents(batch)

                log_success(
                    f"Indexed batch "
                    f"{batch_number}/{len(batches)} "
                    f"({len(batch)} documents)"
                )

                return True

            except Exception as e:
                log_error(f"Batch {batch_number} failed: {e}")
                return False

    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]

    results = await asyncio.gather(*tasks)

    successful = sum(results)

    if successful == len(batches):
        log_success("All batches indexed successfully.")
    else:
        log_warning(f"{successful}/{len(batches)} batches succeeded.")


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------


async def main():

    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "Starting Tavily crawl...",
        Colors.PURPLE,
    )

    crawl_results = await tavily_crawl.ainvoke(
        {
            "url": CRAWL_URL,
            "max_depth": MAX_DEPTH,
            "extract_depth": "advanced",
            "instructions": (
                "Extract documentation related to AI agents, "
                "LangGraph, LCEL, tools, tool calling, prompts, "
                "messages, retrievers, vector stores and RAG. "
                "Ignore navigation pages, release notes, migration "
                "guides and unrelated integrations."
            ),
        }
    )

    log_header("DOCUMENT EXTRACTION PHASE")

    documents = []

    for page in crawl_results["results"]:

        log_info(f"Crawled: {page['url']}")

        documents.append(
            Document(
                page_content=page["raw_content"],
                metadata={
                    "source": page["url"],
                },
            )
        )

    log_success(f"Collected {len(documents)} pages.")

    # ------------------------------------------------------------------
    # Preserve Markdown structure
    # ------------------------------------------------------------------

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ]
    )

    markdown_documents = []

    for doc in documents:

        sections = markdown_splitter.split_text(doc.page_content)

        for section in sections:
            section.metadata.update(doc.metadata)

        markdown_documents.extend(sections)

    # ------------------------------------------------------------------
    # Character splitting
    # ------------------------------------------------------------------

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunked_documents = recursive_splitter.split_documents(markdown_documents)

    log_header("DOCUMENT CHUNKING PHASE")

    log_success(
        f"Created {len(chunked_documents)} chunks " f"from {len(documents)} documents."
    )

    await index_documents_async(chunked_documents)

    log_header("PIPELINE COMPLETE")

    log_success("Documentation ingestion completed successfully.")

    log_info("Summary", Colors.BOLD)
    log_info(f"Pages crawled : {len(documents)}")
    log_info(f"Chunks created: {len(chunked_documents)}")


if __name__ == "__main__":
    asyncio.run(main())
