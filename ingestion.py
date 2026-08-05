import asyncio
import os
import ssl

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_voyageai import VoyageAIEmbeddings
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

embedding_model = VoyageAIEmbeddings(
    model="voyage-3.5-lite",
    batch_size=50,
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
    documents: list[Document], batch_size: int = BATCH_SIZE
):
    """
    Index documents into the vector store.

    Workflow
    --------
    1. Split the documents into batches.
    2. Allow only a few batches to run concurrently.
    3. Wait until every batch finishes.
    4. Print a final summary.
    """

    log_header("VECTOR STORAGE PHASE")

    log_info(
        f"Preparing to index {len(documents)} documents.",
        Colors.DARKCYAN,
    )

    # ------------------------------------------------------------------
    # STEP 1
    # Split the documents into smaller batches.
    #
    # Example:
    #
    # documents = 1200
    # batch_size = 500
    #
    # Result:
    #
    # Batch 1 -> 500 docs
    # Batch 2 -> 500 docs
    # Batch 3 -> 200 docs
    # ------------------------------------------------------------------
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(f"Created {len(batches)} batches.")

    # ------------------------------------------------------------------
    # STEP 2
    # Prevent too many requests from running simultaneously.
    #
    # Example:
    #
    # MAX_CONCURRENT_BATCHES = 5
    #
    # Even if we have 40 batches,
    # only FIVE are allowed to run at once.
    # ------------------------------------------------------------------
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

    async def add_batch(batch: list[Document], batch_number: int):

        # Wait here until the semaphore allows us to continue.
        async with semaphore:

            try:
                # Upload this batch to the vector store.
                await vector_store.aadd_documents(batch)

                log_success(
                    f"Batch {batch_number}/{len(batches)} indexed "
                    f"({len(batch)} documents)"
                )

                return True

            except Exception as e:

                log_error(f"Batch {batch_number} failed: {e}")

                return False

    # ------------------------------------------------------------------
    # STEP 3
    #
    # Build ONE coroutine for EACH batch.
    #
    # Nothing starts running yet.
    #
    # Example:
    #
    # tasks = [
    #     add_batch(batch1),
    #     add_batch(batch2),
    #     add_batch(batch3)
    # ]
    # ------------------------------------------------------------------
    tasks = [add_batch(batch, index + 1) for index, batch in enumerate(batches)]

    # ------------------------------------------------------------------
    # STEP 4
    #
    # Start ALL tasks.
    #
    # asyncio.gather()
    #
    # - schedules every coroutine
    # - waits until ALL finish
    # - returns their return values
    #
    # Example:
    #
    # results = [True, True, False, True]
    # ------------------------------------------------------------------
    results = await asyncio.gather(*tasks)

    # ------------------------------------------------------------------
    # STEP 5
    #
    # True behaves like 1
    # False behaves like 0
    #
    # Therefore:
    #
    # [True, True, False, True]
    #
    # becomes
    #
    # [1, 1, 0, 1]
    #
    # sum(...) = 3
    # ------------------------------------------------------------------
    successful_batches = sum(results)

    failed_batches = len(batches) - successful_batches

    # ------------------------------------------------------------------
    # STEP 6
    #
    # Print the final summary.
    # ------------------------------------------------------------------
    log_info(
        f"Completed: " f"{successful_batches} succeeded, " f"{failed_batches} failed."
    )

    if failed_batches == 0:
        log_success("All batches indexed successfully.")
    else:
        log_warning("Some batches failed. " "Check the logs above.")


async def crawl_docs() -> dict:
    """
    Crawl the LangChain documentation using Tavily.

    Returns
    -------
    dict
        The raw response returned by Tavily.
        We intentionally return the raw response because
        the next stage is responsible for converting it
        into LangChain Document objects.
    """

    log_info(
        "Starting Tavily crawl...",
        Colors.PURPLE,
    )

    return await tavily_crawl.ainvoke(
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


def build_documents(crawl_results: dict) -> list[Document]:
    """
    Convert Tavily's crawl response into LangChain Document objects.

    Input
    -----
    Raw dictionary returned by Tavily.

    Output
    ------
    A list of LangChain Document objects.
    """

    log_header("DOCUMENT EXTRACTION PHASE")

    documents = []

    # ------------------------------------------------------------------
    # Every page returned by Tavily becomes ONE LangChain Document.
    #
    # Example:
    #
    # Tavily
    #
    # {
    #     "url": "...",
    #     "raw_content": "..."
    # }
    #
    # becomes
    #
    # Document(
    #     page_content="...",
    #     metadata={"source": "..."}
    # )
    # ------------------------------------------------------------------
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

    return documents


def split_markdown(
    documents: list[Document],
) -> list[Document]:
    """
    Split documents by Markdown headings.

    Why?

    We want to preserve the logical structure of the documentation
    before we start splitting by character count.
    """

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ]
    )

    markdown_documents = []

    for document in documents:

        # ----------------------------------------------------------
        # Split ONE document into multiple Markdown sections.
        #
        # Example:
        #
        # Document
        #      │
        #      ▼
        # ---------------
        # # Agents
        # ...
        #
        # ## Tools
        # ...
        #
        # ## Memory
        # ...
        # ---------------
        #
        # becomes
        #
        # [
        #     Document(...Agents...),
        #     Document(...Tools...),
        #     Document(...Memory...)
        # ]
        # ----------------------------------------------------------
        sections = markdown_splitter.split_text(document.page_content)

        # ----------------------------------------------------------
        # The splitter creates NEW Document objects.
        #
        # Those new objects do NOT automatically inherit the
        # metadata from the original document.
        #
        # So we copy it.
        # ----------------------------------------------------------
        for section in sections:
            section.metadata.update(document.metadata)

        # ----------------------------------------------------------
        # Add every section to our growing list.
        # ----------------------------------------------------------
        markdown_documents.extend(sections)

    return markdown_documents


def split_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Split Markdown documents into smaller chunks.

    Why?

    Embedding models work much better with reasonably sized chunks
    than with very large documents.
    """

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunked_documents = recursive_splitter.split_documents(documents)

    log_header("DOCUMENT CHUNKING PHASE")

    log_success(
        f"Created {len(chunked_documents)} chunks "
        f"from {len(documents)} markdown sections."
    )

    return chunked_documents


async def main():
    """
    Entry point of the ingestion pipeline.

    This function intentionally contains very little logic.

    Its job is NOT to crawl websites, split documents or index vectors.
    Its only responsibility is to orchestrate the pipeline by calling
    each stage in the correct order.

    Think of it as the conductor of an orchestra.
    It doesn't play the instruments—it tells each section when to play.
    """

    log_header("DOCUMENTATION INGESTION PIPELINE")

    # ------------------------------------------------------------------
    # STEP 1
    #
    # Crawl the documentation website.
    #
    # Why first?
    #
    # Because everything else depends on having pages to work with.
    #
    # Output:
    #     Raw crawl results returned by Tavily.
    # ------------------------------------------------------------------
    crawl_results = await crawl_docs()

    # ------------------------------------------------------------------
    # STEP 2
    #
    # Convert Tavily's response into LangChain Document objects.
    #
    # Why?
    #
    # The rest of LangChain works with Document objects, not the raw
    # dictionary returned by Tavily.
    #
    # Output:
    #     list[Document]
    # ------------------------------------------------------------------
    documents = build_documents(crawl_results)

    # ------------------------------------------------------------------
    # STEP 3
    #
    # Split documents by Markdown headings.
    #
    # Why?
    #
    # We want to preserve the logical structure of the documentation.
    #
    # Example:
    #
    # # Agents
    # ## Tools
    # ### Tool Calling
    #
    # becomes separate sections before character chunking.
    # ------------------------------------------------------------------
    markdown_documents = split_markdown(documents)

    # ------------------------------------------------------------------
    # STEP 4
    #
    # Split each Markdown section into chunks.
    #
    # Why?
    #
    # Embedding models cannot process extremely large documents.
    #
    # Instead of embedding one huge page,
    # we embed many smaller chunks.
    #
    # Output:
    #     list[Document]
    # ------------------------------------------------------------------
    chunked_documents = split_documents(markdown_documents)

    # ------------------------------------------------------------------
    # STEP 5
    #
    # Store every chunk inside the vector database.
    #
    # This function already handles:
    #
    # • batching
    # • concurrency
    # • semaphore limits
    # • logging
    # • error handling
    # ------------------------------------------------------------------
    await index_documents_async(chunked_documents)

    # ------------------------------------------------------------------
    # STEP 6
    #
    # Pipeline finished.
    #
    # Print a small summary so we know what happened.
    # ------------------------------------------------------------------
    log_header("PIPELINE COMPLETE")

    log_success("Documentation ingestion completed successfully.")

    log_info("Summary", Colors.BOLD)
    log_info(f"Pages crawled : {len(documents)}")
    log_info(f"Chunks created: {len(chunked_documents)}")


if __name__ == "__main__":
    asyncio.run(main())
