import asyncio
import hashlib
import json
import os
import re
import ssl
from dataclasses import dataclass, field

import certifi
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_tavily import TavilyCrawl
from langchain_voyageai import VoyageAIEmbeddings

try:
    import tiktoken
except ImportError:
    tiktoken = None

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

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
ssl.create_default_context(cafile=certifi.where())

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

CRAWL_URL = os.environ.get("CRAWL_URL", "https://python.langchain.com/docs/")
MAX_DEPTH = 2

# Chunk sizes are in tokens (cl100k_base as a proxy for Voyage's tokenizer —
# close enough to keep chunks well under embedding/context limits).
CHUNK_SIZE_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 80
MIN_CHUNK_CHARS = 40  # drop near-empty fragments (nav junk, stray headers)
CODE_BLOCK_MAX_TOKENS = 800  # fenced code blocks under this stay atomic (unsplit)

BATCH_SIZE = 50
MAX_CONCURRENT_BATCHES = 5

MAX_RETRIES = 3
RETRY_BASE_DELAY = 2  # seconds, doubles each retry

MANIFEST_PATH = os.environ.get("MANIFEST_PATH", "ingest_manifest.json")

REQUIRED_ENV_VARS = [
    "INDEX_NAME",
    "TAVILY_API_KEY",
    "VOYAGE_API_KEY",
    "PINECONE_API_KEY",
]

CODE_FENCE_PATTERN = re.compile(r"(```[\s\S]*?```)")

# ------------------------------------------------------------------------------
# Env validation
# ------------------------------------------------------------------------------


def validate_env():
    missing = [v for v in REQUIRED_ENV_VARS if not os.environ.get(v)]
    if missing:
        log_error(f"Missing required environment variables: {', '.join(missing)}")
        raise SystemExit(1)
    if tiktoken is None:
        log_error(
            "tiktoken is required for token-aware chunking. Install with: pip install tiktoken"
        )
        raise SystemExit(1)


# ------------------------------------------------------------------------------
# Models / Services
# ------------------------------------------------------------------------------


def get_embeddings():
    return VoyageAIEmbeddings(
        model="voyage-3",
        batch_size=64,
        show_progress_bar=False,
    )


# ------------------------------------------------------------------------------
# Token counting
# ------------------------------------------------------------------------------

_encoding = None


def count_tokens(text: str) -> int:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return len(_encoding.encode(text, disallowed_special=()))


# ------------------------------------------------------------------------------
# Retry helper
# ------------------------------------------------------------------------------


async def with_retries(coro_fn, *args, description: str, **kwargs):
    """Run an async callable with exponential backoff retries."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await coro_fn(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if attempt == MAX_RETRIES:
                break
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            log_warning(
                f"{description} failed (attempt {attempt}/{MAX_RETRIES}): {e}. "
                f"Retrying in {delay}s..."
            )
            await asyncio.sleep(delay)
    raise last_exc


# ------------------------------------------------------------------------------
# Manifest (enables incremental sync + stale-vector garbage collection)
# ------------------------------------------------------------------------------


def load_manifest(path: str) -> dict:
    if not os.path.exists(path):
        return {"pages": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log_warning(f"Could not read manifest at {path} ({e}). Starting fresh.")
        return {"pages": {}}


def save_manifest(path: str, manifest: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_chunk_id(source: str, chunk_index: int, content: str) -> str:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"{source}::{chunk_index}::{content_hash}"


# ------------------------------------------------------------------------------
# Code-block-aware, token-length chunking
# ------------------------------------------------------------------------------


def split_code_by_lines(code_block: str, chunk_size_tokens: int) -> list[str]:
    """Split an oversized fenced code block on line boundaries (never mid-line)."""
    lines = code_block.split("\n")
    chunks = []
    current_lines: list[str] = []
    current_tokens = 0

    for line in lines:
        line_tokens = count_tokens(line)
        if current_lines and current_tokens + line_tokens > chunk_size_tokens:
            chunks.append("\n".join(current_lines))
            current_lines = []
            current_tokens = 0
        current_lines.append(line)
        current_tokens += line_tokens

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def split_preserving_code_blocks(
    text: str, splitter: RecursiveCharacterTextSplitter
) -> list[str]:
    """Split text into chunks, keeping fenced code blocks intact (or line-split
    if oversized) instead of letting the character splitter cut through them."""
    parts = CODE_FENCE_PATTERN.split(text)
    chunks: list[str] = []

    for part in parts:
        if not part or not part.strip():
            continue
        if part.startswith("```"):
            if count_tokens(part) <= CODE_BLOCK_MAX_TOKENS:
                chunks.append(part)
            else:
                chunks.extend(split_code_by_lines(part, CHUNK_SIZE_TOKENS))
        else:
            chunks.extend(splitter.split_text(part))

    return chunks


def chunk_document(
    doc: Document,
    markdown_splitter: MarkdownHeaderTextSplitter,
    recursive_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    sections = markdown_splitter.split_text(doc.page_content)
    result = []

    for section in sections:
        section.metadata.update(doc.metadata)
        for chunk_text in split_preserving_code_blocks(
            section.page_content, recursive_splitter
        ):
            if len(chunk_text.strip()) < MIN_CHUNK_CHARS:
                continue
            result.append(
                Document(page_content=chunk_text, metadata=dict(section.metadata))
            )

    return result


# ------------------------------------------------------------------------------
# Vector Store
# ------------------------------------------------------------------------------


async def index_documents_async(
    documents: list[Document],
    ids: list[str],
    vector_store: PineconeVectorStore,
    batch_size: int = BATCH_SIZE,
) -> bool:
    log_header("VECTOR STORAGE PHASE")

    if not documents:
        log_info("Nothing new to index.", Colors.DARKCYAN)
        return True

    log_info(f"Preparing {len(documents)} documents for indexing.", Colors.DARKCYAN)

    doc_batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]
    id_batches = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]

    log_info(f"Created {len(doc_batches)} batches (batch size = {batch_size}).")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

    async def add_batch(batch: list[Document], batch_ids: list[str], batch_number: int):
        async with semaphore:
            try:
                await with_retries(
                    vector_store.aadd_documents,
                    batch,
                    ids=batch_ids,
                    description=f"Indexing batch {batch_number}",
                )
                log_success(
                    f"Indexed batch {batch_number}/{len(doc_batches)} ({len(batch)} documents)"
                )
                return True
            except Exception as e:
                log_error(f"Batch {batch_number} failed after retries: {e}")
                return False

    tasks = [
        add_batch(batch, id_batch, i + 1)
        for i, (batch, id_batch) in enumerate(zip(doc_batches, id_batches))
    ]

    results = await asyncio.gather(*tasks)
    successful = sum(results)

    if successful == len(doc_batches):
        log_success("All batches indexed successfully.")
        return True

    log_error(f"Only {successful}/{len(doc_batches)} batches succeeded.")
    return False


async def delete_stale_ids(ids: list[str], vector_store: PineconeVectorStore) -> bool:
    if not ids:
        return True

    log_header("GARBAGE COLLECTION PHASE")
    log_info(f"Removing {len(ids)} stale vectors (changed or removed pages).")

    try:
        await with_retries(
            vector_store.adelete,
            ids=ids,
            description="Deleting stale vectors",
        )
        log_success(f"Deleted {len(ids)} stale vectors.")
        return True
    except Exception as e:
        log_error(f"Failed to delete stale vectors after retries: {e}")
        return False


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------


async def main():
    log_header("DOCUMENTATION INGESTION PIPELINE")

    validate_env()

    embedding_model = get_embeddings()
    vector_store = PineconeVectorStore(
        index_name=os.environ["INDEX_NAME"],
        embedding=embedding_model,
    )
    tavily_crawl = TavilyCrawl()

    manifest = load_manifest(MANIFEST_PATH)
    old_pages: dict = manifest.get("pages", {})

    log_info("Starting Tavily crawl...", Colors.PURPLE)

    try:
        crawl_results = await with_retries(
            tavily_crawl.ainvoke,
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
            },
            description="Tavily crawl",
        )
    except Exception as e:
        log_error(f"Crawl failed after retries: {e}")
        raise SystemExit(1)

    log_header("DOCUMENT EXTRACTION PHASE")

    seen_urls = set()
    crawled_pages: dict[str, str] = {}  # url -> content
    skipped = 0

    for page in crawl_results.get("results", []):
        url = page.get("url")
        content = page.get("raw_content")

        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        if not content or not content.strip():
            log_warning(f"Skipped (empty content): {url}")
            skipped += 1
            continue

        log_info(f"Crawled: {url}")
        crawled_pages[url] = content

    log_success(
        f"Collected {len(crawled_pages)} pages ({skipped} skipped as empty/duplicate)."
    )

    if not crawled_pages:
        log_warning("No documents to index. Exiting.")
        return

    # ------------------------------------------------------------------
    # Diff against the previous manifest:
    #   - unchanged pages: skip re-chunking/re-embedding entirely
    #   - new/changed pages: re-chunk + re-embed, mark old chunk ids stale
    #   - removed pages (in old manifest, absent from this crawl): mark stale
    # ------------------------------------------------------------------

    new_manifest_pages: dict = {}
    stale_ids: list[str] = []
    pages_to_process: dict[str, str] = {}
    unchanged_count = 0

    for url, content in crawled_pages.items():
        content_hash = compute_content_hash(content)
        old_entry = old_pages.get(url)

        if old_entry and old_entry.get("content_hash") == content_hash:
            new_manifest_pages[url] = old_entry
            unchanged_count += 1
            continue

        if old_entry:
            stale_ids.extend(old_entry.get("chunk_ids", []))

        pages_to_process[url] = content

    for url, old_entry in old_pages.items():
        if url not in crawled_pages:
            stale_ids.extend(old_entry.get("chunk_ids", []))

    log_info(
        f"{unchanged_count} pages unchanged (skipped), "
        f"{len(pages_to_process)} new/changed, "
        f"{len(stale_ids)} stale vectors to remove."
    )

    # ------------------------------------------------------------------
    # Chunk only new/changed pages: markdown headers kept in-text for
    # context, fenced code blocks kept intact, token-aware length.
    # ------------------------------------------------------------------

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        length_function=count_tokens,
    )

    chunked_documents: list[Document] = []
    chunk_ids: list[str] = []

    log_header("DOCUMENT CHUNKING PHASE")

    for url, content in pages_to_process.items():
        doc = Document(page_content=content, metadata={"source": url})
        doc_chunks = chunk_document(doc, markdown_splitter, recursive_splitter)

        page_chunk_ids = [
            build_chunk_id(url, i, chunk.page_content)
            for i, chunk in enumerate(doc_chunks)
        ]

        chunked_documents.extend(doc_chunks)
        chunk_ids.extend(page_chunk_ids)

        new_manifest_pages[url] = {
            "content_hash": compute_content_hash(content),
            "chunk_ids": page_chunk_ids,
        }

    log_success(
        f"Created {len(chunked_documents)} chunks from {len(pages_to_process)} new/changed pages."
    )

    # ------------------------------------------------------------------
    # Apply: delete stale vectors, index new/changed chunks
    # ------------------------------------------------------------------

    delete_ok = await delete_stale_ids(stale_ids, vector_store)
    index_ok = await index_documents_async(chunked_documents, chunk_ids, vector_store)

    if not (delete_ok and index_ok):
        log_error(
            "Pipeline finished with errors — manifest NOT updated so next run retries."
        )
        raise SystemExit(1)

    save_manifest(MANIFEST_PATH, {"pages": new_manifest_pages})

    log_header("PIPELINE COMPLETE")
    log_success("Documentation ingestion completed successfully.")

    log_info("Summary", Colors.BOLD)
    log_info(f"Pages crawled     : {len(crawled_pages)}")
    log_info(f"Pages unchanged   : {unchanged_count}")
    log_info(f"Pages re-indexed  : {len(pages_to_process)}")
    log_info(f"Chunks created    : {len(chunked_documents)}")
    log_info(f"Stale vectors GC'd: {len(stale_ids)}")


if __name__ == "__main__":
    asyncio.run(main())
