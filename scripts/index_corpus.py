"""CLI script to load, chunk, embed, and index Markdown documents into local Qdrant."""

import argparse
import time
from pathlib import Path

from rag.config import get_settings
from rag.ingest.chunker import chunk_documents
from rag.ingest.loader import load_markdown_dir
from rag.logging_utils import get_logger
from rag.store.embedder import FastEmbedder
from rag.store.qdrant_store import QdrantLocalStore


def build_parser(default_qdrant_path: Path) -> argparse.ArgumentParser:
    """Create the argument parser for the corpus indexing CLI."""
    parser = argparse.ArgumentParser(
        description="Index Markdown documents from data/raw/ into a local Qdrant store.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing source Markdown files (default: data/raw).",
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=default_qdrant_path,
        help="Local Qdrant persistence path (default from Settings).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="rag_chunks",
        help="Qdrant collection name (default: rag_chunks).",
    )
    parser.add_argument(
        "--strategy",
        choices=("structure", "fixed"),
        default="structure",
        help="Chunking strategy to apply (default: structure).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1600,
        help="Maximum characters per chunk (default: 1600).",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=200,
        help="Character overlap between consecutive chunks (default: 200).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the Qdrant collection before indexing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run corpus loading, chunking, embedding, and Qdrant upsert, logging a JSON summary."""
    settings = get_settings()
    args = build_parser(default_qdrant_path=settings.qdrant_path).parse_args(argv)
    logger = get_logger(__name__)

    start_time = time.perf_counter()
    docs = load_markdown_dir(args.raw_dir)
    chunks = chunk_documents(
        docs,
        strategy=args.strategy,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )

    embedder = FastEmbedder(model_name=settings.embedding_model)
    vectors = embedder.embed_texts([chunk.text for chunk in chunks])

    with QdrantLocalStore(
        path=args.qdrant_path,
        collection_name=args.collection,
        vector_size=embedder.dimension,
        recreate=args.rebuild,
    ) as store:
        indexed_count = store.upsert(chunks, vectors)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    logger.info(
        "Corpus indexing complete",
        extra={
            "fields": {
                "docs": len(docs),
                "chunks": len(chunks),
                "indexed_count": indexed_count,
                "elapsed_ms": elapsed_ms,
            }
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
