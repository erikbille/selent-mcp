"""
Script to generate Qdrant collection from Meraki API structure.

This script discovers all available Meraki API methods and creates a Qdrant
collection with embeddings for semantic search.

It runs in the project environment (not an isolated one) so the collection is
always built from the same pinned ``meraki`` SDK version the server dispatches
against. Every discovered endpoint must end up indexed -- generation fails
loudly otherwise, so an incomplete index can never ship.

Usage:
    uv run python scripts/generate_collection.py
"""

import hashlib
import inspect
from pathlib import Path
from typing import Any, Callable

from loguru import logger
from pydantic import create_model
from qdrant_client import QdrantClient, models

from selent_mcp.api_surface import build_dashboard, discover_api_methods


def point_id(section: str, method: str) -> int:
    """
    Derive a stable, non-negative Qdrant point ID for an endpoint.

    Built-in ``hash()`` is salted per process, so it yields different (and
    sometimes negative) IDs on every run. A truncated digest keeps builds
    reproducible and keeps distinct endpoints from colliding onto one ID, which
    would silently drop an endpoint from the index.

    Args:
        section: API section name, e.g. "organizations".
        method: SDK method name, e.g. "getOrganizations".

    Returns:
        A 63-bit non-negative integer ID.
    """
    digest = hashlib.sha256(f"{section}.{method}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def discover_api_structure() -> dict[str, list[dict[str, Any]]]:
    """Discover all available API sections and their methods"""

    dashboard = build_dashboard()

    def schema(func: Callable[..., Any]) -> dict[str, Any]:
        fields = {}
        for name, param in inspect.signature(func).parameters.items():
            annotation = (
                param.annotation if param.annotation != inspect.Parameter.empty else Any
            )
            default = ... if param.default == inspect.Parameter.empty else param.default
            fields[name] = (annotation, default)

        model = create_model(func.__name__, **fields)

        return model.model_json_schema()

    api_structure = {}

    for section, method_names in discover_api_methods(dashboard).items():
        section_obj = getattr(dashboard, section)
        api_structure[section] = [
            {
                "name": method,
                "description": getattr(section_obj, method).__doc__.strip(),
                "parameters": schema(getattr(section_obj, method)),
                "returns": inspect.signature(
                    getattr(section_obj, method)
                ).return_annotation.__name__,
            }
            for method in method_names
        ]

    return api_structure


def verify_collection_coverage(
    client: QdrantClient,
    collection_name: str,
    api_structure: dict[str, list[dict[str, Any]]],
) -> None:
    """
    Assert every discovered endpoint made it into the collection.

    Semantic search is the only way callers discover endpoints, so a point lost
    to an upload error or ID collision is an endpoint the server effectively
    cannot reach.

    Args:
        client: Qdrant client holding the freshly built collection.
        collection_name: Collection to inspect.
        api_structure: The endpoints that were meant to be indexed.

    Raises:
        RuntimeError: If the index does not exactly match the discovered surface.
    """
    expected = {
        (section, method["name"])
        for section, methods in api_structure.items()
        for method in methods
    }

    indexed: set[tuple[str, str]] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name, limit=500, offset=offset, with_payload=True
        )
        for point in points:
            payload = point.payload or {}
            indexed.add((payload["section"], payload["method"]["name"]))
        if offset is None:
            break

    missing = expected - indexed
    extra = indexed - expected

    if missing or extra:
        raise RuntimeError(
            f"Collection does not cover the API surface: "
            f"{len(missing)} endpoint(s) missing, {len(extra)} unexpected. "
            f"Missing: {sorted(missing)[:10]}"
        )

    logger.success(f"Verified all {len(expected)} endpoints are indexed")


def generate_collection(
    collection_path: str = "./data/meraki_api_collection",
    collection_name: str = "meraki_api_collection",
    model_name: str = "BAAI/bge-small-en-v1.5",
):
    """
    Generate Qdrant collection from Meraki API structure.

    Args:
        collection_path: Path to store the collection
        collection_name: Name of the collection
        model_name: Embedding model to use
    """
    logger.info("Discovering API structure...")
    api_structure = discover_api_structure()

    total_methods = sum(len(methods) for methods in api_structure.values())
    logger.info(f"Total methods discovered: {total_methods}")

    # Create collection directory if it doesn't exist
    Path(collection_path).mkdir(parents=True, exist_ok=True)

    # Initialize Qdrant client with persistent storage
    logger.info(f"Initializing Qdrant client at {collection_path}...")
    client = QdrantClient(path=collection_path)

    # Prepare documents for embedding
    logger.info("Preparing documents for embedding...")
    payload = [
        {
            "document": (
                f"method name: {method['name']}\n\ndescription: {method['description']}"
            ),
            "section": section,
            "method": method,
        }
        for section, methods in api_structure.items()
        for method in methods
    ]

    docs = [
        models.Document(text=data["document"], model=model_name) for data in payload
    ]
    ids = [point_id(data["section"], data["method"]["name"]) for data in payload]

    if len(set(ids)) != len(ids):
        raise RuntimeError("Point ID collision; endpoints would be dropped")

    # Create collection
    logger.info(f"Creating collection '{collection_name}'...")
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # Collection might not exist

    client.create_collection(
        collection_name,
        vectors_config=models.VectorParams(
            size=client.get_embedding_size(model_name), distance=models.Distance.COSINE
        ),
    )

    # Upload documents
    logger.info(f"Uploading {len(docs)} documents to collection...")
    client.upload_collection(
        collection_name,
        vectors=docs,
        ids=ids,
        payload=payload,
    )

    verify_collection_coverage(client, collection_name, api_structure)

    logger.info("Collection generation complete!")
    logger.info(f"Collection stored at: {collection_path}")
    logger.info(f"Total sections: {len(api_structure)}")
    logger.info(f"Total methods: {total_methods}")

    # Test search
    logger.info("\nTesting search with query: 'get my organizations'")
    search_result = client.query_points(
        collection_name,
        query=models.Document(text="get my organizations", model=model_name),
        limit=3,
    ).points

    logger.info("\nTop 3 results:")
    for point in search_result:
        logger.info(f"  Score: {point.score:.4f}")

        if point.payload is not None:
            logger.info(f"  Section: {point.payload['section']}")
            logger.info(f"  Method: {point.payload['method']['name']}")
            logger.info(
                f"  Description: {point.payload['method']['description'][:100]}..."
            )


if __name__ == "__main__":
    generate_collection()
