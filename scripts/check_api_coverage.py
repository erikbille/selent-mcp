"""
Verify the MCP server can reach every endpoint in the Meraki Dashboard API.

Diffs three views of the API surface against each other:

1. The published Meraki OpenAPI spec (the authoritative endpoint list).
2. The methods the pinned ``meraki`` SDK exposes, which is what the server
   reflects over to dispatch calls.
3. The generated Qdrant collection, which is how endpoints are discovered --
   an endpoint the server can call but cannot surface in search is only
   reachable by a caller that already knows its name.

Exits non-zero on any drift, so this can gate CI. Requires network access to
fetch the spec.

Usage:
    uv run python scripts/check_api_coverage.py
    uv run python scripts/check_api_coverage.py --collection-path ./other/collection
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from loguru import logger

from selent_mcp.api_surface import (
    EXPECTED_ENDPOINT_COUNT,
    EXPECTED_SECTIONS,
    discover_api_methods,
)
from selent_mcp.tools.meraki_api_tools import READ_METHOD_EXCEPTIONS, is_read_method

SPEC_URL = "https://raw.githubusercontent.com/meraki/openapi/master/openapi/spec3.json"


def fetch_spec_operations(spec_url: str = SPEC_URL) -> dict[str, str]:
    """
    Fetch the Meraki OpenAPI spec and map each operationId to its HTTP verb.

    The SDK generates one method per operationId, so operationIds are directly
    comparable to SDK method names.

    Args:
        spec_url: Location of the OpenAPI document.

    Returns:
        ``{operationId: "GET" | "POST" | "PUT" | "DELETE"}``.
    """
    with urllib.request.urlopen(spec_url) as response:  # noqa: S310
        spec = json.load(response)

    logger.info(f"Fetched OpenAPI spec version {spec.get('info', {}).get('version')}")

    verbs = {"get", "post", "put", "delete", "patch"}

    return {
        operation["operationId"]: verb.upper()
        for path_item in spec["paths"].values()
        for verb, operation in path_item.items()
        if verb in verbs and operation.get("operationId")
    }


def collection_methods(collection_path: str, collection_name: str) -> set[str] | None:
    """
    Read the method names indexed in the generated Qdrant collection.

    Args:
        collection_path: On-disk path to the collection.
        collection_name: Name of the collection within that store.

    Returns:
        Indexed method names, or None if the collection has not been generated.
    """
    if not Path(collection_path).exists():
        return None

    from qdrant_client import QdrantClient

    client = QdrantClient(path=collection_path)
    methods: set[str] = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name, limit=500, offset=offset, with_payload=True
        )
        methods.update((point.payload or {})["method"]["name"] for point in points)
        if offset is None:
            break

    return methods


def report(label: str, items: set[str]) -> bool:
    """
    Log a drift set and report whether it was empty.

    Args:
        label: Human-readable description of the discrepancy.
        items: The offending names.

    Returns:
        True if there was no drift.
    """
    if not items:
        logger.success(f"{label}: none")
        return True

    logger.error(f"{label}: {len(items)}")
    for item in sorted(items):
        logger.error(f"    {item}")

    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-url", default=SPEC_URL)
    parser.add_argument("--collection-path", default="./data/meraki_api_collection")
    parser.add_argument("--collection-name", default="meraki_api_collection")
    args = parser.parse_args()

    spec_verbs = fetch_spec_operations(args.spec_url)
    sdk_sections = discover_api_methods()
    sdk_methods = {method for methods in sdk_sections.values() for method in methods}

    logger.info(
        f"spec endpoints: {len(spec_verbs)} | "
        f"SDK methods: {len(sdk_methods)} across {len(sdk_sections)} sections"
    )

    checks = [
        report("Spec endpoints missing from the SDK", set(spec_verbs) - sdk_methods),
        report("SDK methods absent from the spec", sdk_methods - set(spec_verbs)),
        report(
            "Sections not in EXPECTED_SECTIONS (update selent_mcp/api_surface.py)",
            set(sdk_sections) - set(EXPECTED_SECTIONS),
        ),
        report(
            "Sections in EXPECTED_SECTIONS but gone from the SDK",
            set(EXPECTED_SECTIONS) - set(sdk_sections),
        ),
        # A GET endpoint the read tool rejects is still reachable through the
        # write tool, but it would wrongly demand write approval.
        report(
            "GET endpoints misrouted to the write tool (add to READ_METHOD_EXCEPTIONS)",
            {
                m
                for m, verb in spec_verbs.items()
                if verb == "GET" and not is_read_method(m)
            },
        ),
        # The reverse is worse: a mutating endpoint the read tool would accept.
        report(
            "Mutating endpoints the read tool would accept",
            {
                m
                for m, verb in spec_verbs.items()
                if verb != "GET" and is_read_method(m)
            },
        ),
        report(
            "Stale READ_METHOD_EXCEPTIONS entries",
            {m for m in READ_METHOD_EXCEPTIONS if spec_verbs.get(m) != "GET"},
        ),
    ]

    if len(sdk_methods) != EXPECTED_ENDPOINT_COUNT:
        logger.error(
            f"Endpoint count is {len(sdk_methods)}, expected "
            f"{EXPECTED_ENDPOINT_COUNT}. Update EXPECTED_ENDPOINT_COUNT in "
            "selent_mcp/api_surface.py if this is an intentional SDK bump."
        )
        checks.append(False)

    indexed = collection_methods(args.collection_path, args.collection_name)
    if indexed is None:
        logger.warning(
            f"No collection at {args.collection_path}; skipping search-index check. "
            "Run scripts/generate_collection.py to build it."
        )
    else:
        logger.info(f"indexed methods: {len(indexed)}")
        checks.append(
            report("Endpoints missing from the search index", sdk_methods - indexed)
        )
        checks.append(
            report("Indexed methods with no SDK counterpart", indexed - sdk_methods)
        )

    if all(checks):
        logger.success(
            f"100% coverage: all {len(spec_verbs)} Meraki Dashboard API endpoints "
            "are reachable."
        )
        return 0

    logger.error("Coverage check failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
