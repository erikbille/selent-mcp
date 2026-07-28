"""
Offline guards that the server can reach the whole Meraki Dashboard API.

These tests run without network access or an API key. They pin the API surface
so a ``meraki`` SDK bump has to be an explicit, reviewed change rather than a
silent coverage regression. For the authoritative check against the live
OpenAPI spec, run ``scripts/check_api_coverage.py``.
"""

import asyncio
import inspect
import json
from pathlib import Path

import pytest
from fastmcp import FastMCP

from selent_mcp.api_surface import (
    EXPECTED_ENDPOINT_COUNT,
    EXPECTED_SECTIONS,
    build_dashboard,
    discover_api_methods,
    iter_endpoints,
    required_parameters,
)
from selent_mcp.services.meraki_client import MerakiClient
from selent_mcp.tools.meraki_api_tools import (
    READ_METHOD_EXCEPTIONS,
    MerakiApiTools,
    extract_summary,
    is_read_method,
    normalize_api_path,
    parse_documented_params,
    parse_json_argument,
    raw_request_metadata,
)

COLLECTION_PATH = "./data/meraki_api_collection"
COLLECTION_NAME = "meraki_api_collection"

# Parameters execute_meraki_api_*_endpoint exposes as named arguments. Anything
# else has to travel through the `kwargs` JSON blob.
TOP_LEVEL_PARAMS = {"serial", "portId", "networkId", "organizationId"}


@pytest.fixture(scope="module")
def dashboard():
    return build_dashboard()


@pytest.fixture(scope="module")
def api_methods(dashboard):
    return discover_api_methods(dashboard)


@pytest.fixture(scope="module")
def api_tools():
    """The dispatch tools wired to a placeholder key; no requests are made."""
    return MerakiApiTools(FastMCP("test"), MerakiClient("dummy-api-key"), enabled=True)


def describe(api_tools, section: str, method: str) -> dict:
    """Call the async parameter-discovery tool from a sync test."""
    return json.loads(
        asyncio.run(api_tools.get_meraki_endpoint_parameters(section, method))
    )


def test_all_expected_sections_are_present(api_methods):
    assert set(api_methods) == set(EXPECTED_SECTIONS)


def test_endpoint_count_matches_pinned_surface(api_methods):
    total = sum(len(methods) for methods in api_methods.values())
    assert total == EXPECTED_ENDPOINT_COUNT, (
        f"Discovered {total} endpoints, expected {EXPECTED_ENDPOINT_COUNT}. If the "
        "meraki SDK was bumped, run scripts/check_api_coverage.py and update "
        "EXPECTED_ENDPOINT_COUNT and EXPECTED_SECTIONS in selent_mcp/api_surface.py."
    )


def test_every_section_exposes_endpoints(api_methods):
    empty = [section for section, methods in api_methods.items() if not methods]
    assert not empty


def test_no_duplicate_method_names_across_sections(api_methods):
    """
    Method names must be globally unique.

    Search results, and the dispatch tools' (section, method) pair, both assume
    one endpoint per name; a duplicate would make one of them unreachable.
    """
    seen: dict[str, str] = {}
    duplicates = []
    for section, methods in api_methods.items():
        for method in methods:
            if method in seen:
                duplicates.append(f"{method}: {seen[method]} and {section}")
            seen[method] = section
    assert not duplicates


def test_newest_sections_are_reachable(api_methods):
    """Sections added after the 2.0.3 SDK, i.e. the previous coverage gap."""
    for section in ("campusGateway", "spaces", "wirelessController"):
        assert api_methods[section]


@pytest.mark.parametrize(
    "section,method",
    [
        ("organizations", "getOrganizations"),
        ("wirelessController", "getOrganizationWirelessControllerOverviewByDevice"),
        ("campusGateway", "createNetworkCampusGatewayCluster"),
        ("spaces", "getOrganizationSpacesIntegrateStatus"),
    ],
)
def test_representative_endpoints_resolve(dashboard, section, method):
    assert callable(getattr(getattr(dashboard, section), method))


def test_every_endpoint_is_callable_through_the_dispatch_tools(dashboard):
    """
    The tools call ``method(**params)``, so every endpoint must be
    keyword-invocable: no positional-only or var-positional parameters.
    """
    offenders = []
    for section, method, func in iter_endpoints(dashboard):
        for name, param in inspect.signature(func).parameters.items():
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.VAR_POSITIONAL,
            ):
                offenders.append(f"{section}.{method}({name}: {param.kind})")
    assert not offenders


def test_every_required_parameter_is_suppliable(dashboard):
    """
    Required parameters outside the four named slots must be reachable via
    ``kwargs``, which is merged into the call as plain keyword arguments. A
    parameter literally named ``kwargs`` would be shadowed by that blob.
    """
    offenders = []
    for section, method, func in iter_endpoints(dashboard):
        if "kwargs" in required_parameters(func):
            offenders.append(f"{section}.{method}")
    assert not offenders


def test_read_write_split_covers_every_endpoint(dashboard):
    """Each endpoint routes to exactly one of the two dispatch tools."""
    reads = writes = 0
    for _, method, _ in iter_endpoints(dashboard):
        if is_read_method(method):
            reads += 1
        else:
            writes += 1
    assert reads + writes == EXPECTED_ENDPOINT_COUNT
    assert reads and writes


def test_read_method_exceptions_exist_in_the_sdk(api_methods):
    """
    READ_METHOD_EXCEPTIONS lists GET endpoints that aren't named ``get*``.
    A stale entry would route a mutating endpoint to the read-only tool.
    """
    known = {method for methods in api_methods.values() for method in methods}
    assert READ_METHOD_EXCEPTIONS <= known


def test_read_method_classification():
    assert is_read_method("getOrganizations")
    assert is_read_method("clipDeviceCamera")
    assert not is_read_method("updateNetwork")
    assert not is_read_method("createNetworkGroupPolicy")
    assert not is_read_method("deleteNetwork")


def test_named_parameter_slots_are_all_live(dashboard):
    """
    Every parameter the dispatch tools promote to a named argument must still be
    a real required parameter somewhere in the SDK. A dead slot silently sends
    a value the endpoint never accepts.
    """
    counts: dict[str, int] = {}
    for _, _, func in iter_endpoints(dashboard):
        for name in required_parameters(func):
            counts[name] = counts.get(name, 0) + 1

    dead = sorted(TOP_LEVEL_PARAMS - set(counts))
    assert not dead, f"named slots no longer required by any endpoint: {dead}"


def test_parse_documented_params_reads_the_sdk_docstring_format():
    doc = """
        **List the clients**
        https://developer.cisco.com/meraki/api-v1/#!get-network-clients

        - networkId (string): Network ID
        - timespan (number): The timespan for which the information is fetched
        - statuses (array): Filters clients based on status
        - total_pages (integer or string): use with perPage
    """
    documented = parse_documented_params(doc)

    assert documented["networkId"] == {
        "type": "string",
        "description": "Network ID",
    }
    assert documented["statuses"]["type"] == "array"
    # SDK pagination plumbing stays hidden, matching SDK_INTERNAL_PARAMS.
    assert "total_pages" not in documented
    assert parse_documented_params(None) == {}


def test_extract_summary_strips_markdown_emphasis():
    assert extract_summary("\n  **Return an organization**\n  more\n") == (
        "Return an organization"
    )
    assert extract_summary(None) == ""


def test_no_endpoint_reports_kwargs_as_a_parameter(api_tools, api_methods):
    """
    ``**kwargs`` is the SDK's channel for optional fields, not a parameter. If it
    leaks into the parameter list, callers are told to send a literal "kwargs".
    """
    offenders = [
        f"{section}.{method}"
        for section, methods in api_methods.items()
        for method in methods
        if "kwargs" in describe(api_tools, section, method)["parameters"]
    ]
    assert not offenders


def test_every_endpoint_reports_a_description_and_parameters(api_tools, api_methods):
    """
    Every endpoint must be usable, not merely callable: the discovery tool has to
    describe what it does and surface the optional fields hidden in ``**kwargs``.
    """
    missing_description = []
    for section, methods in api_methods.items():
        for method in methods:
            result = describe(api_tools, section, method)
            assert "error" not in result, f"{section}.{method}: {result}"
            if not result["description"]:
                missing_description.append(f"{section}.{method}")
    assert not missing_description


def test_optional_kwargs_fields_are_surfaced(api_tools):
    """A regression guard for the parameters the signature alone does not show."""
    result = describe(api_tools, "networks", "getNetworkClients")
    params = result["parameters"]

    assert params["networkId"]["required"] is True
    for optional in ("timespan", "perPage", "mac", "statuses"):
        assert params[optional]["required"] is False
        assert params[optional]["pass_via"] == "kwargs"
        assert params[optional]["description"]


def test_unknown_endpoint_reports_an_error(api_tools):
    result = describe(api_tools, "networks", "getNotARealEndpoint")
    assert "error" in result


def raw_read(api_tools, **kwargs) -> dict:
    return json.loads(
        asyncio.run(api_tools.execute_meraki_api_raw_read_request(**kwargs))
    )


def raw_write(api_tools, **kwargs) -> dict:
    return json.loads(
        asyncio.run(api_tools.execute_meraki_api_raw_write_request(**kwargs))
    )


def test_raw_tools_are_registered(api_tools):
    """
    The raw tools are the only route to beta and early-access endpoints, which
    are absent from the OpenAPI spec and therefore from the SDK.
    """
    tools = asyncio.run(api_tools.mcp.get_tools())
    assert "execute_meraki_api_raw_read_request" in tools
    assert "execute_meraki_api_raw_write_request" in tools


def test_normalize_api_path_accepts_relative_paths():
    assert normalize_api_path("/networks/N_1/switch/ports/profiles") == (
        "/networks/N_1/switch/ports/profiles"
    )
    # A missing leading slash and a duplicated /api/v1 prefix are both tolerated.
    assert normalize_api_path("organizations") == "/organizations"
    assert normalize_api_path("/api/v1/organizations") == "/organizations"
    assert normalize_api_path("  /organizations  ") == "/organizations"


@pytest.mark.parametrize(
    "path",
    [
        "https://evil.example.com/steal",
        "http://evil.example.com/steal",
        "//evil.example.com/steal",
        "",
        "   ",
    ],
)
def test_normalize_api_path_rejects_non_relative_paths(path):
    """
    The path is caller-supplied and the request carries the Meraki API key, so
    anything that could redirect it to another host must be refused outright.
    """
    with pytest.raises(ValueError):
        normalize_api_path(path)


def test_raw_read_tool_refuses_a_full_url(api_tools):
    result = raw_read(api_tools, path="https://evil.example.com/steal")
    assert "must be relative" in result["error"]


def test_raw_read_tool_refuses_mutating_methods(api_tools):
    """
    The raw read tool takes no method argument, so the guard matters for the
    shared dispatcher: approving raw reads as a category must never permit a
    mutation.
    """
    result = json.loads(
        asyncio.run(
            api_tools._execute_raw_request(
                mode="read",
                method="POST",
                path="/organizations",
                body="{}",
                params="{}",
                total_pages=1,
                key_id=None,
                organizationId=None,
            )
        )
    )
    assert "cannot be run via the read-only raw tool" in result["error"]


def test_raw_write_tool_refuses_get(api_tools):
    result = raw_write(api_tools, method="GET", path="/organizations")
    assert "read-only method" in result["error"]


def test_raw_write_tool_rejects_unsupported_methods(api_tools):
    result = raw_write(api_tools, method="TRACE", path="/organizations")
    assert "Unsupported HTTP method" in result["error"]
    assert "POST" in result["supported"]


def test_raw_tools_report_invalid_json_arguments(api_tools):
    result = raw_write(
        api_tools, method="POST", path="/organizations", body="{not json"
    )
    assert "body is not valid JSON" in result["error"]

    result = raw_read(api_tools, path="/organizations", params="{not json")
    assert "params is not valid JSON" in result["error"]


def test_parse_json_argument_handles_strings_dicts_and_double_encoding():
    assert parse_json_argument('{"perPage": 10}', "params") == {"perPage": 10}
    assert parse_json_argument({"perPage": 10}, "params") == {"perPage": 10}
    assert parse_json_argument('"{\\"a\\": 1}"', "body") == {"a": 1}
    assert parse_json_argument("", "params") == {}
    assert parse_json_argument([1, 2], "body") == [1, 2]
    with pytest.raises(ValueError):
        parse_json_argument("{oops", "body")


def test_raw_request_metadata_satisfies_the_sdk_session():
    """RestSession.request reads tags[0] and operation; both must be present."""
    metadata = raw_request_metadata("POST", "/networks/N_1/switch/ports/profiles")
    assert metadata["tags"][0] == "networks"
    assert metadata["operation"]


@pytest.mark.skipif(
    not Path(COLLECTION_PATH).exists(),
    reason="search collection not generated; run scripts/generate_collection.py",
)
def test_search_index_covers_every_endpoint(api_methods):
    """
    Semantic search is how callers discover endpoints, so an endpoint absent
    from the index is unreachable in practice even though dispatch would work.
    """
    from qdrant_client import QdrantClient

    client = QdrantClient(path=COLLECTION_PATH)
    indexed: set[tuple[str, str]] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            COLLECTION_NAME, limit=500, offset=offset, with_payload=True
        )
        for point in points:
            payload = point.payload or {}
            indexed.add((payload["section"], payload["method"]["name"]))
        if offset is None:
            break

    expected = {
        (section, method)
        for section, methods in api_methods.items()
        for method in methods
    }
    assert indexed == expected
