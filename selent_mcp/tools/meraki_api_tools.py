import asyncio
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from loguru import logger
from qdrant_client import QdrantClient, models

from selent_mcp.services.meraki_client import MerakiClient

SDK_INTERNAL_PARAMS = {"total_pages", "direction", "suppress_logging"}

# The SDK documents every parameter of an endpoint in its docstring as
# "- name (type): description", including the optional query and body fields it
# only accepts through **kwargs and therefore never declares in the signature.
DOCSTRING_PARAM_PATTERN = re.compile(r"^\s*-\s+(\w+)\s+\(([^)]*)\):\s*(.*)$")

# Read-only SDK methods that don't follow the ``get*`` naming convention.
# Every other HTTP GET endpoint in the Dashboard API maps to a ``get*`` method;
# these are the exceptions, kept explicit so they stay routable through the
# read tool. Verified against the Meraki OpenAPI spec by
# scripts/check_api_coverage.py, which fails if this set drifts.
READ_METHOD_EXCEPTIONS = frozenset({"clipDeviceCamera"})


def is_read_method(method: str) -> bool:
    """
    Determine whether a Meraki SDK method is a read-only (safe) operation.

    Almost every Meraki Dashboard API read endpoint maps to an SDK method
    prefixed with ``get`` (e.g. ``getOrganizations``, ``getNetworkClients``).
    Mutating endpoints use other prefixes (``create``, ``update``, ``delete``,
    ``bind``, ``claim``, ``reboot``, etc.). A small number of GET endpoints are
    named differently and are listed in READ_METHOD_EXCEPTIONS. This lets us
    route read vs. write operations to separate tools so callers can approve
    reads as a category without granting write access.

    Args:
        method: The SDK method name (e.g. "getDevice", "updateNetwork")

    Returns:
        True if the method only reads data, False if it may mutate state.

    Example:
        >>> is_read_method("getNetworkClients")
        True
        >>> is_read_method("updateNetwork")
        False
        >>> is_read_method("clipDeviceCamera")
        True
    """
    return method.startswith("get") or method in READ_METHOD_EXCEPTIONS


def parse_documented_params(docstring: str | None) -> dict[str, dict[str, str]]:
    """
    Extract the parameters an SDK method documents in its docstring.

    Most Meraki SDK methods declare only the path parameters in their signature
    and funnel every optional query or body field through ``**kwargs``, so the
    signature alone hides the majority of what an endpoint accepts. The
    docstring lists them all, which is the only machine-readable source for the
    optional ones.

    Args:
        docstring: The SDK method's ``__doc__``.

    Returns:
        ``{param_name: {"type": ..., "description": ...}}`` for every documented
        parameter, excluding SDK-internal pagination plumbing.

    Example:
        >>> doc = "- networkId (string): Network ID\\n- timespan (number): Seconds"
        >>> sorted(parse_documented_params(doc))
        ['networkId', 'timespan']
    """
    if not docstring:
        return {}

    documented: dict[str, dict[str, str]] = {}

    for line in docstring.splitlines():
        match = DOCSTRING_PARAM_PATTERN.match(line)
        if not match:
            continue

        name, param_type, description = match.groups()
        if name in SDK_INTERNAL_PARAMS:
            continue

        documented[name] = {
            "type": param_type.strip(),
            "description": description.strip(),
        }

    return documented


def extract_summary(docstring: str | None) -> str:
    """
    Pull the one-line summary off the front of an SDK docstring.

    Args:
        docstring: The SDK method's ``__doc__``.

    Returns:
        The summary line with its Markdown emphasis stripped, or "".
    """
    if not docstring:
        return ""

    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.strip("*")

    return ""


RAW_WRITE_METHODS = ("POST", "PUT", "DELETE", "PATCH")


def parse_json_argument(value: str | dict[str, Any] | list[Any], name: str) -> Any:
    """
    Decode a tool argument that may arrive as JSON text or already parsed.

    MCP clients variously send these as a JSON string, a double-encoded JSON
    string, or a native object, so all three are accepted.

    Args:
        value: The raw argument value.
        name: Argument name, used in error messages.

    Returns:
        The decoded value; ``{}`` for an empty string or None.

    Raises:
        ValueError: If the value is a string that is not valid JSON.

    Example:
        >>> parse_json_argument('{"perPage": 10}', "params")
        {'perPage': 10}
        >>> parse_json_argument("", "params")
        {}
    """
    decoded = value if value is not None else {}

    for _ in range(2):
        if isinstance(decoded, str):
            stripped = decoded.strip()
            if not stripped:
                return {}
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as e:
                raise ValueError(f"{name} is not valid JSON: {e}") from e
        else:
            break

    return decoded


def normalize_api_path(path: str) -> str:
    """
    Validate a raw Dashboard API path and return it relative to the API root.

    Raw requests exist to reach endpoints the SDK has no method for (beta and
    early-access ones, absent from the published OpenAPI spec). The path is
    therefore caller-supplied and has to be constrained: it must be relative, so
    the SDK resolves it against the configured Meraki base URL and the API key
    can never be sent to another host.

    Args:
        path: Path relative to the API root, e.g.
            "/networks/N_123/switch/ports/profiles". A leading "/api/v1" and a
            leading/trailing space are tolerated.

    Returns:
        The normalized path with a single leading slash.

    Raises:
        ValueError: If the path is absolute, contains a scheme or host, or is
            empty.

    Example:
        >>> normalize_api_path("networks/N_1/switch/ports/profiles")
        '/networks/N_1/switch/ports/profiles'
        >>> normalize_api_path("/api/v1/organizations")
        '/organizations'
    """
    candidate = (path or "").strip()

    if not candidate:
        raise ValueError("path is required, e.g. '/networks/{networkId}/switch/ports'")

    if "://" in candidate or candidate.startswith("//"):
        raise ValueError(
            f"path must be relative to the Meraki API root, not a full URL: {path!r}. "
            "Use '/networks/N_123/switch/ports/profiles' style paths."
        )

    if not candidate.startswith("/"):
        candidate = f"/{candidate}"

    # The SDK's base_url already ends in /api/v1, so strip a duplicated prefix
    # rather than producing /api/v1/api/v1/...
    for prefix in ("/api/v1/", "/api/v1"):
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :]
            break

    if not candidate.startswith("/"):
        candidate = f"/{candidate}"

    return candidate


def raw_request_metadata(method: str, path: str) -> dict[str, Any]:
    """
    Build the metadata dict the SDK's RestSession requires.

    RestSession reads ``tags[0]`` and ``operation`` for logging and per-org rate
    limiting, so both must be present even for a raw call.

    Args:
        method: Upper-case HTTP method.
        path: Normalized API path.

    Returns:
        Metadata suitable for RestSession.get/post/put/delete.
    """
    segments = [segment for segment in path.split("/") if segment]
    tag = segments[0] if segments else "raw"

    return {"tags": [tag], "operation": f"raw{method.capitalize()}"}


def extract_non_empty_params(**kwargs: Any) -> list[str]:
    """
    Extract parameter names that have non-null and non-empty values.

    Args:
        **kwargs: Arbitrary keyword arguments to filter

    Returns:
        List of parameter names whose values are not None and not empty strings

    Example:
        >>> extract_non_empty_params(serial="Q2XX", portId="", networkId=None)
        ['serial']
    """
    return [k for k, v in kwargs.items() if v is not None and v != ""]


class MerakiApiTools:
    """
    Dynamic tool class that uses semantic search to discover and execute
    Meraki API endpoints
    """

    def __init__(
        self,
        mcp: FastMCP,
        meraki_client: MerakiClient,
        enabled: bool,
        collection_path: str = "./data/meraki_api_collection",
        collection_name: str = "meraki_api_collection",
        model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.mcp: FastMCP = mcp
        self.meraki_client: MerakiClient = meraki_client
        self.enabled: bool = enabled
        self.collection_path: str = collection_path
        self.collection_name: str = collection_name
        self.model_name: str = model_name

        # Response caching
        self._response_cache: dict[str, dict[str, Any]] = {}
        self._cache_ttl: int = 300

        # Qdrant client (lazy loaded)
        self._qdrant_client: QdrantClient | None = None

        if self.enabled:
            self._register_tools()
        else:
            logger.info("MerakiApiTools not registered (MERAKI_API_KEY not set)")

    def _get_qdrant_client(self) -> QdrantClient:
        """Lazy load Qdrant client"""
        if self._qdrant_client is None:
            Path(self.collection_path).mkdir(parents=True, exist_ok=True)
            self._qdrant_client = QdrantClient(path=self.collection_path)

        return self._qdrant_client

    def _register_tools(self):
        """Register the dynamic tools with the MCP server"""
        self.mcp.tool()(self.search_meraki_api_endpoints)
        self.mcp.tool()(self.execute_meraki_api_read_endpoint)
        self.mcp.tool()(self.execute_meraki_api_write_endpoint)
        self.mcp.tool()(self.get_meraki_endpoint_parameters)
        self.mcp.tool()(self.execute_meraki_api_raw_read_request)
        self.mcp.tool()(self.execute_meraki_api_raw_write_request)

    def _get_cache_key(self, section: str, method: str, **params: Any) -> str:
        """Generate a cache key for API responses"""
        sorted_params = sorted(params.items())
        return f"{section}.{method}:{hash(str(sorted_params))}"

    def _is_cache_valid(self, cache_entry: dict[str, Any]) -> bool:
        """Check if cache entry is still valid"""
        return time.time() - cache_entry.get("timestamp", 0) < self._cache_ttl

    def search_meraki_api_endpoints(
        self, query: str, limit: int = 5, min_score: float = 0.5
    ) -> str:
        """
        Search and discover Meraki API endpoints using semantic similarity.

        This tool uses embeddings and vector similarity search to find the
        most relevant API endpoints based on your natural language query.

        Examples:
            - "get my organizations" → organizations.getOrganizations
            - "device port configuration" → switch.getDeviceSwitchPort
            - "network clients" → networks.getNetworkClients
            - "firewall rules" → getNetworkApplianceFirewallL3FirewallRules
            - "list all devices" → organizations.getOrganizationDevices

        Args:
            query (str): Natural language search term
            limit (int): Maximum number of results to return (default: 5)
            min_score (float): Minimum similarity score 0-1 (default: 0.5)

        Returns:
            JSON string containing:
            - query: The search term used
            - results: List of matching endpoints with scores
            - usage: Instructions for next steps
        """
        try:
            client = self._get_qdrant_client()

            # Search using Qdrant semantic search
            search_results = client.query_points(
                self.collection_name,
                query=models.Document(text=query, model=self.model_name),
                limit=limit,
            ).points

            results = []
            query_lower = query.lower()
            query_words = set(query_lower.split())

            for point in search_results:
                if point.score >= min_score:
                    payload = point.payload or {}
                    method_data = payload.get("method", {})
                    method_name = method_data.get("name", "")
                    section_name = payload.get("section", "")

                    # Calculate boosted score for exact matches
                    boosted_score = point.score
                    method_lower = method_name.lower()
                    section_lower = section_name.lower()

                    key_terms = query_words - {"get", "all", "list", "my", "the"}
                    for term in key_terms:
                        if len(term) > 3:
                            # Check if method name is a simple get + term pattern
                            simple_method = f"get{term}"
                            if (
                                method_lower == simple_method
                                or method_lower == f"get{term}s"
                            ):
                                boosted_score += (
                                    0.25  # Strong boost for simple getX methods
                                )

                    # Boost if query words appear in method name
                    for word in query_words:
                        if len(word) > 3:  # Only boost meaningful words
                            if word in method_lower:
                                boosted_score += 0.08
                            if word in section_lower:
                                boosted_score += 0.04

                    # Prioritize shorter method names (simpler methods are
                    # often more useful)
                    if len(method_name) < 25:
                        boosted_score += 0.03
                    elif len(method_name) > 40:
                        boosted_score -= 0.02

                    results.append(
                        {
                            "section": section_name,
                            "method": method_name,
                            "description": method_data.get("description", "").split(
                                "\n", 1
                            )[0],
                            "score": round(point.score, 4),
                            "boosted_score": round(min(boosted_score, 1.0), 4),
                        }
                    )

            results.sort(key=lambda x: x["boosted_score"], reverse=True)

            result = {
                "query": query,
                "results": results,
                "usage": (
                    "Use get_meraki_endpoint_parameters(section, method) to "
                    "see detailed parameters, then call "
                    "execute_meraki_api_read_endpoint(section, method, ...) for "
                    "get* (read) methods or execute_meraki_api_write_endpoint("
                    "section, method, ...) for mutating methods"
                ),
            }

            return json.dumps(result, indent=2)

        except FileNotFoundError as e:
            error_result = {
                "error": str(e),
                "suggestion": (
                    "Run 'python selent_mcp/generate_collection.py <API_KEY>'"
                    " to generate the collection first"
                ),
            }
            return json.dumps(error_result, indent=2)
        except Exception as e:
            logger.error(f"Search failed: {e}")
            error_result = {
                "error": f"Search failed: {str(e)}",
            }
            return json.dumps(error_result, indent=2)

    async def get_meraki_endpoint_parameters(self, section: str, method: str) -> str:
        """
        Discover required and optional parameters for any Meraki API endpoint.

        This tool provides complete parameter documentation for API methods, including
        data types, required vs optional parameters, and default values. Use this after
        finding endpoints with search_api_endpoints and before calling
        execute_meraki_api_read_endpoint (get* methods) or
        execute_meraki_api_write_endpoint (mutating methods).

        WHEN TO USE:
        - Before making API calls to understand required parameters
        - To validate you have all necessary data before execution
        - To understand optional parameters for enhanced functionality
        - To check parameter data types for proper formatting

        Args:
            section (str): API section name from search results. Must be exact match.
            Examples:
                - "organizations" - for organization management endpoints
                - "devices" - for device-specific operations
                - "networks" - for network management
                - "appliance" - for MX security appliance features
                - "wireless" - for wireless access point management
                - "switch" - for MS switch management
                - "camera" - for MV camera management
                - "sensor" - for MT sensor management

            method (str): Exact method name from search results. Examples:
                - "getOrganizations" - list all organizations
                - "getDevice" - get device details (requires serial parameter)
                - "getNetworkClients" - list network clients (requires networkId)
                - "updateNetworkSettings" - modify network settings
                - "getOrganizationDevices" - list organization devices

        Returns:
            JSON string covering every parameter the endpoint accepts:
            {
              "section": "networks",
              "method": "getNetworkClients",
              "description": "List the clients that have used this network...",
              "parameters": {
                "networkId": {
                  "required": true,
                  "type": "str",
                  "description": "Network ID"
                },
                "timespan": {
                  "required": false,
                  "type": "number",
                  "description": "The timespan for which the information...",
                  "pass_via": "kwargs"
                }
              },
              "parameter_passing": "...",
              "usage_example": "execute_meraki_api_read_endpoint(
                    section='networks',
                    method='getNetworkClients',
                    networkId='N_12345'
                )"
            }

        Parameters marked "pass_via": "kwargs" are optional query, filter, or
        request-body fields. The Meraki SDK accepts them through **kwargs rather
        than declaring them, so send them as a JSON object in the execute tools'
        `kwargs` argument. Most endpoints expose the majority of their surface
        this way, so read the full parameter list rather than only the required
        ones.

        PARAMETER TYPES:
        - str / string: Text strings (device serials, network IDs, names)
        - int / integer / number: Numbers (timespan, perPage limits)
        - bool / boolean: True/False values (enabled/disabled settings)
        - list / array: Arrays of values (multiple device serials, IP ranges)
        - dict / object: JSON objects (configuration settings, rule definitions)

        ERROR HANDLING:
        If endpoint not found, returns suggestions to use search_api_endpoints first.

        WORKFLOW TIP:
        1. search_api_endpoints("your query") → find available methods
        2. get_endpoint_parameters(section, method) → understand requirements
        3. execute_meraki_api_read_endpoint / execute_meraki_api_write_endpoint(
           section, method, param1=value1, ...) → make the call
        """
        try:
            dashboard = self.meraki_client.get_dashboard()
            section_obj = getattr(dashboard, section)
            method_obj = getattr(section_obj, method)

            sig = inspect.signature(method_obj)
            documented = parse_documented_params(method_obj.__doc__)
            parameters = {}

            for param_name, param in sig.parameters.items():
                # **kwargs is how the SDK accepts the optional query and body
                # fields listed in the docstring. It is not itself a parameter,
                # so reporting it would tell callers to send a literal "kwargs".
                if param.kind is inspect.Parameter.VAR_KEYWORD:
                    continue

                if param_name in SDK_INTERNAL_PARAMS:
                    continue

                param_type = "Any"
                if param.annotation != inspect.Parameter.empty:
                    if hasattr(param.annotation, "__name__"):
                        param_type = param.annotation.__name__
                    else:
                        param_type = str(param.annotation)
                elif (
                    param.default != inspect.Parameter.empty
                    and param.default is not None
                ):
                    param_type = type(param.default).__name__

                param_info = {
                    "required": param.default == inspect.Parameter.empty,
                    "type": param_type,
                }

                if param_name in documented:
                    param_info["description"] = documented[param_name]["description"]

                if param.default != inspect.Parameter.empty:
                    param_info["default"] = param.default

                parameters[param_name] = param_info

            # Everything the docstring documents but the signature omits is
            # optional and travels in the `kwargs` JSON blob. This is the bulk of
            # the surface for most endpoints: timespans, paging, filters, and
            # request-body fields.
            for param_name, details in documented.items():
                if param_name in parameters:
                    continue

                parameters[param_name] = {
                    "required": False,
                    "type": details["type"],
                    "description": details["description"],
                    "pass_via": "kwargs",
                }

            required_params = [k for k, v in parameters.items() if v["required"]]
            optional_params = [k for k, v in parameters.items() if not v["required"]]

            execute_tool = (
                "execute_meraki_api_read_endpoint"
                if is_read_method(method)
                else "execute_meraki_api_write_endpoint"
            )
            result = {
                "section": section,
                "method": method,
                "description": extract_summary(method_obj.__doc__),
                "parameters": parameters,
                "usage_example": (
                    f"{execute_tool}(section='{section}', method='{method}', ...)"
                ),
                "parameter_passing": (
                    "serial, portId, networkId and organizationId are named "
                    "arguments on the execute tools. Pass every other parameter "
                    "(those marked pass_via='kwargs', plus any request body "
                    "fields) as a JSON object in the `kwargs` argument."
                ),
            }

            # Add complexity warning for endpoints with 3+ required params
            if len(required_params) >= 3:
                result["complexity_warning"] = {
                    "message": (
                        f"This endpoint requires {len(required_params)} parameters"
                    ),
                    "required_params": required_params,
                    "suggestion": (
                        "Consider using the 'parameters_guide' prompt for detailed "
                        "guidance on providing multiple parameters"
                    ),
                }

            # Add helpful summary
            result["summary"] = {
                "required_count": len(required_params),
                "optional_count": len(optional_params),
                "required_params": required_params,
            }

            return json.dumps(result, indent=2)

        except AttributeError:
            error_result = {
                "error": f"Endpoint not found: {section}.{method}",
                "suggestion": "Use search_api_endpoints to find available endpoints",
            }
            return json.dumps(error_result, indent=2)
        except Exception as e:
            logger.error(f"Failed to get endpoint parameters: {e}")
            error_result = {"error": f"Failed to get parameters: {str(e)}"}
            return json.dumps(error_result, indent=2)

    async def execute_meraki_api_read_endpoint(
        self,
        section: str,
        method: str,
        serial: str | None = None,
        portId: str | None = None,
        networkId: str | None = None,
        organizationId: str | None = None,
        key_id: str | None = None,
        kwargs: str | dict[str, Any] = "{}",
    ) -> str | dict[str, Any]:
        """
        Execute a READ-ONLY Meraki Dashboard API endpoint (safe, non-mutating).

        Use this tool for any operation that only retrieves data. It accepts
        exclusively ``get*`` SDK methods (e.g. "getDevice", "getNetworkClients",
        "getOrganizations"), which never modify configuration or state. Because
        these calls are safe, this tool can be approved once as a category to
        avoid per-call confirmation prompts. Anything that creates, updates,
        deletes, or otherwise mutates state must go through
        execute_meraki_api_write_endpoint instead.

        COMMON USAGE:
        1. Get device port configuration:
           execute_meraki_api_read_endpoint(section="switch",
                              method="getDeviceSwitchPort",
                              serial="Q2XX-XXXX-XXXX", portId="4")

        2. Get device status:
           execute_meraki_api_read_endpoint(section="devices", method="getDevice",
                              serial="Q2XX-XXXX-XXXX")

        3. Get network clients with additional parameters:
           execute_meraki_api_read_endpoint(
                section="networks",
                method="getNetworkClients",
                networkId="N_12345",
                kwargs='{"timespan": 3600, "perPage": 50}'
            )

        MULTI-KEY USAGE (MSP Mode):
        4. Execute with specific API key:
           execute_meraki_api_read_endpoint(
                section="organizations",
                method="getOrganizations",
                key_id="customer_a"
            )

        5. Auto-select key by organization:
           execute_meraki_api_read_endpoint(
                section="networks",
                method="getOrganizationNetworks",
                organizationId="123456"  # System finds correct key
            )

        Args:
            section (str): API section name (e.g., "switch", "devices", "networks")
            method (str): Read method name; must start with "get"
                (e.g., "getDeviceSwitchPort", "getDevice")
            serial (str, optional): Device serial number
            portId (str, optional): Port identifier (e.g., "4", "1", "2")
            networkId (str, optional): Network identifier
            organizationId (str, optional): Organization identifier
            key_id (str, optional): API key identifier for multi-key mode
                Examples: "customer_a", "key_1", etc.
                If not specified, uses default key or auto-selects by organizationId
            kwargs (str): JSON string containing any additional parameters
                Examples:
                    '{"timespan": 3600}'
                    '{"perPage": 50, "startingAfter": "2023-01-01"}'

        Returns:
            JSON string containing API response or error details
        """
        return await self._execute_endpoint(
            mode="read",
            section=section,
            method=method,
            serial=serial,
            portId=portId,
            networkId=networkId,
            organizationId=organizationId,
            key_id=key_id,
            kwargs=kwargs,
        )

    async def execute_meraki_api_write_endpoint(
        self,
        section: str,
        method: str,
        serial: str | None = None,
        portId: str | None = None,
        networkId: str | None = None,
        organizationId: str | None = None,
        key_id: str | None = None,
        kwargs: str | dict[str, Any] = "{}",
    ) -> str | dict[str, Any]:
        """
        Execute a WRITE / mutating Meraki Dashboard API endpoint.

        Use this tool for any operation that changes configuration or state -
        creating, updating, deleting, claiming, binding, rebooting, etc. It
        rejects ``get*`` read methods (route those through
        execute_meraki_api_read_endpoint). Because these operations modify live
        network infrastructure, they should generally require explicit
        per-call approval rather than being auto-approved as a category.

        COMMON USAGE:
        1. Update a switch port:
           execute_meraki_api_write_endpoint(
                section="switch",
                method="updateDeviceSwitchPort",
                serial="Q2XX-XXXX-XXXX",
                portId="4",
                kwargs='{"enabled": true, "vlan": 10}'
            )

        2. Update network settings:
           execute_meraki_api_write_endpoint(
                section="networks",
                method="updateNetwork",
                networkId="N_12345",
                kwargs='{"name": "New Network Name"}'
            )

        Args:
            section (str): API section name (e.g., "switch", "devices", "networks")
            method (str): Mutating method name; must NOT start with "get"
                (e.g., "updateNetwork", "createNetworkGroupPolicy", "rebootDevice")
            serial (str, optional): Device serial number
            portId (str, optional): Port identifier (e.g., "4", "1", "2")
            networkId (str, optional): Network identifier
            organizationId (str, optional): Organization identifier
            key_id (str, optional): API key identifier for multi-key mode
                Examples: "customer_a", "key_1", etc.
                If not specified, uses default key or auto-selects by organizationId
            kwargs (str): JSON string containing the request body / parameters
                Examples:
                    '{"enabled": true, "vlan": 10}'
                    '{"name": "New Name"}'

        Returns:
            JSON string containing API response or error details
        """
        return await self._execute_endpoint(
            mode="write",
            section=section,
            method=method,
            serial=serial,
            portId=portId,
            networkId=networkId,
            organizationId=organizationId,
            key_id=key_id,
            kwargs=kwargs,
        )

    async def execute_meraki_api_raw_read_request(
        self,
        path: str,
        params: str | dict[str, Any] = "{}",
        total_pages: int = 1,
        key_id: str | None = None,
        organizationId: str | None = None,
    ) -> str:
        """
        Issue a raw GET against any Meraki Dashboard API path (safe, read-only).

        Use this only when an endpoint has no SDK method, which means
        search_meraki_api_endpoints cannot find it. That is the case for beta and
        early-access endpoints: the Python SDK is generated from Meraki's
        published OpenAPI spec, which excludes them, so they are unreachable via
        execute_meraki_api_read_endpoint.

        Prefer execute_meraki_api_read_endpoint whenever a method exists -- it
        validates parameters, while this tool cannot (there is no spec to
        validate against).

        Being a GET, this is non-mutating and can be approved as a category.

        COMMON USAGE:
        1. A beta list endpoint the SDK doesn't cover:
           execute_meraki_api_raw_read_request(
                path="/networks/N_12345/switch/ports/profiles"
            )

        2. With query parameters:
           execute_meraki_api_raw_read_request(
                path="/networks/N_12345/clients",
                params='{"timespan": 3600, "perPage": 100}'
            )

        3. Fetch every page of a paginated endpoint:
           execute_meraki_api_raw_read_request(
                path="/organizations/123456/devices",
                params='{"perPage": 1000}',
                total_pages=-1
            )

        Args:
            path (str): Path relative to the API root, with IDs substituted in.
                Example: "/networks/N_12345/switch/ports/profiles".
                Must be relative -- full URLs are rejected.
            params (str): JSON object of query-string parameters.
                Example: '{"timespan": 3600, "perPage": 100}'
            total_pages (int): Pages to retrieve for paginated endpoints.
                1 (default) fetches a single page; -1 fetches all pages.
            key_id (str, optional): API key identifier for multi-key mode.
            organizationId (str, optional): Used to auto-select the API key. This
                does NOT get inserted into the path -- put the org ID in `path`.

        Returns:
            JSON string containing the API response or error details.
        """
        return await self._execute_raw_request(
            mode="read",
            method="GET",
            path=path,
            body="{}",
            params=params,
            total_pages=total_pages,
            key_id=key_id,
            organizationId=organizationId,
        )

    async def execute_meraki_api_raw_write_request(
        self,
        method: str,
        path: str,
        body: str | dict[str, Any] | list[Any] = "{}",
        params: str | dict[str, Any] = "{}",
        key_id: str | None = None,
        organizationId: str | None = None,
    ) -> str:
        """
        Issue a raw mutating request against any Meraki Dashboard API path.

        Use this only when an endpoint has no SDK method, which means
        search_meraki_api_endpoints cannot find it. That is the case for beta and
        early-access endpoints: the Python SDK is generated from Meraki's
        published OpenAPI spec, which excludes them, so they are unreachable via
        execute_meraki_api_write_endpoint.

        Prefer execute_meraki_api_write_endpoint whenever a method exists -- it
        validates parameters, while this tool cannot (there is no spec to
        validate against). Because this changes live network infrastructure with
        no validation safety net, it should require explicit per-call approval.

        COMMON USAGE:
        1. Create a beta switch port profile:
           execute_meraki_api_raw_write_request(
                method="POST",
                path="/networks/N_12345/switch/ports/profiles",
                body='{"name": "Access port", "isDefault": false}'
            )

        2. Update it:
           execute_meraki_api_raw_write_request(
                method="PUT",
                path="/networks/N_12345/switch/ports/profiles/1234",
                body='{"name": "Renamed profile"}'
            )

        3. Delete it:
           execute_meraki_api_raw_write_request(
                method="DELETE",
                path="/networks/N_12345/switch/ports/profiles/1234"
            )

        Args:
            method (str): One of "POST", "PUT", "DELETE", "PATCH".
                "GET" is rejected -- use execute_meraki_api_raw_read_request.
            path (str): Path relative to the API root, with IDs substituted in.
                Must be relative -- full URLs are rejected.
            body (str): JSON request body. Objects and arrays are both accepted.
                Example: '{"name": "Access port"}'
            params (str): JSON object of query-string parameters.
            key_id (str, optional): API key identifier for multi-key mode.
            organizationId (str, optional): Used to auto-select the API key. This
                does NOT get inserted into the path -- put the org ID in `path`.

        Returns:
            JSON string containing the API response or error details.
        """
        return await self._execute_raw_request(
            mode="write",
            method=method,
            path=path,
            body=body,
            params=params,
            total_pages=1,
            key_id=key_id,
            organizationId=organizationId,
        )

    async def _execute_raw_request(
        self,
        mode: str,
        method: str,
        path: str,
        body: str | dict[str, Any] | list[Any],
        params: str | dict[str, Any],
        total_pages: int,
        key_id: str | None,
        organizationId: str | None,
    ) -> str:
        """
        Shared execution logic for the raw read and raw write tools.

        Dispatches through the SDK's RestSession rather than a generated method,
        so authentication, retries, rate-limit handling, and pagination all still
        apply to endpoints the SDK has no method for.

        Enforces the same read/write split as the SDK-backed tools before
        dispatching, so approving raw reads as a category can never let a
        mutation through.

        Args:
            mode: "read" to allow only GET, "write" to allow only mutating verbs.
            method: HTTP method requested by the caller.
            (remaining args match the public tools)
        """
        verb = (method or "").strip().upper()

        if verb == "GET" and total_pages == 0:
            total_pages = 1

        if mode == "read" and verb != "GET":
            return json.dumps(
                {
                    "error": (
                        f"'{verb}' is a mutating method and cannot be run via the "
                        "read-only raw tool."
                    ),
                    "method": verb,
                    "path": path,
                    "suggestion": (
                        "Use execute_meraki_api_raw_write_request for POST, PUT, "
                        "DELETE and PATCH."
                    ),
                },
                indent=2,
            )

        if mode == "write" and verb == "GET":
            return json.dumps(
                {
                    "error": (
                        "'GET' is a read-only method and should not be run via "
                        "the raw write tool."
                    ),
                    "method": verb,
                    "path": path,
                    "suggestion": (
                        "Use execute_meraki_api_raw_read_request for GET requests."
                    ),
                },
                indent=2,
            )

        if verb != "GET" and verb not in RAW_WRITE_METHODS:
            return json.dumps(
                {
                    "error": f"Unsupported HTTP method: {method!r}",
                    "supported": ["GET", *RAW_WRITE_METHODS],
                },
                indent=2,
            )

        try:
            normalized_path = normalize_api_path(path)
            query_params = parse_json_argument(params, "params") or None
            request_body = parse_json_argument(body, "body")
        except ValueError as ve:
            return json.dumps(
                {
                    "error": str(ve),
                    "method": verb,
                    "path": path,
                    "suggestion": (
                        "Provide a relative path such as "
                        "'/networks/N_12345/switch/ports/profiles', and JSON "
                        "objects for body and params."
                    ),
                },
                indent=2,
            )

        cache_key = self._get_cache_key(
            "raw", f"{verb} {normalized_path}", params=query_params
        )

        if verb == "GET" and cache_key in self._response_cache:
            cache_entry = self._response_cache[cache_key]
            if self._is_cache_valid(cache_entry):
                logger.info(f"Cache hit for raw {verb} {normalized_path}")
                return cache_entry["response"]

        def _call_api():
            dashboard = self.meraki_client.get_dashboard(
                key_id=key_id, organization_id=organizationId
            )
            session = dashboard._session  # noqa: SLF001
            metadata = raw_request_metadata(verb, normalized_path)

            if verb == "GET":
                if total_pages != 1:
                    return session.get_pages(
                        metadata,
                        normalized_path,
                        params=query_params,
                        total_pages=total_pages,
                    )
                return session.get(metadata, normalized_path, params=query_params)

            if verb == "DELETE":
                return session.delete(metadata, normalized_path, params=query_params)

            caller = getattr(session, verb.lower())
            return caller(
                metadata, normalized_path, json=request_body, params=query_params
            )

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, _call_api)

            # A 204 No Content (common for DELETE) parses to None; report the
            # call as succeeded rather than returning a bare "null".
            if result is None:
                response_json = json.dumps(
                    {"status": "success", "method": verb, "path": normalized_path},
                    indent=2,
                )
            else:
                response_json = json.dumps(result, indent=2, default=str)

            if verb == "GET":
                self._response_cache[cache_key] = {
                    "response": response_json,
                    "timestamp": time.time(),
                }

            return response_json

        except Exception as e:
            logger.error(f"Raw API call failed: {e}")

            return json.dumps(
                {
                    "error": f"Raw API call failed: {str(e)}",
                    "method": verb,
                    "path": normalized_path,
                    "params": query_params,
                    "suggestion": (
                        "A 404 on a beta endpoint usually means the feature is "
                        "not enabled for this organization -- beta and "
                        "early-access endpoints require opting in via the Meraki "
                        "dashboard. Check the path and required scopes too."
                    ),
                },
                indent=2,
            )

    async def _execute_endpoint(
        self,
        mode: str,
        section: str,
        method: str,
        serial: str | None = None,
        portId: str | None = None,
        networkId: str | None = None,
        organizationId: str | None = None,
        key_id: str | None = None,
        kwargs: str | dict[str, Any] = "{}",
    ) -> str | dict[str, Any]:
        """
        Shared execution logic for the read and write endpoint tools.

        Enforces the read/write split based on ``mode`` before dispatching to
        the Meraki SDK, then handles caching, parameter parsing, and error
        formatting identically for both tools.

        Args:
            mode (str): "read" to allow only get* methods, "write" to allow only
                mutating methods. See is_read_method for classification details.
            (remaining args match the public tools)
        """
        if mode == "read" and not is_read_method(method):
            return json.dumps(
                {
                    "error": (
                        f"'{method}' is a mutating operation and cannot be run "
                        "via the read-only tool."
                    ),
                    "section": section,
                    "method": method,
                    "suggestion": (
                        "Use execute_meraki_api_write_endpoint for create/update/"
                        "delete and other operations that change state."
                    ),
                },
                indent=2,
            )

        if mode == "write" and is_read_method(method):
            return json.dumps(
                {
                    "error": (
                        f"'{method}' is a read-only operation and should not be "
                        "run via the write tool."
                    ),
                    "section": section,
                    "method": method,
                    "suggestion": (
                        "Use execute_meraki_api_read_endpoint for get* (read) "
                        "operations."
                    ),
                },
                indent=2,
            )

        try:
            cache_key = self._get_cache_key(
                section,
                method,
                serial=serial,
                portId=portId,
                networkId=networkId,
                organizationId=organizationId,
                kwargs=kwargs,
            )

            if is_read_method(method) and cache_key in self._response_cache:
                cache_entry = self._response_cache[cache_key]
                if self._is_cache_valid(cache_entry):
                    logger.info(f"Cache hit for {section}.{method}")
                    return cache_entry["response"]

            def _call_api():
                # Get dashboard with key selection support
                dashboard = self.meraki_client.get_dashboard(
                    key_id=key_id, organization_id=organizationId
                )
                section_obj = getattr(dashboard, section)
                method_obj = getattr(section_obj, method)

                all_params = {
                    "serial": serial,
                    "portId": portId,
                    "networkId": networkId,
                    "organizationId": organizationId,
                }

                try:
                    extra_params = kwargs
                    # Accept kwargs as a JSON string, a double-encoded JSON
                    # string, or an already-parsed dict (the tool signature
                    # allows both str and dict).
                    for _ in range(2):
                        if isinstance(extra_params, str):
                            stripped = extra_params.strip()
                            extra_params = json.loads(stripped) if stripped else {}
                        else:
                            break
                    if isinstance(extra_params, dict):
                        all_params.update(extra_params)
                    elif extra_params:
                        logger.warning(
                            "Ignoring kwargs: expected object, got "
                            f"{type(extra_params).__name__}"
                        )
                except (json.JSONDecodeError, TypeError) as e:
                    logger.warning(f"Invalid additional_params JSON: {e}")

                filtered_params = {
                    k: v for k, v in all_params.items() if v is not None and v != ""
                }

                sig = inspect.signature(method_obj)
                missing_params = []

                for param_name, param in sig.parameters.items():
                    # **kwargs carries the endpoint's optional fields; it is
                    # never itself something the caller has to supply.
                    if param.kind is inspect.Parameter.VAR_KEYWORD:
                        continue

                    if (
                        param.default == inspect.Parameter.empty
                        and param_name not in filtered_params
                    ):
                        missing_params.append(param_name)

                if missing_params:
                    raise ValueError(
                        f"Missing required parameters: {', '.join(missing_params)}"
                    )

                return method_obj(**filtered_params)

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, _call_api)

            response_json = json.dumps(result, indent=2, default=str)
            if is_read_method(method):
                self._response_cache[cache_key] = {
                    "response": response_json,
                    "timestamp": time.time(),
                }

            return response_json

        except ValueError as ve:
            error_result = {
                "error": str(ve),
                "section": section,
                "method": method,
                "provided_params": extract_non_empty_params(
                    serial=serial,
                    portId=portId,
                    networkId=networkId,
                    organizationId=organizationId,
                ),
                "additional_params_provided": kwargs,
                "suggestion": (
                    "Use get_meraki_endpoint_parameters to see all required parameters"
                ),
            }
            return json.dumps(error_result, indent=2)

        except AttributeError:
            error_result = {
                "error": f"Endpoint '{section}.{method}' not found",
                "suggestion": (
                    "Use search_meraki_api_endpoints to find the correct endpoint"
                ),
            }
            return json.dumps(error_result, indent=2)

        except Exception as e:
            logger.error(f"API call failed: {e}")

            error_result: dict[str, Any] = {
                "error": f"API call failed: {str(e)}",
                "section": section,
                "method": method,
                "provided_params": extract_non_empty_params(
                    serial=serial,
                    portId=portId,
                    networkId=networkId,
                    organizationId=organizationId,
                ),
            }

            if kwargs:
                error_result["additional_params"] = kwargs

            return json.dumps(error_result, indent=2)
