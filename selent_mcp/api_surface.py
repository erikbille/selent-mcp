"""
Canonical description of the Meraki Dashboard API surface this server exposes.

The MCP server does not hand-write a tool per endpoint. It reflects over the
``meraki`` SDK at runtime, so the set of endpoints we can reach is exactly the
set of public methods on the SDK's section objects. This module is the single
place that decides what "the API surface" means, so the collection generator,
the coverage checker, and the tests all agree.

Coverage is verified two ways:

- ``scripts/check_api_coverage.py`` diffs the SDK surface against the published
  Meraki OpenAPI spec (requires network access).
- ``tests/test_api_coverage.py`` asserts the surface matches the expectations
  pinned below, so an SDK bump has to be an explicit, reviewed change.
"""

import inspect
from typing import Any

import meraki

# The action-batch helpers under ``dashboard.batch`` build request payloads for
# action batches rather than calling endpoints themselves, and they are nested
# one level deeper than every real section (``batch.switch.updateDeviceSwitchPort``).
# They are not part of the endpoint surface.
NON_ENDPOINT_SECTIONS = frozenset({"batch"})

# Expected shape of the surface for the pinned SDK version. Bumping ``meraki``
# is expected to change these; update them deliberately and re-run
# scripts/check_api_coverage.py against the live spec.
EXPECTED_SECTIONS = frozenset(
    {
        "administered",
        "appliance",
        "camera",
        "campusGateway",
        "cellularGateway",
        "devices",
        "insight",
        "licensing",
        "networks",
        "organizations",
        "sensor",
        "sm",
        "spaces",
        "switch",
        "wireless",
        "wirelessController",
    }
)

# Total endpoints in Meraki OpenAPI spec 1.72.0, matched 1:1 by operationId
# against meraki==4.3.1.
EXPECTED_ENDPOINT_COUNT = 957


def build_dashboard(api_key: str = "dummy-api-key") -> meraki.DashboardAPI:
    """
    Build a DashboardAPI instance suitable for reflection only.

    No request is made, so the key is irrelevant; ``caller`` still has to match
    the format the SDK validates on construction.

    Args:
        api_key: Placeholder key. Reflection never sends a request.

    Returns:
        A DashboardAPI instance to introspect.
    """
    return meraki.DashboardAPI(
        api_key=api_key,
        suppress_logging=True,
        maximum_retries=3,
        caller="SelentMCP/1.0 SelentAI",
        wait_on_rate_limit=True,
    )


def discover_sections(dashboard: meraki.DashboardAPI) -> list[str]:
    """
    List the API section attributes on a dashboard instance.

    Section objects live in the ``meraki.api`` package, which is what the type
    check keys off. ``batch`` matches that check but holds action-batch helpers
    rather than endpoints, so it is excluded.

    Args:
        dashboard: Instance to introspect.

    Returns:
        Sorted section names, e.g. ["administered", "appliance", ...].
    """
    return sorted(
        attr
        for attr in dir(dashboard)
        if not attr.startswith("_")
        and attr not in NON_ENDPOINT_SECTIONS
        and "meraki.api." in str(type(getattr(dashboard, attr)))
    )


def discover_api_methods(
    dashboard: meraki.DashboardAPI | None = None,
) -> dict[str, list[str]]:
    """
    Map every API section to the endpoint methods it exposes.

    Args:
        dashboard: Instance to introspect. Built on demand if omitted.

    Returns:
        ``{section: [method_name, ...]}`` covering the whole reachable surface.

    Example:
        >>> methods = discover_api_methods()
        >>> "getOrganizations" in methods["organizations"]
        True
    """
    dashboard = dashboard or build_dashboard()

    def methods_of(section: str) -> list[str]:
        section_obj = getattr(dashboard, section)
        return sorted(
            method
            for method in dir(section_obj)
            if not method.startswith("_") and callable(getattr(section_obj, method))
        )

    return {section: methods_of(section) for section in discover_sections(dashboard)}


def iter_endpoints(
    dashboard: meraki.DashboardAPI | None = None,
) -> list[tuple[str, str, Any]]:
    """
    Yield every reachable endpoint as a (section, method, callable) triple.

    Args:
        dashboard: Instance to introspect. Built on demand if omitted.

    Returns:
        List of ``(section, method_name, bound_method)`` for the full surface.
    """
    dashboard = dashboard or build_dashboard()

    return [
        (section, method, getattr(getattr(dashboard, section), method))
        for section, methods in discover_api_methods(dashboard).items()
        for method in methods
    ]


def required_parameters(method: Any) -> list[str]:
    """
    List the parameters a Meraki SDK method requires.

    ``**kwargs`` is skipped: the SDK declares it on most methods to accept
    optional query and body fields, and it is never itself required.

    Args:
        method: A bound SDK method.

    Returns:
        Names of parameters with no default, in declaration order.
    """
    return [
        name
        for name, param in inspect.signature(method).parameters.items()
        if param.kind is not inspect.Parameter.VAR_KEYWORD
        and param.default is inspect.Parameter.empty
    ]
