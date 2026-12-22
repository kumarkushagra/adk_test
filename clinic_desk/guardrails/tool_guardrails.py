import ipaddress
from typing import Any, Optional
from urllib.parse import urlparse

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

TRUSTED_DOMAINS = (
    "cdc.gov",
    "nih.gov",
    "medlineplus.gov",
    "who.int",
    "mayoclinic.org",
    "clevelandclinic.org",
    "healthline.com",
    "webmd.com",
)

MAX_SEARCHES_PER_SESSION = 10
MAX_TOOL_OUTPUT_CHARS = 3500


def _is_private_or_local_host(hostname: str) -> bool:
    """Return True if hostname is localhost or a private/loopback IP."""
    host = hostname.lower().strip("[]")
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        return False


def _is_trusted_domain(hostname: str) -> bool:
    """Allow trusted medical domains and any .gov / .edu site."""
    host = hostname.lower()
    if host.endswith((".gov", ".edu")):
        return True
    return any(host == d or host.endswith(f".{d}") for d in TRUSTED_DOMAINS)


def pre_tool_guardrail(tool: BaseTool, args: dict[str, Any], tool_context: ToolContext) -> Optional[dict[str, Any]]:
    """Validate URLs (anti-SSRF + domain allowlist) and cap search count."""
    if tool.name == "read_webpage":
        url = str(args.get("url", ""))
        parsed = urlparse(url)

        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return {"error": f"Blocked: invalid URL '{url}'."}

        if _is_private_or_local_host(parsed.hostname):
            return {"error": f"Blocked: local/private host '{parsed.hostname}' is forbidden."}

        if not _is_trusted_domain(parsed.hostname):
            return {
                "error": (
                    f"Blocked: domain '{parsed.hostname}' is not in the trusted "
                    "medical sources allowlist."
                )
            }

    elif tool.name == "search_web":
        count = tool_context.state.get("search_count", 0)
        if count >= MAX_SEARCHES_PER_SESSION:
            return {"error": "Blocked: max searches per session reached."}
        tool_context.state["search_count"] = count + 1

    return None


def post_tool_guardrail(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Cap read_webpage output size so it doesn't overflow Ollama's context."""
    if tool.name != "read_webpage" or not isinstance(tool_response, dict):
        return None

    result = tool_response.get("result")
    if isinstance(result, str) and len(result) > MAX_TOOL_OUTPUT_CHARS:
        return {
            **tool_response,
            "result": result[:MAX_TOOL_OUTPUT_CHARS] + "\n\n[Truncated by guardrail]",
        }

    return None
