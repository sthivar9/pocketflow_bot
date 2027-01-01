from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

import httpx

from juli.tools.http_pool import get_http_client
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout, wrap_untrusted_content

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"

# Curated major open-source/dev projects checked for nightly release digests.
WATCHED_REPOS: tuple[str, ...] = (
    "python/cpython",
    "nodejs/node",
    "microsoft/vscode",
    "openai/openai-python",
    "ollama/ollama",
    "astral-sh/uv",
    "astral-sh/ruff",
    "vercel/next.js",
    "facebook/react",
    "huggingface/transformers",
    "langchain-ai/langchain",
    "docker/compose",
)


def _github_headers(token: str | None = None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "JuliBot/1.0 (pocketflow_bot)",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    secret = (token if token is not None else os.getenv("GITHUB_TOKEN", "")).strip()
    if secret:
        headers["Authorization"] = f"Bearer {secret}"
    return headers


def search_github_repos(
    query: str,
    *,
    sort: str = "stars",
    max_results: int = 5,
    client: httpx.Client | None = None,
    token: str | None = None,
) -> list[dict]:
    """Search public GitHub repositories."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("GitHub search query cannot be empty")
    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=5.0, read=10.0),
        headers=_github_headers(token),
    )
    try:
        resp = active_client.get(
            f"{GITHUB_API_BASE}/search/repositories",
            params={
                "q": clean_query,
                "sort": sort if sort in {"stars", "forks", "updated"} else "stars",
                "order": "desc",
                "per_page": max(1, min(max_results, 10)),
            },
        )
        resp.raise_for_status()
        items = resp.json().get("items") or []
        return [
            {
                "full_name": str(item.get("full_name") or ""),
                "description": str(item.get("description") or "").strip(),
                "stars": int(item.get("stargazers_count") or 0),
                "language": str(item.get("language") or "N/A"),
                "url": str(item.get("html_url") or ""),
                "updated_at": str(item.get("updated_at") or ""),
            }
            for item in items
        ]
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def get_github_repo(
    owner_repo: str,
    *,
    client: httpx.Client | None = None,
    token: str | None = None,
) -> dict:
    """Fetch metadata for a single public GitHub repository (owner/repo)."""
    clean = owner_repo.strip().strip("/")
    if "/" not in clean:
        raise ValueError("Expected 'owner/repo' format (e.g. 'python/cpython').")
    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=5.0, read=10.0),
        headers=_github_headers(token),
    )
    try:
        resp = active_client.get(f"{GITHUB_API_BASE}/repos/{clean}")
        resp.raise_for_status()
        item = resp.json()
        return {
            "full_name": str(item.get("full_name") or clean),
            "description": str(item.get("description") or "").strip(),
            "stars": int(item.get("stargazers_count") or 0),
            "forks": int(item.get("forks_count") or 0),
            "open_issues": int(item.get("open_issues_count") or 0),
            "language": str(item.get("language") or "N/A"),
            "url": str(item.get("html_url") or ""),
            "pushed_at": str(item.get("pushed_at") or ""),
        }
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def get_latest_release(
    owner_repo: str,
    *,
    client: httpx.Client | None = None,
    token: str | None = None,
) -> dict | None:
    """Fetch the latest published release for a GitHub repo (returns None if none exist)."""
    clean = owner_repo.strip().strip("/")
    if "/" not in clean:
        raise ValueError("Expected 'owner/repo' format (e.g. 'ollama/ollama').")
    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=5.0, read=10.0),
        headers=_github_headers(token),
    )
    try:
        resp = active_client.get(f"{GITHUB_API_BASE}/repos/{clean}/releases/latest")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        item = resp.json()
        body = (item.get("body") or "").strip()
        summary = " ".join(line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("#"))
        return {
            "repo": clean,
            "tag": str(item.get("tag_name") or ""),
            "name": str(item.get("name") or item.get("tag_name") or clean).strip(),
            "published_at": str(item.get("published_at") or ""),
            "url": str(item.get("html_url") or ""),
            "summary": summary[:220],
        }
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def fetch_recent_major_releases(
    repos: tuple[str, ...] | list[str] | None = None,
    *,
    within_hours: int = 36,
    max_items: int = 5,
    client: httpx.Client | None = None,
    token: str | None = None,
    now_utc: datetime | None = None,
) -> list[dict]:
    """Check major open-source repos for releases published within the last `within_hours`."""
    targets = repos or WATCHED_REPOS
    current = now_utc or datetime.now(timezone.utc)
    cutoff = current - timedelta(hours=within_hours)
    active_client = client or get_http_client(
        timeout=make_http_timeout(connect=4.0, read=6.0),
        headers=_github_headers(token),
    )
    fresh: list[dict] = []
    try:
        for repo in targets:
            try:
                rel = get_latest_release(repo, client=active_client, token=token)
            except Exception as exc:
                logger.debug("GitHub release check skipped for %s: %s", repo, exc)
                continue
            if not rel or not rel.get("published_at"):
                continue
            raw_dt = rel["published_at"]
            try:
                pub_dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if pub_dt >= cutoff:
                fresh.append(
                    {
                        "title": f"{repo} {rel['tag']} — {rel['name']}".strip(" —"),
                        "source": "GitHub",
                        "url": rel["url"],
                        "summary": rel["summary"],
                        "published_at": rel["published_at"],
                    }
                )
        fresh.sort(key=lambda x: x["published_at"], reverse=True)
        return fresh[: max(1, min(max_items, 5))]
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def _handle_github_search(ctx: ToolContext, args: dict) -> ToolResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult(ok=False, output="Missing required parameter 'query'.")
    max_results = int(args.get("max_results") or 5)
    sort = str(args.get("sort") or "stars")
    token = ctx.config.github_token or None
    try:
        repos = search_github_repos(query, sort=sort, max_results=max_results, token=token)
    except Exception as exc:
        return ToolResult(ok=False, output=f"GitHub search failed: {exc}")
    if not repos:
        return ToolResult(ok=True, output=f"No GitHub repositories found for '{query}'.")
    lines = [
        f"{idx}. {r['full_name']} ⭐ {r['stars']} ({r['language']})\n   {r['description']}\n   {r['url']}"
        for idx, r in enumerate(repos, start=1)
    ]
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content("github_search", "\n".join(lines)),
        untrusted_source="github_search",
    )


def _handle_github_repo(ctx: ToolContext, args: dict) -> ToolResult:
    repo = str(args.get("repo") or "").strip()
    if not repo:
        return ToolResult(ok=False, output="Missing required parameter 'repo' (owner/repo).")
    try:
        info = get_github_repo(repo, token=ctx.config.github_token or None)
    except Exception as exc:
        return ToolResult(ok=False, output=f"GitHub repo lookup failed: {exc}")
    text = (
        f"{info['full_name']} — {info['description']}\n"
        f"Stars: {info['stars']} | Forks: {info['forks']} | Open issues: {info['open_issues']} | "
        f"Language: {info['language']}\nURL: {info['url']}"
    )
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content(f"github_repo:{repo}", text),
        untrusted_source=f"github_repo:{repo}",
    )


def _handle_github_release(ctx: ToolContext, args: dict) -> ToolResult:
    repo = str(args.get("repo") or "").strip()
    if not repo:
        return ToolResult(ok=False, output="Missing required parameter 'repo' (owner/repo).")
    try:
        rel = get_latest_release(repo, token=ctx.config.github_token or None)
    except Exception as exc:
        return ToolResult(ok=False, output=f"GitHub release lookup failed: {exc}")
    if not rel:
        return ToolResult(ok=True, output=f"No published releases found for {repo}.")
    text = (
        f"{rel['repo']} — {rel['name']} ({rel['tag']})\n"
        f"Published: {rel['published_at']}\n"
        f"{rel['summary']}\n"
        f"URL: {rel['url']}"
    )
    return ToolResult(
        ok=True,
        output=wrap_untrusted_content(f"github_release:{repo}", text),
        untrusted_source=f"github_release:{repo}",
    )


def register_github_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="github_search_repos",
            description="Search public GitHub repositories by keyword or topic (stars, language, links).",
            parameters={"query": "string (required)", "sort": "stars|forks|updated (optional)", "max_results": "int (optional, default 5)"},
            handler=_handle_github_search,
            status_label="🐙 Searching GitHub...",
            untrusted_output=True,
        )
    )
    registry.register(
        ToolSpec(
            name="github_get_repo",
            description="Get stats and details for a GitHub repository (owner/repo).",
            parameters={"repo": "string (required, e.g. python/cpython)"},
            handler=_handle_github_repo,
            status_label="🐙 Checking GitHub repo...",
            untrusted_output=True,
        )
    )
    registry.register(
        ToolSpec(
            name="github_latest_release",
            description="Fetch the latest release notes and tag for a GitHub repository (owner/repo).",
            parameters={"repo": "string (required, e.g. ollama/ollama)"},
            handler=_handle_github_release,
            status_label="🚀 Checking latest GitHub release...",
            untrusted_output=True,
        )
    )
