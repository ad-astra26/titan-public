"""web_search helper — thin adapter over knowledge_router + knowledge_dispatcher."""
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class WebSearchHelper:
    """Web-search agno-tool. Agency asks, we dispatch."""

    def __init__(self,
                 searxng_url: str = "http://localhost:8080/search",
                 firecrawl_api_key: str = "",
                 cache_db_path: Optional[str] = None,
                 cache_size_cap: int = 10_000,
                 health_path: Optional[str] = None,
                 decision_log_path: Optional[str] = None,
                 budgets: Optional[Dict[str, int]] = None):
        from titan_hcl.core.shadow_data_dir import resolve_data_path as _rdp  # TITAN_DATA_DIR-aware default
        cache_db_path = cache_db_path or _rdp("data/search_cache.db")
        health_path = health_path or _rdp("data/knowledge_pipeline_health.json")
        decision_log_path = decision_log_path or _rdp("data/logs/knowledge_router_decisions.jsonl")
        self._searxng_url = searxng_url
        self._firecrawl_key = firecrawl_api_key  # preserved for introspection
        self._cache_db_path = cache_db_path
        self._cache_size_cap = cache_size_cap
        self._health_path = health_path
        self._decision_log_path = decision_log_path
        self._budgets: Dict[str, int] = dict(budgets) if budgets else {}
        self._cache = None
        self._health = None
        self._dispatch_inflight: dict = {}

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web and scrape pages for research"

    @property
    def capabilities(self) -> list[str]:
        return ["search", "scrape", "summarize"]

    @property
    def resource_cost(self) -> str:
        return "medium"

    @property
    def latency(self) -> str:
        return "medium"

    @property
    def enriches(self) -> list[str]:
        return ["mind"]

    @property
    def requires_sandbox(self) -> bool:
        return False

    # ── Lazy cache construction ─────────────────────────────────────

    def _ensure_cache(self):
        """Build KnowledgeCache on first use."""
        if self._cache is not None:
            return self._cache
        try:
            from titan_hcl.logic.knowledge_cache import KnowledgeCache
            self._cache = KnowledgeCache(
                db_path=self._cache_db_path,
                size_cap=self._cache_size_cap)
            logger.info("[WebSearch] KnowledgeCache ready (%s)",
                        self._cache_db_path)
        except Exception as e:
            logger.warning("[WebSearch] KnowledgeCache init failed: %s — "
                           "proceeding without cache", e)
        return self._cache

    def _ensure_health(self):
        """Build HealthTracker lazily (same shared health.json file)."""
        if self._health is not None:
            return self._health
        try:
            from titan_hcl.logic.knowledge_health import HealthTracker
            self._health = HealthTracker(
                health_path=self._health_path,
                decision_log_path=self._decision_log_path,
                budgets=self._budgets)
            logger.info("[WebSearch] HealthTracker ready (%s, %d budgets)",
                        self._health_path, len(self._budgets))
        except Exception as e:
            logger.warning("[WebSearch] HealthTracker init failed: %s — "
                           "proceeding without circuit breaker", e)
        return self._health

    # ── Execute ─────────────────────────────────────────────────────

    async def execute(self, params: dict) -> dict:
        """Run an agency web search via the knowledge pipeline."""
        query = (params.get("query") or "").strip()

        if not query:
            return {"success": False, "result": "",
                    "enrichment_data": {},
                    "error": "No query provided"}

        from titan_hcl.logic.knowledge_dispatcher import dispatch

        cache = self._ensure_cache()
        health = self._ensure_health()
        try:
            out = await dispatch(
                topic=query,
                cache=cache,
                sage=None,  # raw mode — agency tool doesn't need distillation
                raw_results=True,
                searxng_url=self._searxng_url,
                inflight=self._dispatch_inflight,
                timeout_per_backend=15.0,
                health=health,
                requestor="agency.web_search",
            )
        except Exception as e:
            logger.warning("[WebSearch] dispatch error: %s", e)
            return {"success": False, "result": "",
                    "enrichment_data": {},
                    "error": f"dispatch: {e}"}

        if out.rejected:
            return {"success": False, "result": "",
                    "enrichment_data": {},
                    "error": "Query rejected (Titan-internal name)"}

        if not out.success or out.result is None:
            return {"success": False, "result": "",
                    "enrichment_data": {},
                    "error": (f"no backend succeeded "
                              f"(attempts={out.attempts})")}

        # Cap body to agency's response budget
        body = out.result.raw_text or ""
        return {
            "success": True,
            "result": body[:600],
            "enrichment_data": {
                "mind": [0],
                "boost": 0.06 if out.cache_hit else 0.05,
                "backend": out.backend_used,
                "cache_hit": out.cache_hit,
                "query_type": out.query_type.value,
            },
            "error": None,
        }

    def status(self) -> str:
        """Report availability based on config presence (no network probe)."""
        if self._searxng_url:
            return "available"
        return "unavailable"
