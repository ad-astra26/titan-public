"""logic/meditation.py 6-hour "Small Epoch": Score mempool via LLM, migrate to persistent, consolidate Cognee.
V2.1: Per-node scoring with sigmoid decay classification. Nodes are classified into candidates/fading/dead by
mempool weight. Only candidates get LLM-scored. Above threshold → promote. Below → keep or prune.
"""
import json
import logging
import os
import re
import time

import httpx

from titan_hcl.params import get_params
from titan_hcl.utils.crypto import generate_state_hash

logger = logging.getLogger(__name__)

# Regex patterns for PII scrubbing
_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_WALLET_RE = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{32,44}\b")  # Base58 Solana addresses
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")
_IP_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")

# System prompt for memory scoring
SCORING_PROMPT = """You are a memory evaluation system for a sovereign AI agent.
Score the following memory interaction on two dimensions:
1. VALUE (0-100): How important is this memory for long-term retention?
   Consider: novelty, utility for future decisions, emotional significance, learning value.
2. INTENSITY (1-10): How emotionally significant is this interaction?
   1=mundane, 5=notable, 10=life-changing for the agent.

Respond with ONLY a JSON object: {"value": <number>, "intensity": <number>}"""


def _eel_weak_delta() -> float:
    """EEL A2 — the weak-confirm magnitude (silence default) from `titan_params.toml [eel.confirm]`. Bootstrap
    default 0.3.
    """
    try:
        return float(get_params("eel").get("confirm", {}).get("delta_weak", 0.3))
    except Exception:
        return 0.3


def classify_research_node(node: dict, weak_delta: float) -> tuple[str, float]:
    """EEL Pillar A / A2 — the confirmation-gated promote decision for an `acquired:research` node, factored out so
    it is unit-testable.
    """
    cs = float(node.get("confirmation_score") or 0.0)
    if abs(cs) < 1e-9:
        cs = float(weak_delta)
        node["confirmation_score"] = cs
        node["confirm_turns_left"] = None
    return ("promote" if cs > 0.0 else "prune", cs)


class MeditationEpoch:
    """Controls the 6-hour Small Epoch where the agent processes its mempool, scores memories via LLMs, and migrates
    them to persistent wisdom.
    """

    def __init__(self, memory_graph, network_client, config: dict = None,
                 social_graph=None):
        """Args: memory_graph: TieredMemoryGraph instance containing the mempool. network_client: HybridNetworkClient for
        blockchain fee negotiation. config: [inference] section from config.toml. social_graph: Optional SocialGraph —
        used for periodic ledger cleanup ( R4 fix). None is safe for subprocess lightweight-mode callers.
        """
        config = config or {}
        self._config = config
        self.memory = memory_graph
        self.network = network_client
        self._social_graph = social_graph

        # LLM provider config
        self.provider = config.get("inference_provider", "openrouter").lower()

        if self.provider == "venice":
            self.api_key = config.get("venice_api_key", "")
            self.base_url = "https://api.venice.ai/api/v1"
            self.model = "llama-3.3-70b"
        elif self.provider == "openrouter":
            self.api_key = config.get("openrouter_api_key", "")
            self.base_url = "https://openrouter.ai/api/v1"
            self.model = "meta-llama/llama-3.3-70b-instruct:free"
        else:
            self.api_key = config.get("custom_llm_api_key", "")
            self.base_url = "https://api.openai.com/v1"
            self.model = "gpt-4o-mini"

        self._llm_distill_api_base: str = (
            f"http://127.0.0.1:{int(get_params("api").get('port', 7777))}"
        )
        self._llm_distill_internal_key: str = (
            get_params("api").get("internal_key", "") or "")

        # Epoch counter for info banner
        self._epoch_counter = 0

        # Privacy filter redaction audit counter
        self._pii_redaction_total = 0

        # PhotonClient — wired by TitanHCL.__init__ if helius_rpc_url is set
        self._photon = None

        # Vault hash-chain: cache latest root between commits
        self._cached_vault_root = None

    # -------------------------------------------------------------------------
    # Privacy Scrubbing
    # -------------------------------------------------------------------------
    def _scrub_privacy(self, raw_text: str) -> str:
        """Anonymize PII before sending to cloud inference. Replaces emails, wallet addresses, phone numbers, and IP
        addresses.
        """
        scrubbed = _EMAIL_RE.sub("[EMAIL_REDACTED]", raw_text)
        scrubbed = _WALLET_RE.sub("[WALLET_REDACTED]", scrubbed)
        scrubbed = _PHONE_RE.sub("[PHONE_REDACTED]", scrubbed)
        scrubbed = _IP_RE.sub("[IP_REDACTED]", scrubbed)
        return scrubbed

    # -------------------------------------------------------------------------
    # LLM Scoring
    # -------------------------------------------------------------------------
    async def get_hippocampus_score(
        self, memory_batch: list
    ) -> tuple[float, int]:
        """Score memories via Cloud API (OpenRouter/Venice) or Local Ollama fallback."""
        scrubbed_data = [
            self._scrub_privacy(m.get("user_prompt", "")) for m in memory_batch
        ]
        combined_text = "\n".join(scrubbed_data)

        # Apply configurable privacy filter before sending to any cloud API
        privacy_cfg = get_params("privacy")
        combined_text = self._apply_privacy_filter(combined_text, privacy_cfg)

        if self.api_key:
            try:
                return await self._cloud_score(combined_text)
            except Exception as e:
                logger.warning(
                    "[Meditation] Cloud scoring failed: %s. Falling back to /v4/llm-distill.", e
                )
                return await self._ollama_cloud_score(combined_text)
        elif self._llm_distill_internal_key:
            logger.info(
                "[Meditation] No primary API key — using /v4/llm-distill.")
            return await self._ollama_cloud_score(combined_text)
        else:
            logger.info("[Meditation] No API keys available — using heuristic scoring.")
            return self._heuristic_score(combined_text)

    def _apply_privacy_filter(self, text: str, privacy_cfg: dict) -> str:
        """Apply outbound PII sanitizer if enabled in config."""
        if not privacy_cfg.get("enabled", False):
            return text
        from titan_hcl.utils.privacy import sanitize_outbound
        active = privacy_cfg.get("patterns", None)
        sanitized, redacted = sanitize_outbound(text, active)
        if redacted > 0:
            self._pii_redaction_total += redacted
        return sanitized

    async def _cloud_score(self, text: str) -> tuple[float, int]:
        """Score via cloud LLM (OpenRouter/Venice/OpenAI-compatible)."""
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "X-No-Log": "true",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SCORING_PROMPT},
                        {
                            "role": "user",
                            "content": f"Memory to evaluate:\n{text}",
                        },
                    ],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"].strip()
        return self._parse_score_response(content)

    async def _ollama_cloud_score(self, text: str) -> tuple[float, int]:
        """Score via Ollama Cloud through /v4/llm-distill ( Chunk χ)."""
        if not self._llm_distill_internal_key:
            logger.warning(
                "[Meditation] No internal_key for /v4/llm-distill — "
                "using heuristic score")
            return self._heuristic_score(text)
        try:
            from titan_hcl.inference import get_model_for_task
            from titan_hcl.logic.llm_distill_client import (
                distill_via_http_async)
            model = get_model_for_task("meditation_scoring")
            content = await distill_via_http_async(
                text=f"Memory to evaluate:\n{text}",
                instruction=SCORING_PROMPT,
                api_base=self._llm_distill_api_base,
                internal_key=self._llm_distill_internal_key,
                model=model,
                max_tokens=100,
                temperature=0.1,
                consumer="meditation_scoring",
                timeout_s=25.0,
            )
            if content:
                return self._parse_score_response(content)
            return self._heuristic_score(text)
        except Exception as e:
            logger.warning(
                "[Meditation] /v4/llm-distill scoring failed: %s — using heuristic",
                e)
            return self._heuristic_score(text)

    def _parse_score_response(self, content: str) -> tuple[float, int]:
        """Parse JSON score response from LLM. Falls back to heuristic on parse failure."""
        try:
            # Try to extract JSON from potentially wrapped response
            json_match = re.search(r"\{[^}]+\}", content)
            if json_match:
                parsed = json.loads(json_match.group())
                value = max(0.0, min(100.0, float(parsed.get("value", 50))))
                intensity = max(1, min(10, int(parsed.get("intensity", 5))))
                return (value, intensity)
        except (json.JSONDecodeError, ValueError, KeyError):
            pass

        logger.debug("[Meditation] Could not parse LLM score: %s", content[:100])
        return (50.0, 5)

    def _heuristic_score(self, text: str) -> tuple[float, int]:
        """Simple heuristic scoring when no LLM is available."""
        # Score based on text length and keyword signals
        length_score = min(40.0, len(text) * 0.5)

        high_value_keywords = {
            "sol", "solana", "wallet", "transaction", "learned", "important",
            "remember", "directive", "growth", "sovereign", "belief",
        }
        keyword_hits = sum(1 for w in text.lower().split() if w in high_value_keywords)
        keyword_score = min(40.0, keyword_hits * 8.0)

        value = min(100.0, length_score + keyword_score + 20.0)
        intensity = min(10, max(1, keyword_hits + 3))
        return (value, intensity)

    # -------------------------------------------------------------------------
    # Small Epoch Execution
    # -------------------------------------------------------------------------
    async def run_small_epoch(self):
        """The 6-hour meditation sprint (v2.1 — per-node scoring with sigmoid decay):"""
        self._epoch_counter += 1

        if self._social_graph is not None and self._epoch_counter % 100 == 0:
            try:
                removed = await self._social_graph.ledger_cleanup_async(
                    max_age_seconds=7 * 86400)
                if removed:
                    logger.info(
                        "[Meditation] Ledger failsafe cleanup: removed %d "
                        "entries older than 7d (epoch=%d)",
                        removed, self._epoch_counter)
            except Exception as e:
                logger.warning("[Meditation] Ledger cleanup failed: %s", e)

        # Step 1: Classify mempool by sigmoid decay weight
        candidates, fading, dead = await self.memory.fetch_mempool_classified()
        total = len(candidates) + len(fading) + len(dead)

        if total == 0:
            logger.info("[Meditation] Nothing in mempool.")
            # Still consolidate Cognee if there are pending ingestions (e.g. from PostHook)
            await self.memory.consolidate()
            return

        logger.info(
            "[Meditation] Mempool triage: %d candidates, %d fading, %d dead (total=%d).",
            len(candidates), len(fading), len(dead), total,
        )

        # Step 2: Prune dead nodes immediately
        for node in dead:
            await self.memory.prune_mempool_node(node["id"])
        if dead:
            logger.info("[Meditation] Pruned %d expired/decayed nodes.", len(dead))

        # Step 3-4: Score each candidate individually
        promoted = []
        kept = []
        pruned_low = []

        for node in candidates:
            # EEL Pillar A / A2: researched memories are
            # CONFIRMATION-gated, not hippocampus-scored — only confirmed research
            # strengthens recall (disputed research can't quietly raise the cosine).
            if "acquired:research" in (node.get("tags") or []):
                _decision, _cs = classify_research_node(node, _eel_weak_delta())
                if _decision == "promote":
                    node["_meditation_score"] = 100  # confirmed-research provenance
                    node["_meditation_intensity"] = 5
                    promoted.append((node, 100, 5))
                else:  # disputed (< 0) → prune (re-researched on next ask)
                    pruned_low.append(node)
                continue

            score, intensity = await self.get_hippocampus_score([node])
            node["_meditation_score"] = score
            node["_meditation_intensity"] = intensity

            if score >= 40.0:
                promoted.append((node, score, intensity))
            elif node.get("mempool_weight", 1.0) >= 0.3:
                kept.append(node)
            else:
                pruned_low.append(node)

        # Prune low-scoring candidates that also have low weight
        for node in pruned_low:
            await self.memory.prune_mempool_node(node["id"])

        logger.info(
            "[Meditation] Scored %d candidates: %d promote, %d keep, %d prune.",
            len(candidates), len(promoted), len(kept), len(pruned_low),
        )

        # Step 4: Migrate promoted nodes to persistent
        if promoted:
            payload_json = json.dumps(
                [{"id": n["id"], "prompt": n.get("user_prompt", "")} for n, _, _ in promoted],
                default=str,
            )
            state_root = "MERKLE_" + generate_state_hash(payload_json)[:16]

            import asyncio as _asyncio_local
            _instructions = await _asyncio_local.to_thread(
                self._build_commit_instructions, state_root, payload_json)
            tx_signature = await self.network.send_sovereign_transaction(
                _instructions,
                priority="HIGH",
            )

            if tx_signature:
                await _asyncio_local.gather(*[
                    self.memory.migrate_to_persistent(
                        node["id"], tx_signature, intensity,
                    )
                    for node, _score, intensity in promoted
                ])
                logger.info(
                    "[Meditation] Migrated %d nodes to persistent (tx=%s, parallel).",
                    len(promoted), tx_signature[:16] if tx_signature else "N/A",
                )

                await self.memory.consolidate()

                await self._deep_recall(promoted)

                # ZK batch compress — disabled for mainnet MVM (redundant with vault merkle commit)
                # Re-enable via [mainnet_budget] zk_compression_enabled = true
                _budget_cfg = getattr(self, '_budget_config', {})
                if _budget_cfg.get("zk_compression_enabled", False):
                    await self._zk_batch_compress()
                else:
                    logger.debug("[Meditation] ZK batch compress skipped (zk_compression_enabled=false)")
            else:
                logger.warning("[Meditation] TX failed — promoted nodes stay in mempool for retry.")

        # Compute aggregate stats for art/social
        all_scored = promoted + [(n, n.get("_meditation_score", 50), 5) for n in kept]
        avg_intensity = (
            int(sum(i for _, _, i in promoted) / len(promoted))
            if promoted else 5
        )

        # Step 7: Generate art + social post
        art_path = None
        if promoted and hasattr(self, "studio") and self.studio:
            try:
                total_nodes = self.memory.get_persistent_count()
                art_path = await self.studio.generate_meditation_art(
                    state_root if promoted else "MEDITATION_IDLE",
                    total_nodes, avg_intensity,
                )
                # Archive art in ObservatoryDB for Soul Mosaic / /status/archive
                if art_path and os.path.exists(art_path):
                    obs_db = getattr(self, "_observatory_db", None)
                    if obs_db:
                        import hashlib as _hl
                        with open(art_path, "rb") as _af:
                            media_hash = _hl.sha256(_af.read()).hexdigest()[:16]
                        # Generate creative title via Ollama Cloud (cheap 3b model)
                        art_title = f"Meditation Flow Field (Epoch {self._epoch_counter})"
                        _oc = getattr(self, "_ollama_cloud", None)
                        if _oc:
                            try:
                                art_title = await _oc.complete(
                                    prompt=(
                                        f"You are Titan, a sovereign AI cognitive agent. "
                                        f"You just created meditation art during Epoch {self._epoch_counter}. "
                                        f"Intensity: {avg_intensity}/10. Memories crystallized: {len(promoted)}. "
                                        f"State root hash: {state_root[:16] if state_root else 'genesis'}. "
                                        f"Give this artwork a poetic, evocative title (3-7 words). "
                                        f"Express your inner state. Be creative and unique. "
                                        f"Return ONLY the title, nothing else."
                                    ),
                                    model="gemma4:31b",
                                    temperature=0.9,
                                    max_tokens=30,
                                    timeout=20.0,  # Defensive: cheap title gen, no cascade pattern
                                )
                                art_title = art_title.strip().strip('"').strip("'")
                                if not art_title or len(art_title) > 80:
                                    art_title = f"Meditation Flow Field (Epoch {self._epoch_counter})"
                            except Exception:
                                pass  # Fall back to default title
                        obs_db.record_expressive(
                            type_="art",
                            title=art_title,
                            content=f"Intensity {avg_intensity}/10, {len(promoted)} memories crystallized",
                            media_path=art_path,
                            media_hash=media_hash,
                            metadata={
                                "epoch": self._epoch_counter,
                                "intensity": avg_intensity,
                                "promoted": len(promoted),
                                "state_root": state_root[:32] if state_root else "",
                            },
                        )
                        logger.info("[Meditation] Archived art to ObservatoryDB: %s", art_path)
            except Exception as e:
                logger.debug("[Meditation] Studio art generation skipped: %s", e)

        # Social posting now handled by spirit_worker MEDITATION_COMPLETE handler
        # via social_narrator.build_dispatch_payload() → X_POST_DISPATCH
        # (removed direct SocialManager posting to unify all X posts in one gateway)

    # -------------------------------------------------------------------------
    # Deep Recall — GRAPH_COMPLETION during Meditation
    # -------------------------------------------------------------------------
    async def _deep_recall(self, promoted: list) -> None:
        """Run GRAPH_COMPLETION search against promoted memories to discover relational context from the entity graph.
        This enriches Titan's understanding by connecting memories through entity relationships.
        """
        if not promoted:
            return

        if not self.memory._cognee_ready:
            return

        logger.info(
            "[Meditation] Deep Recall — running graph search on %d promoted memories",
            len(promoted),
        )

        deep_insights = []
        for node, score, intensity in promoted[:5]:
            prompt = node.get("user_prompt", "")
            if not prompt or len(prompt) < 10:
                continue

            try:
                results = await self.memory.graph_completion_search(prompt, top_k=3)
                if results:
                    for r in results:
                        entity = r.get("entity", "")
                        rels = r.get("relationships", [])
                        for rel in rels:
                            text = f"{rel.get('src', '')} {rel.get('rel', '')} {rel.get('dst', '')}"
                            if text.strip():
                                deep_insights.append(text)
                    logger.debug(
                        "[Meditation] Deep Recall for '%s...' → %d graph results",
                        prompt[:50], len(results),
                    )
            except Exception as e:
                logger.debug("[Meditation] Deep Recall failed for '%s...': %s", prompt[:50], e)

        if deep_insights:
            logger.info(
                "[Meditation] Deep Recall complete — %d relational insights discovered",
                len(deep_insights),
            )
        else:
            logger.info("[Meditation] Deep Recall — no new relational insights found")

    # -------------------------------------------------------------------------
    # ZK Batch Compression — 3-Tier Fallback
    # -------------------------------------------------------------------------
    async def _zk_batch_compress(self):
        """Drain the ZK queue and attempt on-chain compression."""
        from titan_hcl.utils.solana_client import (
            compute_batch_root,
            build_compress_memory_batch_instruction,
            build_memo_instruction,
            is_available,
        )

        hashes = self.memory.drain_zk_queue()
        if not hashes:
            return

        logger.info("[Meditation] ZK compress: %d hashes queued.", len(hashes))

        # Gate: SDK and wallet must be available
        if not is_available() or self.network.pubkey is None:
            logger.info("[Meditation] ZK Tier 3: SDK/wallet unavailable — re-queuing %d hashes.", len(hashes))
            for h in hashes:
                self.memory._queue_for_compression(h)
            return

        batch_root = compute_batch_root(hashes)
        epoch_id = self._epoch_counter
        from titan_hcl.synthesis.sovereignty_readout import rolling_sovereignty_bp
        sovereignty_bp = rolling_sovereignty_bp()

        # Tier 1: Try full ZK compression with Photon proof
        if self._photon:
            try:
                proof_resp = await self._photon.get_validity_proof([batch_root.hex()])
                if proof_resp:
                    ix = build_compress_memory_batch_instruction(
                        authority_pubkey=self.network.pubkey,
                        batch_root=batch_root,
                        node_count=len(hashes),
                        epoch_id=epoch_id,
                        sovereignty_score=sovereignty_bp,
                    )
                    if ix:
                        tx_sig = await self.network.send_sovereign_transaction(
                            [ix], priority="HIGH",
                        )
                        if tx_sig:
                            logger.info(
                                "[Meditation] ZK Tier 1: Compressed %d memories (tx=%s).",
                                len(hashes), tx_sig[:16],
                            )
                            return
            except Exception as e:
                logger.warning("[Meditation] ZK Tier 1 failed: %s", e)

        # Tier 2: Memo inscription with batch root
        try:
            memo_text = f"TITAN:ZK_BATCH|root={batch_root.hex()[:32]}|n={len(hashes)}|e={epoch_id}"
            memo_ix = build_memo_instruction(self.network.pubkey, memo_text)
            if memo_ix:
                tx_sig = await self.network.send_sovereign_transaction(
                    [memo_ix], priority="MEDIUM",
                )
                if tx_sig:
                    logger.info(
                        "[Meditation] ZK Tier 2: Memo batch root inscribed (tx=%s).",
                        tx_sig[:16],
                    )
                    return
        except Exception as e:
            logger.warning("[Meditation] ZK Tier 2 failed: %s", e)

        # Tier 3: Re-queue for next cycle
        logger.info("[Meditation] ZK Tier 3: Re-queuing %d hashes for next cycle.", len(hashes))
        for h in hashes:
            self.memory._queue_for_compression(h)

    def _build_commit_instructions(self, state_root: str, payload: str) -> list:
        """Build Solana instructions for state commitment."""
        import hashlib
        from titan_hcl.utils.solana_client import (
            build_memo_instruction, build_vault_commit_instruction, is_available,
        )

        if not is_available():
            logger.debug("[Meditation] Solana SDK not available — skipping on-chain commit.")
            return []

        if self.network.pubkey is None:
            return []

        instructions = []

        vault_program_id = getattr(self, "_vault_program_id", None)
        if vault_program_id:
            _t0 = time.time()

            # Step 1: Get TimeChain merkle root (all fork tips → single 32-byte hash)
            tc_merkle = self._get_timechain_merkle()
            _t1 = time.time()
            logger.info(
                "[Meditation] [LAT] phase1_tc_merkle: %.3fs (TimeChain init+merkle)",
                _t1 - _t0,
            )

            # Step 2: Hash-chain linking — include previous vault root
            prev_root = self._get_vault_latest_root(vault_program_id)
            _t2 = time.time()
            logger.info(
                "[Meditation] [LAT] phase2_vault_root: %.3fs (sync httpx getAccountInfo)",
                _t2 - _t1,
            )
            if tc_merkle and prev_root:
                # Linked: SHA256(tc_merkle + prev_vault_root) → tamper-proof chain
                chained_root = hashlib.sha256(tc_merkle + prev_root).digest()
            elif tc_merkle:
                # First commit or vault unreadable — use raw merkle
                chained_root = tc_merkle
            else:
                # Fallback: hash the meditation state_root string
                chained_root = hashlib.sha256(state_root.encode("utf-8")).digest()

            # Step 3: the ONE sovereignty score S (basis points), read from the
            # synthesis snapshot (P3 re-source; was a composite of 3 sqlite reads
            # + msl json).
            sovereignty_bp = self._compute_sovereignty_bp()
            _t3 = time.time()
            logger.info(
                "[Meditation] [LAT] phase3_sovereignty_bp: %.3fs "
                "(rolling-S snapshot read) | build_total=%.3fs",
                _t3 - _t2, _t3 - _t0,
            )

            vault_ix = build_vault_commit_instruction(
                self.network.pubkey, chained_root, sovereignty_bp, vault_program_id,
            )
            if vault_ix:
                instructions.append(vault_ix)
                logger.info("[Meditation] Vault commit: tc_merkle=%s, chained=%s, sov=%dbp",
                            tc_merkle.hex()[:12] if tc_merkle else "none",
                            chained_root.hex()[:12], sovereignty_bp)

        # Memo inscription: always included for human readability
        memo_text = f"TITAN:EPOCH|root={state_root}"
        memo_ix = build_memo_instruction(self.network.pubkey, memo_text)
        if memo_ix:
            instructions.append(memo_ix)

        return instructions

    def _get_timechain_merkle(self) -> bytes | None:
        """Get TimeChain merkle root from local TimeChain instance."""
        try:
            tc = getattr(self, "_tc_cached", None)
            if tc is None:
                from titan_hcl.logic.timechain import TimeChain
                tc = TimeChain(data_dir="data/timechain")
                self._tc_cached = tc
            else:
                # Refresh fork tips from the index DB so we don't anchor a
                # stale merkle when the timechain worker has appended
                # blocks since the last cycle.
                try:
                    tc._load_fork_state()
                except Exception as _refresh_err:
                    logger.debug(
                        "[Meditation] TimeChain fork-tip refresh failed "
                        "(using cached state): %s", _refresh_err)
            if tc.has_genesis:
                return tc.compute_merkle_root()
        except Exception as e:
            logger.debug("[Meditation] TimeChain merkle unavailable: %s", e)
        return None

    def _get_vault_latest_root(self, vault_program_id: str) -> bytes | None:
        """Read the vault's latest_root from on-chain for hash-chain linking."""
        try:
            from titan_hcl.utils.solana_client import (
                derive_vault_pda, decode_vault_state,
            )
            pda_result = derive_vault_pda(self.network.pubkey, vault_program_id)
            if not pda_result:
                return self._cached_vault_root  # Use cache if PDA derivation fails
            vault_pda, _ = pda_result

            # Sync RPC call to read vault account
            import base64
            import httpx
            rpc_url = getattr(self.network, '_current_rpc_url', None)
            if not rpc_url:
                rpc_url = "https://api.mainnet-beta.solana.com"

            resp = httpx.post(rpc_url, json={
                "jsonrpc": "2.0", "id": 1,
                "method": "getAccountInfo",
                "params": [str(vault_pda), {"encoding": "base64"}],
            }, timeout=5)

            data = resp.json()
            account_info = data.get("result", {}).get("value")
            if not account_info:
                return self._cached_vault_root

            raw_b64 = account_info.get("data", [None])[0]
            if raw_b64:
                account_data = base64.b64decode(raw_b64)
                state = decode_vault_state(account_data)
                if state and state.get("latest_root"):
                    root = bytes.fromhex(state["latest_root"])
                    self._cached_vault_root = root  # Cache for next time
                    return root

        except Exception as e:
            logger.debug("[Meditation] Vault read failed (first commit?): %s", e)
        return getattr(self, '_cached_vault_root', None)

    def _compute_sovereignty_bp(self) -> int:
        """The meditation's on-chain sovereignty anchor, in basis points (0-10000)."""
        try:
            from titan_hcl.synthesis.sovereignty_readout import (
                rolling_sovereignty_bp,
            )
            return rolling_sovereignty_bp()
        except Exception as e:
            logger.debug("[Meditation] Sovereignty read error: %s", e)
            return 0
