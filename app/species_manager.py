"""Round-robin species rotation and Gemini-powered species pool expander."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Optional

from google import genai
from google.genai import types

from app.aivene_client import call_aivene_json_sync, extract_json_payload
from app.db import DatabaseManager
from app.quota_guard import AiveneFallbackRequired, QuotaGuard
from data.seed_species import (
    EXPANSION_REGIONS,
    VALID_CATEGORIES,
    build_expansion_prompt,
    sanitize_species_batch,
)


class SpeciesManager:
    """Manages species queue rotation across categories and Gemini batch expansion."""

    def __init__(self, db: DatabaseManager, quota_guard: QuotaGuard) -> None:
        self.db = db
        self.quota_guard = quota_guard
        self._region_cursor: int = 0

    def ensure_seeded(self) -> int:
        """Seed initial 160 authentic wild diurnal bird species (excluding ground fowl & owls) and sync existing queue."""
        added = self.db.seed_initial_species()
        sync_stats = self.db.sync_true_bird_species_pool()
        total_added = added + sync_stats.get("added_wild_birds", 0)
        if (
            total_added > 0
            or sync_stats.get("excluded_fowl", 0) > 0
            or sync_stats.get("excluded_owls", 0) > 0
        ):
            self.db.add_log(
                "INFO",
                "SPECIES",
                f"Wild bird pool ready across {len(VALID_CATEGORIES)} categories "
                f"(+{total_added} wild birds, excluded {sync_stats.get('excluded_fowl', 0)} ground fowl, "
                f"excluded {sync_stats.get('excluded_owls', 0)} owls, "
                f"migrated {sync_stats.get('migrated_marine', 0)} marine birds).",
            )
        return total_added

    def _build_rotated_categories(self, last_category: Optional[str]) -> list[str]:
        """Return category priority list ensuring next pick differs from last_category."""
        cats = list(VALID_CATEGORIES)
        if not last_category or last_category not in cats:
            return cats
        idx = cats.index(last_category)
        # Rotate so the category immediately after last_category goes first,
        # and last_category goes strictly last as fallback only when all others are empty.
        return cats[idx + 1 :] + cats[:idx] + [last_category]

    def pick_next_species(self) -> Optional[dict[str, Any]]:
        """Atomically claim the next pending species from a different category than the previous one."""
        last_cat = self.db.get_last_processed_category()
        ordered_categories = self._build_rotated_categories(last_cat)
        species = self.db.claim_next_species(ordered_categories)
        if species is not None:
            self.db.add_log(
                "INFO",
                "SPECIES",
                f"Selected [{species['category'].upper()}] {species['common_name']} "
                f"({species['scientific_name']}) [previous category: {last_cat or 'none'}].",
            )
        return species

    async def expand_species_pool(
        self,
        batch_size: int = 200,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> dict[str, Any]:
        """Use Gemini Free Tier Vision pool first, falling back to Aivene qwen3.7-flash when exhausted."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        has_aivene = self.quota_guard.is_aivene_fallback_available()
        if not has_gemini and not has_aivene:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        existing = self.db.get_all_species_names()
        region_idx = (len(existing) // 80 + self._region_cursor) % len(EXPANSION_REGIONS)
        self._region_cursor += 1
        region_focus = EXPANSION_REGIONS[region_idx]
        prompt = build_expansion_prompt(existing, batch_size=batch_size, region_focus=region_focus)
        self.db.add_log(
            "INFO",
            "SPECIES",
            f"Requesting +{batch_size} new authentic wild bird species (region: {region_focus.split('(')[0].strip()})...",
        )

        payload: Any = None
        model_used = ""
        if has_gemini:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=75_000),
            )

            def _call(model_id: str) -> dict[str, Any]:
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.85,
                        max_output_tokens=8192,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty JSON response from Gemini species expander")
                return extract_json_payload(raw_text)

            try:
                payload, model_used = await self.quota_guard.execute_with_routing(
                    "vision",
                    _call,
                    cancel_event=cancel_event,
                )
            except AiveneFallbackRequired:
                payload = None

        if payload is None:
            cfg = self.quota_guard.aivene_config
            sp_m = str(cfg.get("species_model") or "qwen3.7-flash").strip()
            backup_m = str(cfg.get("vision_precision_model") or "gemma-4-31b-it").strip()
            payload, _, used_m = await asyncio.wait_for(
                asyncio.to_thread(
                    call_aivene_json_sync,
                    model_id=sp_m,
                    prompt=prompt,
                    temperature=0.85,
                    max_output_tokens=8192,
                    base_url=str(cfg.get("base_url") or ""),
                    timeout_sec=75.0,
                    disable_reasoning=True,
                    fallback_models=(backup_m,),
                ),
                timeout=85.0,
            )
            self.quota_guard.record_aivene_call("vision", used_m)
            model_used = f"aivene/{used_m}"

        raw_list = payload.get("species", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_list, list):
            raise ValueError("Species expansion payload did not contain a valid list")

        sanitized = sanitize_species_batch(raw_list)
        added = self.db.add_species_batch(sanitized)
        total = self.db.get_species_count()

        self.db.add_log(
            "INFO",
            "SPECIES",
            f"Expanded species database via {model_used}: +{added} new species added (total: {total}).",
        )
        return {
            "added": added,
            "parsed": len(sanitized),
            "total": total,
            "model_used": model_used,
        }
