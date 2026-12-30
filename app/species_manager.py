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
from app.themes import (
    CONCRETE_THEMES,
    THEME_ALL,
    THEME_BIRDS,
    build_theme_expansion_prompt,
    get_theme_profile,
    normalize_selected_theme,
    sanitize_theme_expansion_batch,
)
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
        """Seed wild birds plus all 6 curated non-bird documentary themes (marine, mammals, insects, reptiles, flora, earth)."""
        added = self.db.seed_initial_species()
        sync_stats = self.db.sync_true_bird_species_pool()
        theme_added = self.db.seed_all_theme_subjects()
        extra_themes_total = sum(theme_added.values())
        total_added = added + sync_stats.get("added_wild_birds", 0) + extra_themes_total
        if (
            total_added > 0
            or sync_stats.get("excluded_fowl", 0) > 0
            or sync_stats.get("excluded_owls", 0) > 0
        ):
            self.db.add_log(
                "INFO",
                "SPECIES",
                f"Multi-theme pool ready across {len(CONCRETE_THEMES)} themes "
                f"(+{added + sync_stats.get('added_wild_birds', 0)} birds, +{extra_themes_total} multi-theme subjects, "
                f"excluded {sync_stats.get('excluded_fowl', 0)} ground fowl, "
                f"excluded {sync_stats.get('excluded_owls', 0)} owls).",
            )
        return total_added

    def _build_rotated_categories(
        self,
        last_category: Optional[str],
        categories: Optional[tuple[str, ...]] = None,
    ) -> list[str]:
        """Return category priority list ensuring next pick differs from last_category."""
        cats = list(categories or VALID_CATEGORIES)
        if not last_category or last_category not in cats:
            return cats
        idx = cats.index(last_category)
        # Rotate so the category immediately after last_category goes first,
        # and last_category goes strictly last as fallback only when all others are empty.
        return cats[idx + 1 :] + cats[:idx] + [last_category]

    def _build_rotated_themes(self, last_theme: Optional[str]) -> list[str]:
        themes = list(CONCRETE_THEMES)
        if not last_theme or last_theme not in themes:
            return themes
        idx = themes.index(last_theme)
        return themes[idx + 1 :] + themes[:idx] + [last_theme]

    def pick_next_species(self, theme: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Atomically claim the next pending subject respecting active theme & category rotation."""
        selected_theme = normalize_selected_theme(theme or self.quota_guard.active_theme)
        species: Optional[dict[str, Any]] = None
        last_cat: Optional[str] = None

        if selected_theme == THEME_ALL:
            last_theme = self.db.get_last_processed_theme()
            for candidate_theme in self._build_rotated_themes(last_theme):
                prof = get_theme_profile(candidate_theme)
                last_cat = self.db.get_last_processed_category(theme=candidate_theme)
                ordered_cats = self._build_rotated_categories(last_cat, prof.categories)
                species = self.db.claim_next_species(ordered_cats, theme=candidate_theme)
                if species is not None:
                    break
        else:
            prof = get_theme_profile(selected_theme)
            last_cat = self.db.get_last_processed_category(theme=selected_theme)
            ordered_cats = self._build_rotated_categories(last_cat, prof.categories)
            species = self.db.claim_next_species(ordered_cats, theme=selected_theme)

        if species is not None:
            sp_theme = str(species.get("theme") or THEME_BIRDS).upper()
            self.db.add_log(
                "INFO",
                "SPECIES",
                f"Selected [{sp_theme} / {species['category'].upper()}] {species['common_name']} "
                f"({species['scientific_name']}) [previous category: {last_cat or 'none'}].",
            )
        return species

    async def expand_species_pool(
        self,
        batch_size: int = 200,
        cancel_event: Optional[asyncio.Event] = None,
        theme: Optional[str] = None,
    ) -> dict[str, Any]:
        """Use Gemini Free Tier Vision pool first, falling back to Aivene qwen3.7-flash when exhausted."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_gemini = bool(api_key) and api_key != "your_gemini_api_key_here"
        has_aivene = self.quota_guard.is_aivene_fallback_available()
        if not has_gemini and not has_aivene:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")

        target_theme = normalize_selected_theme(theme or self.quota_guard.active_theme)
        if target_theme == THEME_ALL:
            # Pick the concrete theme with the fewest pending subjects so Auto-Mix stays balanced
            counts = self.db.get_theme_counts()
            target_theme = min(CONCRETE_THEMES, key=lambda t: counts.get(t, {}).get("pending", 0))

        existing = self.db.get_all_species_names(theme=target_theme)
        if target_theme == THEME_BIRDS:
            region_idx = (len(existing) // 80 + self._region_cursor) % len(EXPANSION_REGIONS)
            self._region_cursor += 1
            region_focus = EXPANSION_REGIONS[region_idx]
            prompt = build_expansion_prompt(existing, batch_size=batch_size, region_focus=region_focus)
            theme_desc = "authentic wild bird species"
        else:
            prof = get_theme_profile(target_theme)
            regions = prof.expansion_regions or ("Global iconic wild habitats",)
            region_idx = (len(existing) // 40 + self._region_cursor) % len(regions)
            self._region_cursor += 1
            region_focus = regions[region_idx]
            prompt = build_theme_expansion_prompt(
                target_theme,
                existing,
                batch_size=batch_size,
                region_focus=region_focus,
            )
            theme_desc = prof.subject_group_noun

        self.db.add_log(
            "INFO",
            "SPECIES",
            f"Requesting +{batch_size} new {theme_desc} [theme={target_theme}] (region: {region_focus.split('(')[0].strip()})...",
        )

        payload: Any = None
        model_used = ""
        if has_gemini:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=75_000),
            )

            def _call(model_id: str) -> dict[str, Any]:
                cfg_kwargs: dict[str, Any] = {
                    "response_mime_type": "application/json",
                    "temperature": 0.85,
                    "max_output_tokens": 6144,
                    "thinking_config": types.ThinkingConfig(thinking_level="MINIMAL"),
                }
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except Exception as exc:
                    err_low = str(exc).lower()
                    if "400" in err_low or "invalid_argument" in err_low or "thinking" in err_low:
                        cfg_kwargs.pop("thinking_config", None)
                        response = client.models.generate_content(
                            model=model_id,
                            contents=prompt,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                    else:
                        raise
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

        if target_theme == THEME_BIRDS:
            sanitized = sanitize_species_batch(raw_list)
        else:
            sanitized = sanitize_theme_expansion_batch(target_theme, raw_list)
        added = self.db.add_species_batch(sanitized, theme=target_theme)
        total = self.db.get_species_count(theme=target_theme)

        self.db.add_log(
            "INFO",
            "SPECIES",
            f"Expanded [{target_theme}] database via {model_used}: +{added} new subjects added (theme total: {total}).",
        )
        return {
            "added": added,
            "parsed": len(sanitized),
            "total": total,
            "theme": target_theme,
            "model_used": model_used,
        }
