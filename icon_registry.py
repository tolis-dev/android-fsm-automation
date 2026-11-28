#!/usr/bin/env python3
"""
icon_registry.py
----------------
SINGLE SOURCE OF TRUTH FOR ALL BOT ICON FILENAMES AND PATHS.

Design Policy (Strict "Find Then Click"):
1. Drop cropped 960x540 PNG icons into `assets/icons/`.
2. Edit ONLY the `ICONS` dictionary below to match your real PNG filenames.
3. Every module resolves icon filenames exclusively through this file.
4. Read helpers never mutate `ICONS` as a side effect, and no static
   fallback coordinates exist anywhere in this module.
"""

from __future__ import annotations

import os
import re
from typing import Dict

# Base directory of the project and default folder where all icon PNG files live
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ICONS_DIR = os.path.join(BASE_DIR, "assets", "icons")

# =========================================================================
# EDIT YOUR ICON FILENAMES HERE (ONLY IN THIS DICTIONARY)
# =========================================================================
ICONS: Dict[str, str] = {
    # Max march full-queue icons (selected automatically from profile's "max_marches",
    # e.g. "3/3" -> "max_march3", "2/2" -> "max_march2")
    "max_march1": "max_march1_placeholder.png",
    "max_march2": "max_march2.png",
    "max_march3": "max_march3.png",
    "max_march4": "max_march4_placeholder.png",
    "max_march5": "max_march5_placeholder.png",
    "max_march6": "max_march6_placeholder.png",
    "max_march7": "max_march7_placeholder.png",

    # Map & City navigation icons
    "city_button": "city_button.png",
    "map_button": "map_button.png",
    "find_button": "find_button.png",

    # Resource node type icons (selected automatically from profile's "target_resource")
    "rss_food": "rss_food.png",
    "rss_wood": "rss_wood_placeholder.png",
    "rss_stone": "rss_stone_placeholder.png",
    "rss_gold": "rss_gold_placeholder.png",
    "rss_gems": "rss_gems_placeholder.png",

    # Search panel & March dispatch buttons
    "minus_button": "minus_button.png",
    "search_button": "seach_button.png",
    "gather_button": "gather_button.png",
    "new_troop_button": "new_troop_button.png",
    "march_button": "march_button.png",
}


def parse_max_marches_count(raw_value: object, default: int = 3) -> int:
    """
    Safely parses any `max_marches` profile value into an integer march limit.
    Supports `"3/3"` -> 3, `"1/3"` -> 3, `3` / `"3"` -> 3, `"max_march3"` -> 3.
    """
    if raw_value is None:
        return default
    if isinstance(raw_value, (int, float)):
        return max(1, int(raw_value))
    text = str(raw_value).strip()
    if "/" in text:
        parts = [p.strip() for p in text.split("/") if p.strip().isdigit()]
        if parts:
            return max(1, int(parts[-1]))
    nums = re.findall(r"\d+", text)
    if nums:
        return max(1, int(nums[-1]))
    return default


def get_max_march_key(raw_max_marches: object) -> str:
    """
    Maps a profile's `max_marches` value (such as `"3/3"` or `3`) to its logical
    icon key (e.g. `"max_march3"`) without mutating `ICONS`.
    """
    count = parse_max_marches_count(raw_max_marches, default=3)
    return f"max_march{count}"


def get_rss_key(target_resource: object) -> str:
    """
    Maps a profile's `target_resource` value (such as `"food"`, `"wood"`, `"stone"`, `"gold"`)
    to its logical icon key (e.g. `"rss_food"`) without mutating `ICONS`.
    """
    clean = str(target_resource or "food").strip().lower()
    return clean if clean.startswith("rss_") else f"rss_{clean}"


def get_icon_filename(key_or_filename: str) -> str:
    """
    Resolves a logical icon key (e.g. `'city_button'` or `'max_march3'`) to the
    configured filename in `ICONS`. Also normalizes plural `max_marches<N>` aliases
    (with or without `.png`) to the canonical `max_march<N>` entry. If another
    direct `.png` filename is passed, returns it as-is.
    """
    k = str(key_or_filename).strip()
    if k in ICONS:
        return ICONS[k]
    alias_match = re.fullmatch(r"max_marches(\d+)(?:\.png)?", k, flags=re.IGNORECASE)
    if alias_match:
        canonical_key = f"max_march{alias_match.group(1)}"
        if canonical_key in ICONS:
            return ICONS[canonical_key]
        return f"{canonical_key}_placeholder.png"
    if k.endswith(".png"):
        return k
    return f"{k}_placeholder.png"


def is_placeholder_icon(key_or_filename: str) -> bool:
    """Returns True when the resolved icon filename is a placeholder stub."""
    filename = get_icon_filename(key_or_filename)
    return "placeholder" in os.path.basename(filename).lower()


def get_icon_path(key_or_filename: str, icons_dir: str | None = None) -> str:
    """
    Returns the full path inside `assets/icons/` for a given logical key or filename.
    Also handles the `seach_button.png` / `search_button.png` spelling alias on disk.
    """
    filename = get_icon_filename(key_or_filename)
    if os.path.isabs(filename):
        return filename
    base = icons_dir if icons_dir is not None else ICONS_DIR
    candidate = os.path.join(base, filename)
    if not os.path.isfile(candidate) and filename == "seach_button.png":
        alt = os.path.join(base, "search_button.png")
        if os.path.isfile(alt):
            return alt
    return candidate