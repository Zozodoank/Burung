"""Ubuntu 22.04-26.04 font discovery for Pillow overlays and libass (.ass) subtitles."""

from __future__ import annotations

import functools
import os
import subprocess
from pathlib import Path
from typing import Optional

from PIL import ImageFont

from app import get_augmented_env, resolve_binary

# Static TrueType candidates ordered to render exact weights cleanly across Ubuntu 22.04-26.04
# (Ubuntu 24.04-26.04 ship variable UbuntuSans[wght].ttf; static bold/italic TTFs avoid weight loss in Pillow)
_LINUX_FONT_CANDIDATES: dict[str, tuple[Path, ...]] = {
    "bold": (
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wght].ttf"),
    ),
    "italic": (
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/Ubuntu-RI.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSansOblique.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/UbuntuSans-Italic[wght].ttf"),
    ),
    "regular": (
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/UbuntuSans[wght].ttf"),
    ),
    "mono_bold": (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/ubuntu/UbuntuSansMono[wght].ttf"),
    ),
}

_FC_MATCH_QUERIES: dict[str, tuple[str, ...]] = {
    "bold": ("Liberation Sans:style=Bold", "DejaVu Sans:style=Bold", "Ubuntu:style=Bold", "sans-serif:bold"),
    "italic": ("Liberation Sans:style=Italic", "DejaVu Sans:style=Oblique", "Ubuntu:style=Italic", "sans-serif:italic"),
    "regular": ("Liberation Sans:style=Regular", "DejaVu Sans:style=Book", "Ubuntu:style=Regular", "sans-serif"),
    "mono_bold": ("DejaVu Sans Mono:style=Bold", "Liberation Mono:style=Bold", "Ubuntu Mono:style=Bold", "monospace:bold"),
}

_SUBTITLE_FONT_PRIORITY: tuple[tuple[str, int], ...] = (
    ("Montserrat SemiBold", 0),
    ("Montserrat", -1),
    ("Inter", -1),
    ("Ubuntu", -1),
    ("Ubuntu Sans", -1),
    ("Noto Sans", -1),
    ("Liberation Sans", -1),
    ("DejaVu Sans", -1),
)


@functools.lru_cache(maxsize=16)
def _fc_match_file(pattern: str) -> Optional[str]:
    """Query fontconfig fc-match to find the exact path of an installed Linux font."""
    fc_match = resolve_binary("fc-match")
    if not fc_match:
        return None
    try:
        proc = subprocess.run(
            [fc_match, "-f", "%{file}", pattern],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
            env=get_augmented_env(),
        )
        if proc.returncode == 0:
            candidate = proc.stdout.strip()
            if candidate and Path(candidate).is_file():
                return candidate
    except Exception:
        pass
    return None


@functools.lru_cache(maxsize=1)
def _installed_fontconfig_families() -> frozenset[str]:
    """Return lowercased font family names known to fontconfig (used by FFmpeg libass)."""
    fc_list = resolve_binary("fc-list")
    if not fc_list:
        return frozenset()
    try:
        proc = subprocess.run(
            [fc_list, ":", "family"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
            check=False,
            env=get_augmented_env(),
        )
        if proc.returncode != 0:
            return frozenset()
        families: set[str] = set()
        for line in proc.stdout.splitlines():
            for part in line.split(","):
                name = part.strip().lower()
                if name:
                    families.add(name)
        return frozenset(families)
    except Exception:
        return frozenset()


def resolve_pil_font_path(style: str = "bold") -> Optional[Path]:
    """Return the best available TrueType/OpenType font file path for the requested style."""
    normalized = style if style in _LINUX_FONT_CANDIDATES else "bold"

    # 1. Explicit static Ubuntu/Linux paths first (fast and deterministic)
    for fp in _LINUX_FONT_CANDIDATES[normalized]:
        if fp.is_file():
            return fp

    # 2. Dynamic fontconfig lookup (covers Ubuntu 22-26 custom/minimal installs)
    for query in _FC_MATCH_QUERIES[normalized]:
        matched = _fc_match_file(query)
        if matched:
            return Path(matched)

    # 3. Optional Windows fallback if executed cross-platform
    if os.name == "nt":
        win_map = {
            "bold": ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"),
            "italic": ("C:/Windows/Fonts/segoeuii.ttf", "C:/Windows/Fonts/ariali.ttf"),
            "regular": ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"),
            "mono_bold": ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        }
        for raw in win_map[normalized]:
            p = Path(raw)
            if p.is_file():
                return p

    return None


def load_pil_font(size: int, style: str = "bold") -> ImageFont.ImageFont:
    """Load a crisp TrueType font for Pillow drawing on Ubuntu 22-26 with safe scalable fallback."""
    font_path = resolve_pil_font_path(style)
    if font_path is not None:
        try:
            font = ImageFont.truetype(str(font_path), size=size)
            # If a variable font (e.g. UbuntuSans[wght].ttf on Ubuntu 24.04+) was selected, set bold axis
            if style in ("bold", "mono_bold") and "[wght]" in font_path.name:
                try:
                    font.set_variation_by_name("Bold")
                except Exception:
                    pass
            return font
        except OSError:
            pass

    # Pillow 10.1+ supports scalable load_default(size=...)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@functools.lru_cache(maxsize=1)
def _detect_system_subtitle_font() -> tuple[str, int]:
    """Detect the cleanest installed fontconfig family name for FFmpeg libass (.ass) subtitles."""
    # 1. Check user & system font dirs for Montserrat SemiBold specifically
    linux_font_dirs = (
        Path.home() / ".local" / "share" / "fonts",
        Path.home() / ".fonts",
        Path("/usr/local/share/fonts"),
        Path("/usr/share/fonts"),
    )
    for fdir in linux_font_dirs:
        if not fdir.is_dir():
            continue
        try:
            for item in fdir.rglob("*"):
                low = item.name.lower()
                if "montserrat" in low and "semibold" in low and item.suffix.lower() in (".ttf", ".otf"):
                    return ("Montserrat SemiBold", 0)
        except OSError:
            continue

    # 2. Match against fontconfig families actually installed on this Ubuntu host
    families = _installed_fontconfig_families()
    if families:
        for family_name, bold_flag in _SUBTITLE_FONT_PRIORITY:
            if family_name.lower() in families:
                return (family_name, bold_flag)

    # 3. Direct fc-match sans-serif family query
    fc_match = resolve_binary("fc-match")
    if fc_match:
        try:
            proc = subprocess.run(
                [fc_match, "-f", "%{family}", "sans-serif:bold"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
                check=False,
                env=get_augmented_env(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                family = proc.stdout.strip().split(",")[0].strip()
                if family:
                    return (family, -1)
        except Exception:
            pass

    # 4. Universal Ubuntu fallback (fonts-dejavu-core is preinstalled across Ubuntu 22-26)
    return ("DejaVu Sans", -1)


def select_subtitle_font() -> tuple[str, int]:
    """Select the cleanest installed fontconfig family name for FFmpeg libass (.ass) subtitles.

    Returns (font_family_name, ass_bold_flag) where ass_bold_flag is -1 (Bold) or 0 (Regular/SemiBold).
    """
    env_font = os.getenv("SUBTITLE_FONT", "").strip()
    if env_font:
        return (env_font, -1)
    return _detect_system_subtitle_font()
