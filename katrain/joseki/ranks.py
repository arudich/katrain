"""Human rank parsing, display formatting, and skill-band filtering for Go datasets.

Numeric rank scale (monotonic integer):
  -29 ..   0 : 30k .. 1k   (rank_val = 1 - kyu, so 25k = -24, 10k = -9, 1k = 0)
    1 ..   9 : 1d  .. 9d   (amateur dan)
   10 ..  18 : 1p  .. 9p   (professional dan: 1p = 10, ..., 9p = 18)
  None       : unknown / unranked
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

RANK_UNKNOWN_SENTINEL = -128

MIN_RANK_VAL = -29  # 30k
MAX_RANK_VAL = 18  # 9p

RANK_TIERS: Tuple[str, ...] = ("kyu", "dan", "pro")
_FLEX_TIER_RE = re.compile(r"(?i)^\s*(\d+)?\s*(professional|prof|pro|dan\s*pro|p|don|dan|d|kyu|qu|q|k)?\s*$")

_PRO_TITLE_KEYWORDS = (
    "meijin",
    "honinbo",
    "kisei",
    "judan",
    "tengen",
    "oza",
    "gosei",
    "ryusei",
    "shusaku",
    "dosaku",
)

_RANK_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(\d{1,2})\s*(p|pro|dan\s*pro|职业|段\s*pro|d|dan|段|k|kyu|級|级)(?:$|[^a-z0-9])"
)
_CN_PRO_NUMS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def parse_rank_string(raw: Optional[str], default_pro: bool = False) -> Optional[int]:
    """Parse an SGF BR/WR rank string into our monotonic integer rank scale."""
    if not raw:
        return None
    s = raw.strip()
    if not s or s in ("?", "-", "UR", "unranked", "None"):
        return None

    low = s.lower()
    m = _RANK_RE.search(s)
    if m:
        num = int(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("k") or unit in ("級", "级"):
            if 1 <= num <= 30:
                return 1 - num
            return None
        if unit.startswith("p") or "pro" in unit or "职业" in unit:
            return 9 + max(1, min(9, num))
        # 'd', 'dan', '段'
        clamped = max(1, min(9, num))
        if default_pro or "pro" in low:
            return 9 + clamped
        return clamped

    for ch, val in _CN_PRO_NUMS.items():
        if f"{ch}段" in s:
            return (9 + val) if default_pro else val

    if any(title in low for title in _PRO_TITLE_KEYWORDS):
        return 18  # 9p title holder

    return None


def ogs_ranking_to_rank_val(ogs_ranking: Optional[float], is_pro: bool = False) -> Optional[int]:
    """Convert OGS numeric `ranking` (where 30 = 1d, 29 = 1k, 20 = 10k) to rank_val."""
    if ogs_ranking is None or ogs_ranking <= 0:
        return None
    if is_pro:
        dan = max(1, min(9, int(math.floor(ogs_ranking - 29))))
        return 9 + dan
    r = int(round(ogs_ranking))
    if r >= 30:
        return min(9, r - 29)
    kyu = max(1, min(30, 30 - r))
    return 1 - kyu


def format_rank_val(rank_val: Optional[int]) -> str:
    """Format a monotonic rank integer as e.g. '12k', '1k', '4d', '9p', or '?'."""
    if rank_val is None or rank_val == RANK_UNKNOWN_SENTINEL:
        return "?"
    if rank_val >= 10:
        return f"{rank_val - 9}p"
    if rank_val >= 1:
        return f"{rank_val}d"
    return f"{1 - rank_val}k"


def all_selectable_ranks() -> List[Tuple[int, str]]:
    """Ordered list of (rank_val, label) from 25k up to 9p for UI dropdowns."""
    items: List[Tuple[int, str]] = []
    for rv in range(MIN_RANK_VAL, MAX_RANK_VAL + 1):
        items.append((rv, format_rank_val(rv)))
    return items


def rank_band_name(rank_val: Optional[int]) -> str:
    if rank_val is None or rank_val == RANK_UNKNOWN_SENTINEL:
        return "unranked"
    if rank_val <= -9:  # 10k or weaker
        return "ddk"
    if rank_val <= 0:  # 9k .. 1k
        return "sdk"
    if rank_val <= 9:  # 1d .. 9d
        return "dan"
    return "pro"


def clamp_num_for_tier(num: int, tier: str) -> int:
    if tier == "kyu":
        return max(1, min(30, int(num)))
    return max(1, min(9, int(num)))


def num_and_tier_to_rank_val(num: int, tier: str) -> int:
    t = tier.lower().strip()
    cnum = clamp_num_for_tier(num, t)
    if t == "kyu":
        return 1 - cnum
    if t == "pro":
        return 9 + cnum
    return cnum


def rank_val_to_num_and_tier(rank_val: int) -> Tuple[int, str]:
    rv = max(MIN_RANK_VAL, min(MAX_RANK_VAL, int(rank_val)))
    if rv >= 10:
        return (rv - 9, "pro")
    if rv >= 1:
        return (rv, "dan")
    return (1 - rv, "kyu")


def _normalize_tier_token(tok: Optional[str], fallback_tier: str) -> str:
    if not tok:
        return fallback_tier if fallback_tier in RANK_TIERS else "kyu"
    low = tok.strip().lower()
    if low.startswith("p") or "pro" in low:
        return "pro"
    if low.startswith("d"):
        return "dan"
    if low.startswith(("k", "q")):
        return "kyu"
    return fallback_tier if fallback_tier in RANK_TIERS else "kyu"


def parse_flexible_rank_input(
    raw_text: str,
    fallback_tier: str = "kyu",
    fallback_num: int = 1,
) -> Tuple[int, str, int]:
    """Parse free-form user rank input into `(clamped_num, tier, rank_val)`.

    Accepts plain numbers ('15') or combined rank + tier strings with or without spaces,
    including phonetic/spoken variants ('25k', '25K', '25q', '25 kyu', '4d', '4 don',
    '4 dan', '9p', '9 pro', '9 professional'). Always clamps to valid Go ranks.
    """
    s = (raw_text or "").strip()
    m = _FLEX_TIER_RE.match(s)
    if m and (m.group(1) or m.group(2)):
        num_s, tier_s = m.group(1), m.group(2)
        tier = _normalize_tier_token(tier_s, fallback_tier)
        num = int(num_s) if num_s is not None else fallback_num
        cnum = clamp_num_for_tier(num, tier)
        return (cnum, tier, num_and_tier_to_rank_val(cnum, tier))

    # Fallback: extract first integer + optional trailing letters anywhere in text
    m2 = re.search(r"(?i)(\d+)\s*([a-z]*)", s)
    if m2:
        num = int(m2.group(1))
        tier = _normalize_tier_token(m2.group(2) or None, fallback_tier)
        cnum = clamp_num_for_tier(num, tier)
        return (cnum, tier, num_and_tier_to_rank_val(cnum, tier))

    tier = _normalize_tier_token(s or None, fallback_tier)
    cnum = clamp_num_for_tier(fallback_num, tier)
    return (cnum, tier, num_and_tier_to_rank_val(cnum, tier))


RANK_PRESETS: Dict[str, Tuple[int, int]] = {
    "all": (MIN_RANK_VAL, MAX_RANK_VAL),
    "ddk": (-24, -9),  # 25k - 10k
    "sdk": (-8, 0),  # 9k  - 1k
    "dan": (1, 9),  # 1d  - 9d
    "pro": (10, 18),  # 1p  - 9p
}


@dataclass(frozen=True)
class RankFilter:
    min_rank: int = MIN_RANK_VAL
    max_rank: int = MAX_RANK_VAL
    require_both_players: bool = False
    include_unranked: bool = True

    def matches(self, black_rank: Optional[int], white_rank: Optional[int]) -> bool:
        lo = min(self.min_rank, self.max_rank)
        hi = max(self.min_rank, self.max_rank)
        b_known = black_rank is not None and black_rank != RANK_UNKNOWN_SENTINEL
        w_known = white_rank is not None and white_rank != RANK_UNKNOWN_SENTINEL

        if not b_known and not w_known:
            return self.include_unranked

        b_ok = (lo <= black_rank <= hi) if b_known else self.include_unranked  # type: ignore[operator]
        w_ok = (lo <= white_rank <= hi) if w_known else self.include_unranked  # type: ignore[operator]

        if self.require_both_players:
            return b_ok and w_ok
        if b_known and w_known:
            return b_ok or w_ok
        return b_ok if b_known else w_ok
