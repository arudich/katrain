"""Board subset masks, 16-way (D4 x color-swap) symmetry transforms, and quadrant mapping.

Coordinates follow KaTrain / pysgf conventions on a 19x19 board:
- x in 0..18 from Left ('A') to Right ('T', skipping 'I')
- y in 0..18 from Bottom ('1') to Top ('19')
- bitboard index = y * BOARD_SIZE + x
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

BOARD_SIZE = 19
NUM_POINTS = BOARD_SIZE * BOARD_SIZE
FULL_BOARD_MASK = (1 << NUM_POINTS) - 1

GTP_COLS = "ABCDEFGHJKLMNOPQRST"

# Precomputed single-bit masks for fast bitboard operations
BIT: Tuple[int, ...] = tuple(1 << i for i in range(NUM_POINTS))

Coord = Tuple[int, int]
Rect = Tuple[int, int, int, int]  # normalized (xmin, xmax, ymin, ymax), inclusive

# Quadrant identifiers
QUADRANT_TOP_RIGHT = "top_right"
QUADRANT_TOP_LEFT = "top_left"
QUADRANT_BOTTOM_LEFT = "bottom_left"
QUADRANT_BOTTOM_RIGHT = "bottom_right"
QUADRANT_CENTER = "center"

QUADRANT_LABELS: Dict[str, str] = {
    QUADRANT_TOP_RIGHT: "Top-Right",
    QUADRANT_TOP_LEFT: "Top-Left",
    QUADRANT_BOTTOM_LEFT: "Bottom-Left",
    QUADRANT_BOTTOM_RIGHT: "Bottom-Right",
    QUADRANT_CENTER: "Center / Multi",
}


def normalize_rect(x1: int, x2: int, y1: int, y2: int, size: int = BOARD_SIZE) -> Rect:
    xmin = max(0, min(size - 1, min(x1, x2)))
    xmax = max(0, min(size - 1, max(x1, x2)))
    ymin = max(0, min(size - 1, min(y1, y2)))
    ymax = max(0, min(size - 1, max(y1, y2)))
    return (xmin, xmax, ymin, ymax)


def coord_to_gtp(coord: Optional[Coord]) -> str:
    if coord is None:
        return "Pass"
    x, y = coord
    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
        return f"{GTP_COLS[x]}{y + 1}"
    return f"({x},{y})"


def coords_to_bb(coords: Iterable[Coord]) -> int:
    bb = 0
    for x, y in coords:
        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
            bb |= BIT[y * BOARD_SIZE + x]
    return bb


def bb_to_coords(bb: int) -> List[Coord]:
    out: List[Coord] = []
    rem = bb
    while rem:
        lsb = rem & -rem
        idx = lsb.bit_length() - 1
        out.append((idx % BOARD_SIZE, idx // BOARD_SIZE))
        rem ^= lsb
    return out


def rect_to_bb(rect: Rect) -> int:
    xmin, xmax, ymin, ymax = normalize_rect(*rect)
    row_mask = ((1 << (xmax - xmin + 1)) - 1) << xmin
    bb = 0
    for y in range(ymin, ymax + 1):
        bb |= row_mask << (y * BOARD_SIZE)
    return bb


@dataclass(frozen=True)
class RegionOp:
    """One rectangle addition or subtraction operation in a composite highlight mask."""

    rect: Rect
    subtract: bool = False


def build_region_bb(ops: Sequence[RegionOp]) -> int:
    """Evaluate a sequence of rectangle union/subtract operations into a 361-bit mask."""
    mask = 0
    for op in ops:
        r_bb = rect_to_bb(op.rect)
        if op.subtract:
            mask &= ~r_bb
        else:
            mask |= r_bb
    return mask


def compute_mask_boundary_segments(mask_bb: int) -> List[Tuple[float, float, float, float]]:
    """Compute exterior and hole boundary line segments in grid-cell coordinates.

    Each cell (x, y) spans [x - 0.5, x + 0.5] x [y - 0.5, y + 0.5].
    Returns segments (x1, y1, x2, y2) only along edges separating inside vs outside,
    so arbitrary L-shapes / unions of rectangles render with clean unified outlines.
    """
    if not mask_bb:
        return []
    cells: Set[Coord] = set(bb_to_coords(mask_bb))
    segments: List[Tuple[float, float, float, float]] = []
    for x, y in sorted(cells):
        if (x - 1, y) not in cells:
            segments.append((x - 0.5, y - 0.5, x - 0.5, y + 0.5))
        if (x + 1, y) not in cells:
            segments.append((x + 0.5, y - 0.5, x + 0.5, y + 0.5))
        if (x, y - 1) not in cells:
            segments.append((x - 0.5, y - 0.5, x + 0.5, y - 0.5))
        if (x, y + 1) not in cells:
            segments.append((x - 0.5, y + 0.5, x + 0.5, y + 0.5))
    return segments


def detect_primary_quadrant(mask_bb: int) -> str:
    """Identify which board quadrant the user's highlighted region primarily occupies."""
    coords = bb_to_coords(mask_bb)
    if not coords:
        return QUADRANT_TOP_RIGHT
    mid = (BOARD_SIZE - 1) / 2.0  # 9.0
    counts = {
        QUADRANT_TOP_RIGHT: 0.0,
        QUADRANT_TOP_LEFT: 0.0,
        QUADRANT_BOTTOM_LEFT: 0.0,
        QUADRANT_BOTTOM_RIGHT: 0.0,
    }
    for x, y in coords:
        dx = x - mid
        dy = y - mid
        if dx == 0 and dy == 0:
            continue
        # Weight points nearer the corner slightly higher so L-extensions across tengen
        # still anchor to the corner being studied.
        weight = 1.0 + (abs(dx) + abs(dy)) / BOARD_SIZE
        if dx >= 0 and dy >= 0:
            counts[QUADRANT_TOP_RIGHT] += weight
        elif dx < 0 and dy >= 0:
            counts[QUADRANT_TOP_LEFT] += weight
        elif dx < 0 and dy < 0:
            counts[QUADRANT_BOTTOM_LEFT] += weight
        else:
            counts[QUADRANT_BOTTOM_RIGHT] += weight

    best_q, best_score = max(counts.items(), key=lambda kv: kv[1])
    if best_score == 0.0:
        return QUADRANT_CENTER
    return best_q


# --- 8 Dihedral (D4) spatial symmetries on 0..18 x 0..18 ---

D4_NAMES: Tuple[str, ...] = (
    "ident",
    "rot90",
    "rot180",
    "rot270",
    "flip_x",
    "flip_y",
    "diag_main",
    "diag_anti",
)

# Inverse D4 index for each of the 8 D4 transforms
D4_INVERSE: Tuple[int, ...] = (0, 3, 2, 1, 4, 5, 6, 7)


def apply_d4_coord(d4_id: int, coord: Optional[Coord]) -> Optional[Coord]:
    if coord is None:
        return None
    x, y = coord
    n1 = BOARD_SIZE - 1
    if d4_id == 0:
        return (x, y)
    if d4_id == 1:
        return (n1 - y, x)
    if d4_id == 2:
        return (n1 - x, n1 - y)
    if d4_id == 3:
        return (y, n1 - x)
    if d4_id == 4:
        return (n1 - x, y)
    if d4_id == 5:
        return (x, n1 - y)
    if d4_id == 6:
        return (y, x)
    if d4_id == 7:
        return (n1 - y, n1 - x)
    raise ValueError(f"Invalid d4_id: {d4_id}")


def _build_d4_index_maps() -> Tuple[Tuple[int, ...], ...]:
    maps: List[Tuple[int, ...]] = []
    for d4_id in range(8):
        perm = [0] * NUM_POINTS
        for idx in range(NUM_POINTS):
            x, y = idx % BOARD_SIZE, idx // BOARD_SIZE
            nx, ny = apply_d4_coord(d4_id, (x, y))  # type: ignore[misc]
            perm[idx] = BIT[ny * BOARD_SIZE + nx]
        maps.append(tuple(perm))
    return tuple(maps)


D4_BIT_MAP: Tuple[Tuple[int, ...], ...] = _build_d4_index_maps()


def transform_bb(bb: int, d4_id: int) -> int:
    """Apply D4 spatial symmetry `d4_id` to a 361-bit bitboard."""
    if d4_id == 0 or bb == 0:
        return bb
    bit_map = D4_BIT_MAP[d4_id]
    out = 0
    rem = bb
    while rem:
        lsb = rem & -rem
        out |= bit_map[lsb.bit_length() - 1]
        rem ^= lsb
    return out


def swap_color(player: str, color_swap: bool) -> str:
    if not color_swap:
        return player
    if player == "B":
        return "W"
    if player == "W":
        return "B"
    return player


@dataclass(frozen=True)
class SymmetryTransform:
    """Element of D4 x Z2 mapping User Space -> Game Space.

    To map a matched game BACK into the user's input orientation and colors,
    use `inverse()` (or `map_game_coord_to_user` / `map_game_color_to_user`).
    """

    d4_id: int  # 0..7: spatial map User -> Game
    color_swap: bool = False  # True if User B/W corresponds to Game W/B

    @property
    def sym_id(self) -> int:
        return (self.d4_id << 1) | int(self.color_swap)

    @staticmethod
    def from_id(sym_id: int) -> "SymmetryTransform":
        return SymmetryTransform(d4_id=sym_id >> 1, color_swap=bool(sym_id & 1))

    @property
    def inverse_d4_id(self) -> int:
        return D4_INVERSE[self.d4_id]

    def inverse(self) -> "SymmetryTransform":
        return SymmetryTransform(d4_id=self.inverse_d4_id, color_swap=self.color_swap)

    def map_user_coord_to_game(self, coord: Optional[Coord]) -> Optional[Coord]:
        return apply_d4_coord(self.d4_id, coord)

    def map_game_coord_to_user(self, coord: Optional[Coord]) -> Optional[Coord]:
        return apply_d4_coord(self.inverse_d4_id, coord)

    def map_game_color_to_user(self, color: str) -> str:
        return swap_color(color, self.color_swap)

    def map_game_bitboards_to_user(self, game_b: int, game_w: int) -> Tuple[int, int]:
        inv_d4 = self.inverse_d4_id
        tb = transform_bb(game_b, inv_d4)
        tw = transform_bb(game_w, inv_d4)
        return (tw, tb) if self.color_swap else (tb, tw)

    def short_label(self) -> str:
        spatial = D4_NAMES[self.d4_id]
        return f"{spatial}+swapBW" if self.color_swap else spatial


ALL_SYMMETRIES: Tuple[SymmetryTransform, ...] = tuple(
    SymmetryTransform(d4_id=d4, color_swap=swap) for d4 in range(8) for swap in (False, True)
)


@dataclass(frozen=True)
class CompiledSymmetryQuery:
    """One deduplicated (mask, black, white) bitboard target in Game Space."""

    transform: SymmetryTransform
    q_mask: int
    q_black: int
    q_white: int


def compile_pattern_queries(
    mask_bb: int,
    user_black_bb: int,
    user_white_bb: int,
    include_color_swap: bool = True,
) -> List[CompiledSymmetryQuery]:
    """Compile user pattern into deduplicated Game-Space bitboard queries across D4 (x Z2).

    Only stones inside `mask_bb` participate in the local pattern filter.
    If the user's pattern + mask is self-symmetric (for instance, a symmetric corner pattern
    along the main diagonal), identical `(q_mask, q_black, q_white)` targets are deduplicated
    preferring identity / non-color-swapped transforms first.
    """
    pat_b = user_black_bb & mask_bb
    pat_w = user_white_bb & mask_bb
    seen: Set[Tuple[int, int, int]] = set()
    queries: List[CompiledSymmetryQuery] = []

    # Order non-swapped symmetries first, then color-swapped, with identity first
    candidates = [SymmetryTransform(d4, False) for d4 in range(8)]
    if include_color_swap:
        candidates.extend(SymmetryTransform(d4, True) for d4 in range(8))

    for tf in candidates:
        q_mask = transform_bb(mask_bb, tf.d4_id)
        src_b = pat_w if tf.color_swap else pat_b
        src_w = pat_b if tf.color_swap else pat_w
        q_b = transform_bb(src_b, tf.d4_id)
        q_w = transform_bb(src_w, tf.d4_id)
        key = (q_mask, q_b, q_w)
        if key not in seen:
            seen.add(key)
            queries.append(CompiledSymmetryQuery(transform=tf, q_mask=q_mask, q_black=q_b, q_white=q_w))

    return queries
