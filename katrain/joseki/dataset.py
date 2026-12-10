"""Fast SGF indexing, human dataset downloading, and 16-way symmetry turn-span search."""

from __future__ import annotations

import json
import os
import sqlite3
import tarfile
import tempfile
import threading
import time
import zipfile
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import urllib3

from katrain.core.constants import DATA_FOLDER
from katrain.joseki.ranks import (
    RANK_UNKNOWN_SENTINEL,
    RankFilter,
    format_rank_val,
    ogs_ranking_to_rank_val,
    parse_rank_string,
    rank_band_name,
)
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    NUM_POINTS,
    CompiledSymmetryQuery,
    Coord,
    SymmetryTransform,
    bb_to_coords,
    compile_pattern_queries,
    coord_to_gtp,
)

DATASETS_SUBDIR = "joseki_datasets"
BB_BYTE_LEN = 46  # ceil(361 / 8) = 46 bytes

PASS_COORD_CODE = 361
PASS_DIFF_CODE = 722
COMPLEX_DIFF_BASE = 1000


def default_datasets_dir() -> Path:
    path = Path(os.path.expanduser(DATA_FOLDER)) / DATASETS_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _int_to_bb_bytes(bb: int) -> bytes:
    return bb.to_bytes(BB_BYTE_LEN, "big")


def _bb_bytes_to_int(b: bytes) -> int:
    return int.from_bytes(b, "big")


# Precompute 4-connected neighbor indices and bitmasks for 19x19 capture simulation
def _build_neighbors() -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    idx_neighbors: List[Tuple[int, ...]] = []
    mask_neighbors: List[int] = []
    for idx in range(NUM_POINTS):
        x, y = idx % BOARD_SIZE, idx // BOARD_SIZE
        nbs: List[int] = []
        nb_mask = 0
        if x > 0:
            nbs.append(idx - 1)
            nb_mask |= BIT[idx - 1]
        if x < BOARD_SIZE - 1:
            nbs.append(idx + 1)
            nb_mask |= BIT[idx + 1]
        if y > 0:
            nbs.append(idx - BOARD_SIZE)
            nb_mask |= BIT[idx - BOARD_SIZE]
        if y < BOARD_SIZE - 1:
            nbs.append(idx + BOARD_SIZE)
            nb_mask |= BIT[idx + BOARD_SIZE]
        idx_neighbors.append(tuple(nbs))
        mask_neighbors.append(nb_mask)
    return tuple(idx_neighbors), tuple(mask_neighbors)


NEIGHBORS_IDX, NEIGHBORS_MASK = _build_neighbors()


class FastBoard19:
    """Bitboard-backed 19x19 Go board supporting moves, captures, and setup stones."""

    __slots__ = ("black", "white")

    def __init__(self, black: int = 0, white: int = 0) -> None:
        self.black = black
        self.white = white

    def copy(self) -> "FastBoard19":
        return FastBoard19(self.black, self.white)

    def color_at(self, x: int, y: int) -> Optional[str]:
        bit = BIT[y * BOARD_SIZE + x]
        if self.black & bit:
            return "B"
        if self.white & bit:
            return "W"
        return None

    def set_stone(self, color: Optional[str], x: int, y: int) -> None:
        bit = BIT[y * BOARD_SIZE + x]
        self.black &= ~bit
        self.white &= ~bit
        if color == "B":
            self.black |= bit
        elif color == "W":
            self.white |= bit

    @staticmethod
    def _group_and_has_liberty(seed_idx: int, same_bb: int, empty_bb: int) -> Tuple[int, bool]:
        """Flood-fill connected group containing `seed_idx` in `same_bb`."""
        group = BIT[seed_idx]
        stack = [seed_idx]
        has_lib = False
        while stack:
            cur = stack.pop()
            if NEIGHBORS_MASK[cur] & empty_bb:
                has_lib = True
            for nb in NEIGHBORS_IDX[cur]:
                nb_bit = BIT[nb]
                if (same_bb & nb_bit) and not (group & nb_bit):
                    group |= nb_bit
                    stack.append(nb)
        return group, has_lib

    def play_idx(self, is_white: bool, idx: Optional[int], strict: bool = False) -> Tuple[int, int]:
        """Play a move at `idx` (0..360) or Pass (`None`). Returns `(diff_black, diff_white)` XOR masks."""
        if idx is None or idx >= NUM_POINTS:
            return (0, 0)
        bit = BIT[idx]
        if (self.black | self.white) & bit:
            if strict:
                raise ValueError("Occupied intersection")
            # Tolerate quirky historical SGFs that overwrite an occupied point
            self.black &= ~bit
            self.white &= ~bit

        old_b, old_w = self.black, self.white
        if is_white:
            self.white |= bit
            my_bb, opp_bb = self.white, self.black
        else:
            self.black |= bit
            my_bb, opp_bb = self.black, self.white

        empty_bb = ~(my_bb | opp_bb)
        captured_opp = 0
        checked_opp = 0
        for nb in NEIGHBORS_IDX[idx]:
            nb_bit = BIT[nb]
            if (opp_bb & nb_bit) and not (checked_opp & nb_bit):
                grp, has_lib = self._group_and_has_liberty(nb, opp_bb, empty_bb)
                checked_opp |= grp
                if not has_lib:
                    captured_opp |= grp

        if captured_opp:
            opp_bb ^= captured_opp
            empty_bb |= captured_opp
        else:
            grp, has_lib = self._group_and_has_liberty(idx, my_bb, empty_bb)
            if not has_lib:
                if strict:
                    # Rollback illegal suicide in interactive play
                    self.black, self.white = old_b, old_w
                    raise ValueError("Illegal suicide move")
                # Multi-stone suicide rulesets (New Zealand / Tromp-Taylor / Ing)
                my_bb ^= grp

        if is_white:
            self.white, self.black = my_bb, opp_bb
        else:
            self.black, self.white = my_bb, opp_bb

        return (old_b ^ self.black, old_w ^ self.white)


# --- SGF main-line parser ---


def _decode_sgf_coord(val: str) -> List[int]:
    """Decode an SGF coordinate or compressed rectangle ('aa' or 'aa:cc') into 0..360 indices (empty = pass)."""
    s = val.strip()
    if not s or s == "tt":
        return []
    if len(s) == 2:
        x = ord(s[0]) - 97
        y_sgf = ord(s[1]) - 97
        if 0 <= x < BOARD_SIZE and 0 <= y_sgf < BOARD_SIZE:
            y = (BOARD_SIZE - 1) - y_sgf
            return [y * BOARD_SIZE + x]
        return []
    if len(s) == 5 and s[2] == ":":
        x1, y1_s = ord(s[0]) - 97, ord(s[1]) - 97
        x2, y2_s = ord(s[3]) - 97, ord(s[4]) - 97
        out: List[int] = []
        for xs in range(min(x1, x2), max(x1, x2) + 1):
            for ys in range(min(y1_s, y2_s), max(y1_s, y2_s) + 1):
                if 0 <= xs < BOARD_SIZE and 0 <= ys < BOARD_SIZE:
                    y = (BOARD_SIZE - 1) - ys
                    out.append(y * BOARD_SIZE + xs)
        return out
    return []


@dataclass
class ParsedGameRecord:
    source_key: str
    black_name: str
    white_name: str
    black_rank: Optional[int]
    white_rank: Optional[int]
    black_rank_str: str
    white_rank_str: str
    komi: float
    rules: str
    result: str
    date_str: str
    event: str
    handicap: int
    num_turns: int
    init_b: int
    init_w: int
    ever_b: int
    ever_w: int
    turn_diffs: bytes
    moves_raw: bytes
    sgf_bytes: bytes


def parse_sgf_mainline_fast(
    sgf_bytes: bytes,
    source_key: str = "",
    default_pro: bool = False,
    min_moves: int = 10,
) -> Optional[ParsedGameRecord]:
    """Tokenize SGF main line and encode compact bitboard diffs. Returns None if not a valid 19x19 game."""
    try:
        text = sgf_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = sgf_bytes.decode("latin-1", errors="replace")

    n = len(text)
    i = text.find("(")
    if i < 0:
        return None

    # Parse SGF tree following ONLY the first child variation at any branching point.
    # Each node is a list of (prop_ident, [values...]).
    nodes: List[List[Tuple[str, List[str]]]] = []
    depth = 0
    skip_depth: Optional[int] = None
    saw_child_at_depth: Set[int] = set()
    cur_node: Optional[List[Tuple[str, List[str]]]] = None

    while i < n:
        ch = text[i]
        if skip_depth is not None:
            if ch == "[":
                i += 1
                while i < n:
                    if text[i] == "\\":
                        i += 2
                    elif text[i] == "]":
                        i += 1
                        break
                    else:
                        i += 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == skip_depth:
                    skip_depth = None
                depth -= 1
            i += 1
            continue

        if ch == "(":
            if depth in saw_child_at_depth:
                depth += 1
                skip_depth = depth
            else:
                saw_child_at_depth.add(depth)
                depth += 1
            i += 1
        elif ch == ")":
            saw_child_at_depth.discard(depth)
            depth -= 1
            i += 1
            if depth <= 0:
                break
        elif ch == ";":
            cur_node = []
            nodes.append(cur_node)
            i += 1
        elif "A" <= ch <= "Z" or "a" <= ch <= "z":
            ident_chars: List[str] = []
            while i < n and ("A" <= text[i] <= "Z" or "a" <= text[i] <= "z"):
                if "A" <= text[i] <= "Z":
                    ident_chars.append(text[i])
                i += 1
            ident = "".join(ident_chars)
            while i < n and text[i] in " \t\r\n":
                i += 1
            vals: List[str] = []
            while i < n and text[i] == "[":
                i += 1
                buf: List[str] = []
                while i < n:
                    c2 = text[i]
                    if c2 == "\\" and i + 1 < n:
                        buf.append(text[i + 1])
                        i += 2
                    elif c2 == "]":
                        i += 1
                        break
                    else:
                        buf.append(c2)
                        i += 1
                vals.append("".join(buf))
                while i < n and text[i] in " \t\r\n":
                    i += 1
            if cur_node is not None and ident and vals:
                cur_node.append((ident, vals))
        else:
            i += 1

    if not nodes:
        return None

    # Extract root properties
    headers: Dict[str, str] = {}
    board = FastBoard19()

    for prop, vals in nodes[0]:
        if prop in ("SZ", "GM", "PB", "PW", "BR", "WR", "KM", "RU", "RE", "DT", "EV", "HA"):
            headers[prop] = vals[0].strip()

    if headers.get("GM", "1") != "1":
        return None

    sz_str = headers.get("SZ", "19")
    if ":" in sz_str:
        parts = sz_str.split(":", 1)
        if parts[0].strip() != "19" or parts[1].strip() != "19":
            return None
    elif sz_str != "19":
        return None

    # Apply root setup stones (AB, AW, AE) if present without move in node 0
    node0_has_move = any(prop in ("B", "W") for prop, _ in nodes[0])
    start_node_idx = 0 if node0_has_move else 1
    if not node0_has_move:
        for prop, vals in nodes[0]:
            if prop == "AB":
                for v in vals:
                    for idx in _decode_sgf_coord(v):
                        board.black |= BIT[idx]
                        board.white &= ~BIT[idx]
            elif prop == "AW":
                for v in vals:
                    for idx in _decode_sgf_coord(v):
                        board.white |= BIT[idx]
                        board.black &= ~BIT[idx]
            elif prop == "AE":
                for v in vals:
                    for idx in _decode_sgf_coord(v):
                        board.black &= ~BIT[idx]
                        board.white &= ~BIT[idx]

    init_b, init_w = board.black, board.white
    ever_b, ever_w = init_b, init_w

    diffs_arr = array("H")
    moves_arr = array("H")

    for node in nodes[start_node_idx:]:
        move_prop: Optional[str] = None
        move_val: Optional[str] = None
        setup_ops: List[Tuple[str, List[str]]] = []
        for prop, vals in node:
            if prop in ("B", "W") and move_prop is None:
                move_prop = prop
                move_val = vals[0] if vals else ""
            elif prop in ("AB", "AW", "AE"):
                setup_ops.append((prop, vals))

        if move_prop is None and not setup_ops:
            continue

        old_b, old_w = board.black, board.white

        if setup_ops:
            for prop, vals in setup_ops:
                for v in vals:
                    for idx in _decode_sgf_coord(v):
                        if prop == "AB":
                            board.black |= BIT[idx]
                            board.white &= ~BIT[idx]
                        elif prop == "AW":
                            board.white |= BIT[idx]
                            board.black &= ~BIT[idx]
                        elif prop == "AE":
                            board.black &= ~BIT[idx]
                            board.white &= ~BIT[idx]

        if move_prop is not None:
            is_white = move_prop == "W"
            coords = _decode_sgf_coord(move_val or "")
            move_idx = coords[0] if coords else None
            board.play_idx(is_white, move_idx, strict=False)
            coord_code = move_idx if move_idx is not None else PASS_COORD_CODE
            moves_arr.append((int(is_white) << 9) | coord_code)
        else:
            moves_arr.append(PASS_COORD_CODE)

        db = old_b ^ board.black
        dw = old_w ^ board.white
        ever_b |= board.black
        ever_w |= board.white

        # Fast-path single-stone non-capture move
        if dw == 0 and db != 0 and (db & (db - 1)) == 0:
            diffs_arr.append(db.bit_length() - 1)
        elif db == 0 and dw != 0 and (dw & (dw - 1)) == 0:
            diffs_arr.append(NUM_POINTS + dw.bit_length() - 1)
        elif db == 0 and dw == 0:
            diffs_arr.append(PASS_DIFF_CODE)
        else:
            ops: List[int] = []
            rem = db
            while rem:
                lsb = rem & -rem
                ops.append(lsb.bit_length() - 1)
                rem ^= lsb
            rem = dw
            while rem:
                lsb = rem & -rem
                ops.append(NUM_POINTS + lsb.bit_length() - 1)
                rem ^= lsb
            diffs_arr.append(COMPLEX_DIFF_BASE + len(ops))
            diffs_arr.extend(ops)

    num_turns = len(moves_arr)
    if num_turns < min_moves:
        return None

    br_str = headers.get("BR", "")
    wr_str = headers.get("WR", "")
    br_val = parse_rank_string(br_str, default_pro=default_pro)
    wr_val = parse_rank_string(wr_str, default_pro=default_pro)

    try:
        komi = float(headers.get("KM", "6.5"))
    except ValueError:
        komi = 6.5

    try:
        handicap = int(headers.get("HA", "0"))
    except ValueError:
        handicap = 0

    return ParsedGameRecord(
        source_key=source_key,
        black_name=headers.get("PB", "Black"),
        white_name=headers.get("PW", "White"),
        black_rank=br_val,
        white_rank=wr_val,
        black_rank_str=br_str or (format_rank_val(br_val) if br_val is not None else ""),
        white_rank_str=wr_str or (format_rank_val(wr_val) if wr_val is not None else ""),
        komi=komi,
        rules=headers.get("RU", "japanese"),
        result=headers.get("RE", ""),
        date_str=headers.get("DT", ""),
        event=headers.get("EV", ""),
        handicap=handicap,
        num_turns=num_turns,
        init_b=init_b,
        init_w=init_w,
        ever_b=ever_b,
        ever_w=ever_w,
        turn_diffs=diffs_arr.tobytes(),
        moves_raw=moves_arr.tobytes(),
        sgf_bytes=sgf_bytes,
    )


# --- In-memory indexed game & search structures ---


_BOT_NAME_TOKENS = (
    "bot",
    "katago",
    "leela",
    "zen19",
    "zen19l",
    "zen19s",
    "zen19x",
    "crazystone",
    "fineart",
    "golaxy",
    "minigo",
    "gnugo",
    "pachi",
    "fuego",
    "raynz",
    "aq_",
    "sai_",
    "elf_",
)


def is_likely_bot_name(name: str) -> bool:
    if not name:
        return False
    low = name.strip().lower()
    return any(tok in low for tok in _BOT_NAME_TOKENS)


@dataclass(slots=True)
class IndexedGame:
    uid: int  # unique runtime ID across loaded DBs
    db_path: str
    db_row_id: int
    source_key: str
    black_name: str
    white_name: str
    black_rank: Optional[int]
    white_rank: Optional[int]
    black_rank_str: str
    white_rank_str: str
    komi: float
    rules: str
    result: str
    date_str: str
    event: str
    handicap: int
    num_turns: int
    init_b: int
    init_w: int
    ever_b: int
    ever_w: int
    turn_diffs: bytes
    moves_raw: bytes

    @property
    def year(self) -> Optional[int]:
        """Year the game was played, from the SGF date (`None` when missing or unparseable)."""
        d = self.date_str
        if len(d) >= 4 and d[:4].isdigit():
            y = int(d[:4])
            return y if 1000 <= y <= 2999 else None
        return None

    @property
    def is_handicap_or_setup(self) -> bool:
        return self.handicap > 0 or self.init_b != 0 or self.init_w != 0

    @property
    def has_bot_player(self) -> bool:
        return is_likely_bot_name(self.black_name) or is_likely_bot_name(self.white_name)

    @property
    def stable_id(self) -> str:
        if self.source_key:
            return self.source_key
        return f"{Path(self.db_path).name}#{self.db_row_id}"

    def decode_moves(self) -> List[Tuple[str, Optional[Coord]]]:
        """Return list of length `num_turns` with `(player, (x, y) or None)` in Game Space."""
        arr = array("H")
        arr.frombytes(self.moves_raw)
        out: List[Tuple[str, Optional[Coord]]] = []
        for code in arr:
            player = "W" if (code >> 9) else "B"
            c_idx = code & 0x1FF
            coord = None if c_idx >= NUM_POINTS else (c_idx % BOARD_SIZE, c_idx // BOARD_SIZE)
            out.append((player, coord))
        return out

    def reconstruct_board_states(self) -> List[Tuple[int, int]]:
        """Return `(black_bb, white_bb)` for turns `0 .. num_turns` in Game Space."""
        b, w = self.init_b, self.init_w
        states: List[Tuple[int, int]] = [(b, w)]
        diffs = array("H")
        diffs.frombytes(self.turn_diffs)
        pos = 0
        n = len(diffs)
        while pos < n:
            code = diffs[pos]
            pos += 1
            if code < NUM_POINTS:
                b ^= BIT[code]
            elif code < 2 * NUM_POINTS:
                w ^= BIT[code - NUM_POINTS]
            elif code == PASS_DIFF_CODE:
                pass
            else:
                cnt = code - COMPLEX_DIFF_BASE
                end = pos + cnt
                while pos < end:
                    op = diffs[pos]
                    pos += 1
                    if op < NUM_POINTS:
                        b ^= BIT[op]
                    else:
                        w ^= BIT[op - NUM_POINTS]
            states.append((b, w))
        return states

    def board_state_at(self, turn: int) -> Tuple[int, int]:
        """Return `(black_bb, white_bb)` at `turn` in Game Space without decoding later turns."""
        b, w = self.init_b, self.init_w
        if turn <= 0:
            return (b, w)
        diffs = array("H")
        diffs.frombytes(self.turn_diffs)
        pos = 0
        n = len(diffs)
        t = 0
        while pos < n and t < turn:
            code = diffs[pos]
            pos += 1
            if code < NUM_POINTS:
                b ^= BIT[code]
            elif code < 2 * NUM_POINTS:
                w ^= BIT[code - NUM_POINTS]
            elif code == PASS_DIFF_CODE:
                pass
            else:
                cnt = code - COMPLEX_DIFF_BASE
                end = pos + cnt
                while pos < end:
                    op = diffs[pos]
                    pos += 1
                    if op < NUM_POINTS:
                        b ^= BIT[op]
                    else:
                        w ^= BIT[op - NUM_POINTS]
            t += 1
        return (b, w)

    def board_states_at_turns(self, turns: Sequence[int]) -> Dict[int, Tuple[int, int]]:
        """Decode `(black_bb, white_bb)` for multiple target `turns` in a single forward pass."""
        if not turns:
            return {}
        wanted = sorted({max(0, min(self.num_turns, int(x))) for x in turns})
        max_t = wanted[-1]
        wanted_set = set(wanted)
        out: Dict[int, Tuple[int, int]] = {}
        b, w = self.init_b, self.init_w
        if 0 in wanted_set:
            out[0] = (b, w)
        if max_t == 0:
            return out

        diffs = array("H")
        diffs.frombytes(self.turn_diffs)
        pos = 0
        n = len(diffs)
        t = 0
        while pos < n and t < max_t:
            code = diffs[pos]
            pos += 1
            if code < NUM_POINTS:
                b ^= BIT[code]
            elif code < 2 * NUM_POINTS:
                w ^= BIT[code - NUM_POINTS]
            elif code == PASS_DIFF_CODE:
                pass
            else:
                cnt = code - COMPLEX_DIFF_BASE
                end = pos + cnt
                while pos < end:
                    op = diffs[pos]
                    pos += 1
                    if op < NUM_POINTS:
                        b ^= BIT[op]
                    else:
                        w ^= BIT[op - NUM_POINTS]
            t += 1
            if t in wanted_set:
                out[t] = (b, w)
        return out


@dataclass(frozen=True)
class MatchSpan:
    """A maximal contiguous range of turns `[start_turn, end_turn]` matching the user's pattern."""

    game: IndexedGame
    transform: SymmetryTransform  # User Space -> Game Space
    start_turn: int
    end_turn: int
    next_local_move: Optional[Tuple[str, Optional[Coord]]]  # Mapped to User Space at `end_turn + 1` if any

    @property
    def span_length(self) -> int:
        return self.end_turn - self.start_turn + 1

    @property
    def mapped_black_name(self) -> str:
        return self.game.white_name if self.transform.color_swap else self.game.black_name

    @property
    def mapped_white_name(self) -> str:
        return self.game.black_name if self.transform.color_swap else self.game.white_name

    @property
    def mapped_black_rank(self) -> Optional[int]:
        return self.game.white_rank if self.transform.color_swap else self.game.black_rank

    @property
    def mapped_white_rank(self) -> Optional[int]:
        return self.game.black_rank if self.transform.color_swap else self.game.white_rank

    def format_summary_line(self) -> str:
        br = format_rank_val(self.mapped_black_rank)
        wr = format_rank_val(self.mapped_white_rank)
        turns_str = (
            f"T{self.start_turn}"
            if self.start_turn == self.end_turn
            else f"T{self.start_turn}-{self.end_turn} ({self.span_length}p)"
        )
        next_str = ""
        if self.next_local_move is not None:
            p, c = self.next_local_move
            next_str = f" -> T{self.end_turn + 1} {p} {coord_to_gtp(c)}"
        sym_tag = f" [{self.transform.short_label()}]" if self.transform.sym_id != 0 else ""
        return f"B({br}) {self.mapped_black_name[:12]} vs W({wr}) {self.mapped_white_name[:12]}  |  {turns_str}{next_str}{sym_tag}"


@dataclass
class MappedGamePreview:
    """Full game history transformed into the user's input orientation and stone colors."""

    span: MatchSpan
    board_states_user: List[Tuple[int, int]]  # length num_turns + 1
    moves_user: List[Tuple[str, Optional[Coord]]]  # length num_turns (index t-1 is turn t)

    def to_sgf_string(self) -> str:
        """Build a valid 19x19 SGF string in the user's mapped orientation and colors."""
        g = self.span.game
        tf = self.span.transform
        b_name = self.span.mapped_black_name
        w_name = self.span.mapped_white_name
        br = format_rank_val(self.span.mapped_black_rank)
        wr = format_rank_val(self.span.mapped_white_rank)
        init_b, init_w = self.board_states_user[0]

        def _esc(s: str) -> str:
            return s.replace("\\", "\\\\").replace("]", "\\]")

        def _coord_sgf(c: Optional[Coord]) -> str:
            if c is None:
                return ""
            x, y = c
            return chr(97 + x) + chr(97 + (BOARD_SIZE - 1 - y))

        parts = [
            "(;FF[4]GM[1]SZ[19]CA[UTF-8]",
            f"PB[{_esc(b_name)}]PW[{_esc(w_name)}]",
        ]
        if br != "?":
            parts.append(f"BR[{br}]")
        if wr != "?":
            parts.append(f"WR[{wr}]")
        komi = -g.komi if tf.color_swap else g.komi
        parts.append(f"KM[{komi}]RU[{_esc(g.rules)}]")
        if g.date_str:
            parts.append(f"DT[{_esc(g.date_str)}]")
        if g.event:
            parts.append(f"EV[{_esc(g.event)}]")
        if init_b:
            ab = "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(init_b))
            parts.append(f"AB{ab}")
        if init_w:
            aw = "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(init_w))
            parts.append(f"AW{aw}")
        for player, coord in self.moves_user:
            parts.append(f";{player}[{_coord_sgf(coord)}]")
        parts.append(")")
        return "".join(parts)


@dataclass
class SearchStats:
    total_games_loaded: int
    rank_eligible_games: int
    candidate_games_scanned: int
    matched_games: int
    matched_spans: int
    total_matching_turns: int
    elapsed_sec: float


# --- SQLite persistence & multi-DB collection ---

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT UNIQUE,
    black_name TEXT,
    white_name TEXT,
    black_rank INTEGER,
    white_rank INTEGER,
    black_rank_str TEXT,
    white_rank_str TEXT,
    komi REAL,
    rules TEXT,
    result TEXT,
    date_str TEXT,
    event TEXT,
    handicap INTEGER,
    num_turns INTEGER,
    init_b BLOB,
    init_w BLOB,
    ever_b BLOB,
    ever_w BLOB,
    turn_diffs BLOB,
    moves_raw BLOB,
    sgf_zlib BLOB
);
"""


def write_records_to_sqlite(
    db_path: Path, records: Iterable[ParsedGameRecord], pack_label: str = "", store_sgf: bool = True
) -> int:
    """Insert parsed game records into `db_path` (creating schema if needed). Returns newly inserted count."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)
        if pack_label:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('label', ?)", (pack_label,))
        inserted = 0
        batch: List[Tuple] = []
        for rec in records:
            b_rank = rec.black_rank if rec.black_rank is not None else RANK_UNKNOWN_SENTINEL
            w_rank = rec.white_rank if rec.white_rank is not None else RANK_UNKNOWN_SENTINEL
            batch.append(
                (
                    rec.source_key,
                    rec.black_name,
                    rec.white_name,
                    b_rank,
                    w_rank,
                    rec.black_rank_str,
                    rec.white_rank_str,
                    rec.komi,
                    rec.rules,
                    rec.result,
                    rec.date_str,
                    rec.event,
                    rec.handicap,
                    rec.num_turns,
                    _int_to_bb_bytes(rec.init_b),
                    _int_to_bb_bytes(rec.init_w),
                    _int_to_bb_bytes(rec.ever_b),
                    _int_to_bb_bytes(rec.ever_w),
                    rec.turn_diffs,
                    rec.moves_raw,
                    zlib.compress(rec.sgf_bytes, level=6) if store_sgf else b"",
                )
            )
            if len(batch) >= 500:
                cur = conn.executemany(
                    """INSERT OR IGNORE INTO games (
                        source_key, black_name, white_name, black_rank, white_rank,
                        black_rank_str, white_rank_str, komi, rules, result, date_str,
                        event, handicap, num_turns, init_b, init_w, ever_b, ever_w,
                        turn_diffs, moves_raw, sgf_zlib
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    batch,
                )
                inserted += max(0, cur.rowcount)
                conn.commit()
                batch.clear()
        if batch:
            cur = conn.executemany(
                """INSERT OR IGNORE INTO games (
                    source_key, black_name, white_name, black_rank, white_rank,
                    black_rank_str, white_rank_str, komi, rules, result, date_str,
                    event, handicap, num_turns, init_b, init_w, ever_b, ever_w,
                    turn_diffs, moves_raw, sgf_zlib
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                batch,
            )
            inserted += max(0, cur.rowcount)
            conn.commit()
        return inserted
    finally:
        conn.close()


def _iter_sgfs_from_path(source_path: Path) -> Iterable[Tuple[str, bytes]]:
    """Yield `(source_key, sgf_bytes)` from a directory, `.sgf`, `.zip`, or `.tar*` archive."""
    name_low = source_path.name.lower()
    if source_path.is_dir():
        for root, _dirs, files in os.walk(source_path):
            for fname in sorted(files):
                if fname.lower().endswith(".sgf"):
                    fpath = Path(root) / fname
                    rel = str(fpath.relative_to(source_path))
                    try:
                        yield (f"{source_path.name}:{rel}", fpath.read_bytes())
                    except OSError:
                        continue
    elif name_low.endswith(".sgf"):
        yield (source_path.name, source_path.read_bytes())
    elif name_low.endswith(".zip"):
        with zipfile.ZipFile(source_path, "r") as zf:
            for info in zf.infolist():
                if not info.is_dir() and info.filename.lower().endswith(".sgf"):
                    yield (f"{source_path.name}:{info.filename}", zf.read(info.filename))
    elif any(name_low.endswith(ext) for ext in (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar")):
        with tarfile.open(source_path, "r:*") as tf:
            for member in tf:
                if member.isfile() and member.name.lower().endswith(".sgf"):
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        yield (f"{source_path.name}:{member.name}", extracted.read())


def import_sgf_source_to_db(
    source_path: Path,
    db_path: Path,
    default_pro: bool = False,
    pack_label: str = "",
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[int, int]:
    """Parse all 19x19 SGFs from `source_path` into `db_path`. Returns `(parsed_count, inserted_count)`."""
    parsed_count = 0

    def _record_stream() -> Iterable[ParsedGameRecord]:
        nonlocal parsed_count
        seen = 0
        for key, raw_bytes in _iter_sgfs_from_path(source_path):
            seen += 1
            rec = parse_sgf_mainline_fast(raw_bytes, source_key=key, default_pro=default_pro)
            if rec is not None:
                parsed_count += 1
                yield rec
            if progress_cb and seen % 250 == 0:
                progress_cb(seen, parsed_count)

    inserted = write_records_to_sqlite(db_path, _record_stream(), pack_label=pack_label or source_path.stem)
    if progress_cb:
        progress_cb(parsed_count, parsed_count)
    return parsed_count, inserted


@dataclass
class DatasetPackStatus:
    """Combined status for a built-in or user-imported `.db` dataset pack."""

    pack_id: str
    title: str
    description: str
    db_path: Path
    builtin_pack: Optional[BuiltinDatasetPack]
    is_downloaded: bool
    is_enabled: bool
    game_count: int
    kind: str = "download"  # "folder" (user folder, SGFs read in place), "imported" (local copy) or "download"
    folder_path: str = ""
    is_available: bool = True  # False when a user folder can no longer be found


USER_FOLDER_ID_PREFIX = "folder_"


def sync_folder_index(
    folder: Path,
    db_path: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[int, int, int]:
    """Bring the search index for a user SGF folder up to date. Returns `(sgf_files, added, removed)`.

    The SGF files stay where they are and are never copied: the index only holds the per-game search
    data (players, ranks, moves as bitboards). Unchanged files are skipped by modification time and
    size, so re-syncing an unchanged folder only costs a directory walk.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.execute("CREATE TABLE IF NOT EXISTS files (source_key TEXT PRIMARY KEY, mtime REAL, size INTEGER)")
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('label', ?)", (folder.name or str(folder),))
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('folder_path', ?)", (str(folder),))
        conn.commit()
        known = {k: (m, sz) for k, m, sz in conn.execute("SELECT source_key, mtime, size FROM files")}
    finally:
        conn.close()

    on_disk: Dict[str, Tuple[float, int]] = {}
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.lower().endswith(".sgf") and not fname.startswith("."):
                fpath = os.path.join(root, fname)
                try:
                    st = os.stat(fpath)
                except OSError:
                    continue
                on_disk[fpath] = (st.st_mtime, st.st_size)

    changed = [k for k, v in on_disk.items() if known.get(k) != v]
    removed = [k for k in known if k not in on_disk]
    stale = [*removed, *[k for k in changed if k in known]]

    if stale:
        conn = sqlite3.connect(str(db_path))
        try:
            for i in range(0, len(stale), 500):
                chunk = stale[i : i + 500]
                marks = ",".join("?" * len(chunk))
                conn.execute(f"DELETE FROM games WHERE source_key IN ({marks})", chunk)
                conn.execute(f"DELETE FROM files WHERE source_key IN ({marks})", chunk)
            conn.commit()
        finally:
            conn.close()

    added = 0
    if changed:
        done: List[Tuple[str, float, int]] = []

        def _records() -> Iterable[ParsedGameRecord]:
            for idx, fpath in enumerate(changed):
                if progress_cb and idx % 100 == 0:
                    progress_cb(idx, len(changed))
                try:
                    raw = Path(fpath).read_bytes()
                except OSError:
                    continue
                # Remember every file we looked at, including ones that are not usable 19x19 games,
                # so they are not re-read on every sync.
                done.append((fpath, *on_disk[fpath]))
                try:
                    rec = parse_sgf_mainline_fast(raw, source_key=fpath)
                except Exception:
                    rec = None
                if rec is not None:
                    yield rec

        added = write_records_to_sqlite(db_path, _records(), store_sgf=False)
        conn = sqlite3.connect(str(db_path))
        try:
            conn.executemany("INSERT OR REPLACE INTO files (source_key, mtime, size) VALUES (?, ?, ?)", done)
            conn.commit()
        finally:
            conn.close()
        if progress_cb:
            progress_cb(len(changed), len(changed))
    return len(on_disk), added, len(removed)


class JosekiDatasetCollection:
    """In-memory index over one or more `.db` dataset packs with sub-second pattern search."""

    def __init__(self, datasets_dir: Optional[Path] = None) -> None:
        self.datasets_dir = datasets_dir or default_datasets_dir()
        self.games: List[IndexedGame] = []
        self.games_by_id: Dict[str, IndexedGame] = {}
        self.loaded_db_paths: Set[str] = set()
        self._lock = threading.Lock()
        self.disabled_pack_ids: Set[str] = set()
        self._db_count_cache: Dict[Tuple[str, float], Tuple[int, str]] = {}
        self._load_selection_prefs()

    def _selection_prefs_path(self) -> Path:
        return self.datasets_dir / "pack_selection.json"

    # --- User folders: SGF files are discovered and read in place, never copied ---

    def _user_folders_path(self) -> Path:
        return self.datasets_dir / "user_folders.json"

    def list_user_folders(self) -> Dict[str, str]:
        """Return `{pack_id: absolute folder path}` for every registered user folder."""
        try:
            data = json.loads(self._user_folders_path().read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_user_folders(self, folders: Dict[str, str]) -> None:
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self._user_folders_path().write_text(json.dumps(folders, indent=2), encoding="utf-8")

    def add_user_folder(self, folder: Path) -> str:
        """Register `folder` (idempotent). Returns its pack id; call `reload_all()` to index and load it."""
        import hashlib

        resolved = str(Path(folder).expanduser().resolve())
        folders = self.list_user_folders()
        for pid, path in folders.items():
            if path == resolved:
                return pid
        pid = USER_FOLDER_ID_PREFIX + hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
        folders[pid] = resolved
        self._save_user_folders(folders)
        self.disabled_pack_ids.discard(pid)
        self._save_selection_prefs()
        return pid

    def remove_user_folder(self, pack_id: str) -> None:
        """Forget a user folder and delete its search index. The folder and its SGF files are not touched."""
        folders = self.list_user_folders()
        if pack_id not in folders:
            return
        del folders[pack_id]
        self._save_user_folders(folders)
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                Path(str(self.datasets_dir / f"{pack_id}.db") + suffix).unlink(missing_ok=True)
            except OSError:
                pass
        self.disabled_pack_ids.discard(pack_id)
        self._save_selection_prefs()

    def sync_user_folders(self, progress_cb: Optional[Callable[[str, int, int], None]] = None) -> None:
        """Re-discover SGF files in every enabled, reachable user folder (cheap when nothing changed)."""
        for pid, path in self.list_user_folders().items():
            if pid in self.disabled_pack_ids or not os.path.isdir(path):
                continue
            try:
                sync_folder_index(
                    Path(path),
                    self.datasets_dir / f"{pid}.db",
                    progress_cb=(lambda d, t, _n=Path(path).name: progress_cb(_n, d, t)) if progress_cb else None,
                )
            except Exception:
                continue

    def _load_selection_prefs(self) -> None:
        p = self._selection_prefs_path()
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            raw = data.get("disabled_pack_ids")
            if isinstance(raw, list):
                self.disabled_pack_ids = {str(x) for x in raw}
        except Exception:
            pass

    def _save_selection_prefs(self) -> None:
        try:
            self.datasets_dir.mkdir(parents=True, exist_ok=True)
            self._selection_prefs_path().write_text(
                json.dumps({"disabled_pack_ids": sorted(self.disabled_pack_ids)}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _inspect_db_file(self, db_path: Path) -> Tuple[int, str]:
        if not db_path.exists():
            return (0, "")
        try:
            resolved = str(db_path.resolve())
            mtime = db_path.stat().st_mtime
            cached = self._db_count_cache.get((resolved, mtime))
            if cached is not None:
                return cached
            conn = sqlite3.connect(resolved)
            try:
                cnt_row = conn.execute("SELECT COUNT(*) FROM games").fetchone()
                cnt = int(cnt_row[0]) if cnt_row else 0
                lbl = ""
                try:
                    m_row = conn.execute(
                        "SELECT value FROM meta WHERE key IN ('label', 'pack_label') ORDER BY key LIMIT 1"
                    ).fetchone()
                    if m_row and m_row[0]:
                        lbl = str(m_row[0])
                except sqlite3.Error:
                    pass
                res = (cnt, lbl)
                self._db_count_cache[(resolved, mtime)] = res
                return res
            finally:
                conn.close()
        except Exception:
            return (0, "")

    def list_pack_statuses(self) -> List[DatasetPackStatus]:
        """Return user folders first, then other locally imported packs, then built-in download packs."""
        seen_ids: Set[str] = set()
        out: List[DatasetPackStatus] = []

        for pid, path in self.list_user_folders().items():
            seen_ids.add(pid)
            db_p = self.datasets_dir / f"{pid}.db"
            cnt, _lbl = self._inspect_db_file(db_p)
            available = os.path.isdir(path)
            out.append(
                DatasetPackStatus(
                    pack_id=pid,
                    title=Path(path).name or path,
                    description=path,
                    db_path=db_p,
                    builtin_pack=None,
                    is_downloaded=True,
                    is_enabled=available and pid not in self.disabled_pack_ids,
                    game_count=cnt,
                    kind="folder",
                    folder_path=path,
                    is_available=available,
                )
            )
        imported: List[DatasetPackStatus] = []
        builtin: List[DatasetPackStatus] = []

        for bp in BUILTIN_DATASET_PACKS:
            seen_ids.add(bp.pack_id)
            db_p = self.datasets_dir / f"{bp.pack_id}.db"
            cnt, _lbl = self._inspect_db_file(db_p)
            downloaded = cnt > 0
            enabled = downloaded and (bp.pack_id not in self.disabled_pack_ids)
            builtin.append(
                DatasetPackStatus(
                    pack_id=bp.pack_id,
                    title=bp.title,
                    description=bp.description,
                    db_path=db_p,
                    builtin_pack=bp,
                    is_downloaded=downloaded,
                    is_enabled=enabled,
                    game_count=cnt,
                )
            )

        if self.datasets_dir.exists():
            for db_file in sorted(self.datasets_dir.glob("*.db")):
                pid = db_file.stem
                if pid in seen_ids:
                    continue
                cnt, lbl = self._inspect_db_file(db_file)
                if cnt <= 0:
                    continue
                enabled = pid not in self.disabled_pack_ids
                imported.append(
                    DatasetPackStatus(
                        pack_id=pid,
                        title=lbl or f"Imported Pack: {pid}",
                        description=f"Imported copy ({db_file.name})",
                        db_path=db_file,
                        builtin_pack=None,
                        is_downloaded=True,
                        is_enabled=enabled,
                        game_count=cnt,
                        kind="imported",
                    )
                )
        return [*out, *imported, *builtin]

    def set_pack_enabled(self, pack_id: str, enabled: bool) -> int:
        if enabled:
            self.disabled_pack_ids.discard(pack_id)
        else:
            self.disabled_pack_ids.add(pack_id)
        self._save_selection_prefs()
        return self.reload_all()

    def enable_only_pack(self, pack_id: str) -> int:
        all_ids = {st.pack_id for st in self.list_pack_statuses() if st.is_downloaded}
        self.disabled_pack_ids = {pid for pid in all_ids if pid != pack_id}
        self._save_selection_prefs()
        return self.reload_all()

    def enable_all_packs(self) -> int:
        self.disabled_pack_ids.clear()
        self._save_selection_prefs()
        return self.reload_all()

    def clear(self) -> None:
        with self._lock:
            self._clear_unlocked()

    def _clear_unlocked(self) -> None:
        self.games.clear()
        self.games_by_id.clear()
        self.loaded_db_paths.clear()

    def get_game_by_id(self, game_id: str) -> Optional[IndexedGame]:
        return self.games_by_id.get(game_id)

    def reload_all(self, sync_folders: bool = True) -> int:
        if sync_folders:
            self.sync_user_folders()
        with self._lock:
            self._clear_unlocked()
            if not self.datasets_dir.exists():
                return 0
            folders = self.list_user_folders()
            for db_file in sorted(self.datasets_dir.glob("*.db")):
                if db_file.stem in self.disabled_pack_ids:
                    continue
                if db_file.stem.startswith(USER_FOLDER_ID_PREFIX):
                    # A user folder's games are only used while the folder itself is still there.
                    if not os.path.isdir(folders.get(db_file.stem, "")):
                        continue
                self._load_db_unlocked(db_file)
            # Interleave loaded games across rank bands so large multi-pack datasets represent
            # DDK, SDK, Dan, and Pro evenly even when a broad pattern hits `max_results`.
            if len(self.games) > 1:
                buckets: Dict[str, List[IndexedGame]] = {
                    "pro": [],
                    "dan": [],
                    "sdk": [],
                    "ddk": [],
                    "unranked": [],
                }
                for g in self.games:
                    known = [r for r in (g.black_rank, g.white_rank) if r is not None]
                    avg_r = round(sum(known) / len(known)) if known else None
                    buckets.setdefault(rank_band_name(avg_r), []).append(g)
                interleaved: List[IndexedGame] = []
                max_b = max((len(v) for v in buckets.values()), default=0)
                band_order = ("pro", "dan", "sdk", "ddk", "unranked")
                for idx in range(max_b):
                    for bname in band_order:
                        blist = buckets[bname]
                        if idx < len(blist):
                            interleaved.append(blist[idx])
                for new_uid, g in enumerate(interleaved):
                    g.uid = new_uid
                self.games = interleaved
            return len(self.games)

    def load_db(self, db_path: Path) -> int:
        with self._lock:
            return self._load_db_unlocked(db_path)

    def _load_db_unlocked(self, db_path: Path) -> int:
        resolved = str(db_path.resolve())
        if resolved in self.loaded_db_paths or not db_path.exists():
            return 0
        conn = sqlite3.connect(resolved)
        try:
            cur = conn.execute(
                """SELECT id, source_key, black_name, white_name, black_rank, white_rank,
                          black_rank_str, white_rank_str, komi, rules, result, date_str,
                          event, handicap, num_turns, init_b, init_w, ever_b, ever_w,
                          turn_diffs, moves_raw
                   FROM games"""
            )
            added = 0
            base_uid = len(self.games)
            for row in cur:
                b_rank = None if row[4] == RANK_UNKNOWN_SENTINEL else row[4]
                w_rank = None if row[5] == RANK_UNKNOWN_SENTINEL else row[5]
                g_obj = IndexedGame(
                    uid=base_uid + added,
                    db_path=resolved,
                    db_row_id=row[0],
                    source_key=row[1],
                    black_name=row[2],
                    white_name=row[3],
                    black_rank=b_rank,
                    white_rank=w_rank,
                    black_rank_str=row[6],
                    white_rank_str=row[7],
                    komi=row[8],
                    rules=row[9],
                    result=row[10],
                    date_str=row[11],
                    event=row[12],
                    handicap=row[13],
                    num_turns=row[14],
                    init_b=_bb_bytes_to_int(row[15]),
                    init_w=_bb_bytes_to_int(row[16]),
                    ever_b=_bb_bytes_to_int(row[17]),
                    ever_w=_bb_bytes_to_int(row[18]),
                    turn_diffs=row[19],
                    moves_raw=row[20],
                )
                self.games.append(g_obj)
                self.games_by_id[g_obj.stable_id] = g_obj
                added += 1
            self.loaded_db_paths.add(resolved)
            return added
        except sqlite3.Error:
            return 0
        finally:
            conn.close()

    def rank_band_counts(self) -> Dict[str, int]:
        """Count loaded games by primary player rank band (ddk, sdk, dan, pro, unranked)."""
        counts = {"ddk": 0, "sdk": 0, "dan": 0, "pro": 0, "unranked": 0}
        for g in self.games:
            # Classify game by average of known ranks, or whichever player rank is known
            known = [r for r in (g.black_rank, g.white_rank) if r is not None]
            avg_rank = round(sum(known) / len(known)) if known else None
            counts[rank_band_name(avg_rank)] += 1
        return counts

    def load_raw_sgf(self, game: IndexedGame) -> Optional[str]:
        conn = sqlite3.connect(game.db_path)
        try:
            row = conn.execute("SELECT sgf_zlib FROM games WHERE id = ?", (game.db_row_id,)).fetchone()
            if not row or not row[0]:
                return None
            return zlib.decompress(row[0]).decode("utf-8", errors="replace")
        finally:
            conn.close()

    def build_mapped_preview(self, span: MatchSpan) -> MappedGamePreview:
        raw_states = span.game.reconstruct_board_states()
        raw_moves = span.game.decode_moves()
        tf = span.transform
        states_user = [tf.map_game_bitboards_to_user(gb, gw) for gb, gw in raw_states]
        moves_user = [(tf.map_game_color_to_user(p), tf.map_game_coord_to_user(c)) for p, c in raw_moves]
        return MappedGamePreview(span=span, board_states_user=states_user, moves_user=moves_user)

    def search_pattern(
        self,
        mask_bb: int,
        user_black_bb: int,
        user_white_bb: int,
        rank_filter: Optional[RankFilter] = None,
        include_color_swap: bool = True,
        exclude_handicap: bool = True,
        max_results: int = 25000,
        progress_cb: Optional[Callable[[float], bool]] = None,
        games_subset: Optional[Sequence[IndexedGame]] = None,
        scanned_ids_out: Optional[List[str]] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
    ) -> Tuple[List[MatchSpan], SearchStats]:
        """Find all games and maximal turn spans `[t_start, t_end]` matching `(mask_bb, user_black_bb, user_white_bb)`."""
        t0 = time.perf_counter()
        games_snap = list(games_subset) if games_subset is not None else list(self.games)
        n_total = len(games_snap)
        if mask_bb == 0 or n_total == 0:
            return [], SearchStats(len(self.games), 0, 0, 0, 0, 0, 0.0)

        rf = rank_filter or RankFilter()
        queries: Sequence[CompiledSymmetryQuery] = compile_pattern_queries(
            mask_bb=mask_bb,
            user_black_bb=user_black_bb,
            user_white_bb=user_white_bb,
            include_color_swap=include_color_swap,
        )

        spans: List[MatchSpan] = []
        rank_eligible = 0
        candidates_scanned = 0
        matched_game_uids: Set[int] = set()
        total_matching_turns = 0
        local_bit = BIT

        for g_idx, game in enumerate(games_snap):
            if (g_idx & 0x1FF) == 0 and g_idx > 0:
                # Yield the GIL briefly every 512 games so Kivy's main thread stays at 60 FPS with zero beachball
                time.sleep(0.001)
                if progress_cb is not None and not progress_cb(g_idx / n_total):
                    break

            if exclude_handicap and game.is_handicap_or_setup:
                continue
            if not rf.matches(game.black_rank, game.white_rank):
                continue
            if year_min is not None or year_max is not None:
                # A year filter is exact: games with no usable date are left out.
                gy = game.year
                if gy is None or (year_min is not None and gy < year_min) or (year_max is not None and gy > year_max):
                    continue
            rank_eligible += 1
            if scanned_ids_out is not None:
                scanned_ids_out.append(game.stable_id)

            # Fast bitboard superset pre-filter: eliminate games that never placed stones at q_black / q_white
            eb, ew = game.ever_b, game.ever_w
            viable = [q for q in queries if (eb & q.q_black) == q.q_black and (ew & q.q_white) == q.q_white]
            if not viable:
                continue

            candidates_scanned += 1
            union_mask = 0
            for q in viable:
                union_mask |= q.q_mask

            active_starts: List[Optional[int]] = [None] * len(viable)
            raw_spans: List[Tuple[CompiledSymmetryQuery, int, int]] = []

            b, w = game.init_b, game.init_w
            for qi, q in enumerate(viable):
                if (b & q.q_mask) == q.q_black and (w & q.q_mask) == q.q_white:
                    active_starts[qi] = 0

            diffs = array("H")
            diffs.frombytes(game.turn_diffs)
            pos = 0
            dlen = len(diffs)
            turn = 0

            while pos < dlen:
                code = diffs[pos]
                pos += 1
                if code < NUM_POINTS:
                    chg = local_bit[code]
                    b ^= chg
                elif code < 2 * NUM_POINTS:
                    chg = local_bit[code - NUM_POINTS]
                    w ^= chg
                elif code == PASS_DIFF_CODE:
                    chg = 0
                else:
                    chg = 0
                    cnt = code - COMPLEX_DIFF_BASE
                    end = pos + cnt
                    while pos < end:
                        op = diffs[pos]
                        pos += 1
                        if op < NUM_POINTS:
                            bit_op = local_bit[op]
                            b ^= bit_op
                            chg |= bit_op
                        else:
                            bit_op = local_bit[op - NUM_POINTS]
                            w ^= bit_op
                            chg |= bit_op
                turn += 1

                # Skip symmetry checks on the ~93% of moves that did not touch `union_mask`!
                if not (chg & union_mask):
                    continue

                for qi, q in enumerate(viable):
                    matched_now = (b & q.q_mask) == q.q_black and (w & q.q_mask) == q.q_white
                    st = active_starts[qi]
                    if matched_now:
                        if st is None:
                            active_starts[qi] = turn
                    elif st is not None:
                        raw_spans.append((q, st, turn - 1))
                        active_starts[qi] = None

            for qi, q in enumerate(viable):
                st = active_starts[qi]
                if st is not None:
                    raw_spans.append((q, st, turn))

            if raw_spans:
                matched_game_uids.add(game.uid)
                moves_decoded = game.decode_moves()
                for q, st, en in raw_spans:
                    total_matching_turns += en - st + 1
                    next_mv: Optional[Tuple[str, Optional[Coord]]] = None
                    if en < game.num_turns:
                        gp, gc = moves_decoded[en]  # move at turn `en + 1`
                        next_mv = (q.transform.map_game_color_to_user(gp), q.transform.map_game_coord_to_user(gc))
                    spans.append(
                        MatchSpan(
                            game=game,
                            transform=q.transform,
                            start_turn=st,
                            end_turn=en,
                            next_local_move=next_mv,
                        )
                    )
                if len(spans) >= max_results:
                    spans = spans[:max_results]
                    break

        # Always list human-vs-human games ahead of suspected bot games
        spans.sort(key=lambda sp: 1 if sp.game.has_bot_player else 0)

        elapsed = time.perf_counter() - t0
        stats = SearchStats(
            total_games_loaded=len(self.games),
            rank_eligible_games=rank_eligible,
            candidate_games_scanned=candidates_scanned,
            matched_games=len(matched_game_uids),
            matched_spans=len(spans),
            total_matching_turns=total_matching_turns,
            elapsed_sec=elapsed,
        )
        return spans, stats


# --- Built-in Human Dataset Pack Downloader ---


@dataclass(frozen=True)
class BuiltinDatasetPack:
    pack_id: str
    title: str
    description: str
    kind: str  # "archive", "stream_tar", or "ogs_ladder"
    url: str
    default_pro: bool = False
    target_games: int = 0
    band_quotas: Optional[Tuple[Tuple[str, int], ...]] = None
    max_per_player: int = 0


BUILTIN_DATASET_PACKS: Tuple[BuiltinDatasetPack, ...] = (
    BuiltinDatasetPack(
        pack_id="ogs_hf_all_ranks",
        title="OGS Massive All-Ranks Pack (25k-5d, ~34,500 games)",
        description="Large stratified human-vs-human 19x19 collection: ~16k DDK, ~16k SDK, and ~2.5k Low-Dan games.",
        kind="stream_tar",
        url="https://huggingface.co/datasets/maverickrzw/OGS_2021_gogame_collection/resolve/main/sgfs-by-username.tar.gz",
        default_pro=False,
        target_games=34500,
        band_quotas=(("ddk", 16000), ("sdk", 16000), ("dan", 2500)),
        max_per_player=25,
    ),
    BuiltinDatasetPack(
        pack_id="kgs_dan_4d",
        title="KGS Human Dan Pack (4d-9d, ~8,250+ games, 3.3 MB)",
        description="Top amateur human 19x19 games from the KGS archive (u-go.net).",
        kind="archive",
        url="https://dl.u-go.net/gamerecords-4d/KGS4d-2019_04-19-8254-.tar.gz",
        default_pro=False,
    ),
    BuiltinDatasetPack(
        pack_id="cwi_pro_20k",
        title="CWI Pro Tournament Collection (1p-9p, ~20,000 games)",
        description="20,000 professional 19x19 tournament games streamed from the CWI Go archive.",
        kind="stream_tar",
        url="https://homepages.cwi.nl/~aeb/go/games/games.tgz",
        default_pro=True,
        target_games=20000,
    ),
    BuiltinDatasetPack(
        pack_id="cwi_pro_full",
        title="CWI Full Pro Database (1p-9p, 80,000+ games, 47 MB)",
        description="Complete public-domain professional Go database from CWI.",
        kind="archive",
        url="https://homepages.cwi.nl/~aeb/go/games/games.tgz",
        default_pro=True,
    ),
)


def _download_archive_pack(
    pack: BuiltinDatasetPack,
    db_path: Path,
    status_cb: Optional[Callable[[str, float], None]] = None,
) -> int:
    http = urllib3.PoolManager(headers={"User-Agent": "KaTrain-DeepJosekiTeacher/1.0"})
    suffix = ".tar.gz" if pack.url.endswith((".tar.gz", ".tgz")) else ".zip"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if status_cb:
            status_cb(f"Downloading {pack.title}...", 0.05)
        with http.request(
            "GET", pack.url, preload_content=False, timeout=urllib3.Timeout(connect=15.0, read=60.0)
        ) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status} downloading {pack.url}")
            total_bytes = int(r.headers.get("Content-Length") or 0)
            read_bytes = 0
            with open(tmp_path, "wb") as out_f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    read_bytes += len(chunk)
                    if status_cb and total_bytes > 0:
                        frac = 0.05 + 0.55 * min(1.0, read_bytes / total_bytes)
                        status_cb(f"Downloading {pack.title}...", frac)

        if status_cb:
            status_cb("Indexing 19x19 games into fast bitboard cache...", 0.65)

        def _prog(seen: int, parsed: int) -> None:
            if status_cb:
                status_cb(f"Indexed {parsed:,} games ({seen:,} files scanned)...", 0.80)

        parsed, inserted = import_sgf_source_to_db(
            tmp_path,
            db_path,
            default_pro=pack.default_pro,
            pack_label=pack.title,
            progress_cb=_prog,
        )
        if status_cb:
            status_cb(f"Ready: {parsed:,} games indexed ({inserted:,} new).", 1.0)
        return inserted
    finally:
        tmp_path.unlink(missing_ok=True)


def _download_ogs_stratified_pack(
    pack: BuiltinDatasetPack,
    db_path: Path,
    status_cb: Optional[Callable[[str, float], None]] = None,
) -> int:
    """Fetch a balanced sample of human-vs-human 19x19 OGS games spanning DDK, SDK, and Low Dan."""
    http = urllib3.PoolManager(
        maxsize=12,
        headers={
            "Accept": "application/json",
            "User-Agent": "KaTrain-DeepJosekiTeacher/1.0",
        },
    )

    def _get_json(url: str) -> dict:
        resp = http.request("GET", url, timeout=urllib3.Timeout(connect=10.0, read=20.0))
        if resp.status != 200:
            raise RuntimeError(f"OGS HTTP {resp.status} for {url}")
        return json.loads(resp.data.decode("utf-8"))

    if status_cb:
        status_cb("Sampling OGS 19x19 ladder across DDK, SDK, and Dan ranks...", 0.05)

    first = _get_json(f"{pack.url}?page=1&page_size=100")
    total_entries = int(first.get("count") or 3000)
    total_pages = max(1, (total_entries + 99) // 100)

    # Sample pages across the entire ladder from top (Dan) -> middle (SDK) -> bottom (DDK)
    sample_pages = sorted({max(1, min(total_pages, round(1 + (total_pages - 1) * i / 24))) for i in range(25)})

    player_candidates: Dict[str, List[int]] = {"ddk": [], "sdk": [], "dan": []}
    for pi, page in enumerate(sample_pages):
        try:
            pdata = first if page == 1 else _get_json(f"{pack.url}?page={page}&page_size=100")
        except Exception:
            continue
        for entry in pdata.get("results", []):
            pl = entry.get("player") or {}
            ui_cls = (pl.get("ui_class") or "").lower()
            if "bot" in ui_cls or pl.get("professional"):
                continue
            pid = pl.get("id")
            rv = ogs_ranking_to_rank_val(pl.get("ranking"), False)
            band = rank_band_name(rv)
            if pid and band in player_candidates and len(player_candidates[band]) < 120:
                player_candidates[band].append(int(pid))
        if status_cb:
            status_cb(
                f"Sampled ladder page {pi + 1}/{len(sample_pages)}...", 0.05 + 0.15 * (pi + 1) / len(sample_pages)
            )

    # Collect completed human-vs-human 19x19 game IDs balanced across DDK, SDK, and Dan
    per_band_quota = max(40, pack.target_games // 3)
    game_meta: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    band_counts = {"ddk": 0, "sdk": 0, "dan": 0}

    for band in ("ddk", "sdk", "dan"):
        for pid in player_candidates[band]:
            if band_counts[band] >= per_band_quota:
                break
            gurl = (
                f"https://online-go.com/api/v1/players/{pid}/games/"
                "?page_size=25&width=19&height=19&ended__isnull=false&annulled=false"
            )
            try:
                gdata = _get_json(gurl)
            except Exception:
                continue
            for g in gdata.get("results", []):
                gid = g.get("id")
                if not gid or gid in game_meta or g.get("rengo") or int(g.get("handicap") or 0) > 4:
                    continue
                pb = (g.get("players") or {}).get("black") or {}
                pw = (g.get("players") or {}).get("white") or {}
                if "bot" in (pb.get("ui_class") or "").lower() or "bot" in (pw.get("ui_class") or "").lower():
                    continue
                br = ogs_ranking_to_rank_val(pb.get("ranking"), bool(pb.get("professional")))
                wr = ogs_ranking_to_rank_val(pw.get("ranking"), bool(pw.get("professional")))
                game_meta[int(gid)] = (br, wr)
                band_counts[band] += 1
                if band_counts[band] >= per_band_quota:
                    break

    game_items = list(game_meta.items())
    if not game_items:
        raise RuntimeError("No eligible human 19x19 games returned by OGS API")

    def _fetch_one_sgf(item: Tuple[int, Tuple[Optional[int], Optional[int]]]) -> Optional[ParsedGameRecord]:
        gid, (fallback_br, fallback_wr) = item
        resp = http.request(
            "GET",
            f"https://online-go.com/api/v1/games/{gid}/sgf",
            headers={"Accept": "application/x-go-sgf, text/plain, */*"},
            timeout=urllib3.Timeout(connect=10.0, read=20.0),
        )
        if resp.status != 200 or not resp.data.lstrip().startswith(b"(;"):
            return None
        rec = parse_sgf_mainline_fast(resp.data, source_key=f"ogs:{gid}", default_pro=False, min_moves=30)
        if rec is None:
            return None
        if rec.black_rank is None and fallback_br is not None:
            rec.black_rank = fallback_br
            rec.black_rank_str = format_rank_val(fallback_br)
        if rec.white_rank is None and fallback_wr is not None:
            rec.white_rank = fallback_wr
            rec.white_rank_str = format_rank_val(fallback_wr)
        return rec

    records: List[ParsedGameRecord] = []
    done_cnt = 0
    total_to_fetch = len(game_items)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_one_sgf, it) for it in game_items]
        for fut in as_completed(futs):
            done_cnt += 1
            try:
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
            except Exception:
                pass
            if status_cb and (done_cnt % 10 == 0 or done_cnt == total_to_fetch):
                frac = 0.20 + 0.72 * (done_cnt / total_to_fetch)
                status_cb("Downloading OGS human games...", frac)

    inserted = write_records_to_sqlite(db_path, records, pack_label=pack.title)
    if status_cb:
        status_cb(
            f"Ready: {len(records)} OGS games indexed (DDK/SDK/Dan) — {inserted} new.",
            1.0,
        )
    return inserted


def _download_streaming_tar_pack(
    pack: BuiltinDatasetPack,
    db_path: Path,
    status_cb: Optional[Callable[[str, float], None]] = None,
) -> int:
    """Stream `.sgf` entries directly from a remote `.tar.gz` / `.tgz` with optional rank-band quotas."""
    http = urllib3.PoolManager(headers={"User-Agent": "KaTrain-DeepJosekiTeacher/1.0"})
    quotas: Optional[Dict[str, int]] = dict(pack.band_quotas) if pack.band_quotas else None
    band_counts: Dict[str, int] = {k: 0 for k in quotas} if quotas else {}
    target_total = sum(quotas.values()) if quotas else max(1000, pack.target_games)
    player_counts: Dict[str, int] = {}

    if status_cb:
        status_cb(f"Streaming {pack.title}...", 0.03)

    resp = http.request(
        "GET",
        pack.url,
        preload_content=False,
        redirect=True,
        timeout=urllib3.Timeout(connect=15.0, read=60.0),
    )
    if resp.status != 200:
        resp.release_conn()
        raise RuntimeError(f"HTTP {resp.status} streaming {pack.url}")

    batch: List[ParsedGameRecord] = []
    accepted = 0
    inserted_total = 0

    try:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".sgf") or "other_sizes" in member.name:
                    continue
                # Fast folder-level skip if `sgfs-by-username/<username>/...` already hit `max_per_player`
                parts = member.name.split("/")
                folder_user = parts[1] if len(parts) >= 3 else ""
                if pack.max_per_player > 0 and folder_user and player_counts.get(folder_user, 0) >= pack.max_per_player:
                    continue

                f = tf.extractfile(member)
                if f is None:
                    continue
                raw = f.read()
                rec = parse_sgf_mainline_fast(
                    raw,
                    source_key=f"{pack.pack_id}:{member.name}",
                    default_pro=pack.default_pro,
                    min_moves=30,
                )
                if rec is None or rec.handicap > 0:
                    continue
                if is_likely_bot_name(rec.black_name) or is_likely_bot_name(rec.white_name):
                    continue

                known_r = [r for r in (rec.black_rank, rec.white_rank) if r is not None]
                if not known_r:
                    continue
                avg_r = round(sum(known_r) / len(known_r))
                band = rank_band_name(avg_r)

                if quotas is not None:
                    if band not in quotas or band_counts[band] >= quotas[band]:
                        continue

                if pack.max_per_player > 0:
                    if folder_user:
                        player_counts[folder_user] = player_counts.get(folder_user, 0) + 1
                    else:
                        if (
                            player_counts.get(rec.black_name, 0) >= pack.max_per_player
                            and player_counts.get(rec.white_name, 0) >= pack.max_per_player
                        ):
                            continue
                        player_counts[rec.black_name] = player_counts.get(rec.black_name, 0) + 1
                        player_counts[rec.white_name] = player_counts.get(rec.white_name, 0) + 1

                if quotas is not None:
                    band_counts[band] += 1
                accepted += 1
                batch.append(rec)

                if len(batch) >= 2500:
                    inserted_total += write_records_to_sqlite(db_path, batch, pack_label=pack.title)
                    batch.clear()
                    if status_cb:
                        frac = min(0.96, 0.05 + 0.90 * (accepted / max(1, target_total)))
                        status_cb(f"Streaming & indexing {pack.title}...", frac)

                if quotas is not None:
                    if all(band_counts[k] >= quotas[k] for k in quotas):
                        break
                elif accepted >= target_total:
                    break
    finally:
        resp.release_conn()

    if batch:
        inserted_total += write_records_to_sqlite(db_path, batch, pack_label=pack.title)
        batch.clear()

    if status_cb:
        status_cb(f"Ready: {accepted:,} games indexed ({inserted_total:,} new).", 1.0)
    return inserted_total


def download_builtin_pack(
    pack: BuiltinDatasetPack,
    datasets_dir: Optional[Path] = None,
    status_cb: Optional[Callable[[str, float], None]] = None,
) -> Path:
    target_dir = datasets_dir or default_datasets_dir()
    db_path = target_dir / f"{pack.pack_id}.db"
    if pack.kind == "archive":
        _download_archive_pack(pack, db_path, status_cb=status_cb)
    elif pack.kind == "stream_tar":
        _download_streaming_tar_pack(pack, db_path, status_cb=status_cb)
    elif pack.kind == "ogs_ladder":
        _download_ogs_stratified_pack(pack, db_path, status_cb=status_cb)
    else:
        raise ValueError(f"Unknown dataset pack kind: {pack.kind}")
    return db_path
