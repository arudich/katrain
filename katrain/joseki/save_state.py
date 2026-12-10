"""Persistent Save States (`.jstate`) for Deep Joseki Teacher.

Architecture:
- **One Filter Pattern per Save State**: Each `.jstate` file is anchored to a single board
  pattern + highlight mask `(user_black_bb, user_white_bb, mask_bb, region_ops)`.
- **Umbrella Storage Across All Operations**: Changing `Sort By`, rank bounds, `MaxLoss<=`,
  `Out>=`, `MaxG`, `1st: White/Black`, `BFS` depth, or exploring any number of variations
  all stream continuously into the same `.jstate` SQLite WAL database.
- **Only What Is Expensive Is Stored**:
  - KataGo evaluations and hover lines are saved; each starting board is stored once and
    referenced by id (~80 bytes per evaluation on disk).
  - Pattern matches are NOT saved: rescanning ~75k games takes about 3 seconds and is
    deterministic, so loading a save simply re-runs the search against whichever game packs
    are active (missing packs and newly downloaded packs need no special handling).
- **Zero Foreground Bottleneck**:
  - Foreground callbacks perform an `O(1)` dict write (`<0.2 µs`) with zero serialization
    or disk I/O on UI / KataGo threads.
  - A background daemon thread coalesces dirty deltas into a single batched SQLite WAL
    transaction at most once every `flush_interval_sec` (default `2.5s`), storing sparse
    policy & captureless board deltas.
"""

from __future__ import annotations

import json
import re
import sqlite3
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from katrain.joseki.explorer import BoardKey, JosekiEvalCache, NodeEvalCacheEntry, SeqKey, SeqStep
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    NUM_POINTS,
    Coord,
    RegionOp,
    bb_to_coords,
    coord_to_gtp,
)

SAVE_SCHEMA_VERSION = 2
SAVE_EXTENSION = ".jstate"
_BB_BYTE_LEN = 46  # 46 * 8 = 368 bits >= 361 board points
_SPARSE_POLICY_MIN = 0.0014
_SPARSE_POLICY_MAX_ITEMS = 48

_FLAG_HAS_ROOT_MOVES = 1 << 0
_FLAG_HAS_CAPTURES = 1 << 1
_FLAG_HAS_POLICY = 1 << 2


def default_saves_dir() -> Path:
    return Path.home() / ".katrain" / "joseki_saves"


def _slugify_filename(title: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", title.strip()).strip("_.")
    return (cleaned[:64] or "joseki_filter").lower()


@dataclass(frozen=True)
class PatternSpec:
    """Immutable pattern & highlight-region identity of a Save State."""

    user_black_bb: int
    user_white_bb: int
    mask_bb: int
    region_ops: Tuple[RegionOp, ...] = ()

    @property
    def key(self) -> Tuple[int, int, int]:
        return (
            int(self.user_black_bb) & FULL_BOARD_MASK,
            int(self.user_white_bb) & FULL_BOARD_MASK,
            int(self.mask_bb) & FULL_BOARD_MASK,
        )

    def matches(self, user_black_bb: int, user_white_bb: int, mask_bb: int) -> bool:
        return self.key == (
            int(user_black_bb) & FULL_BOARD_MASK,
            int(user_white_bb) & FULL_BOARD_MASK,
            int(mask_bb) & FULL_BOARD_MASK,
        )

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "user_black_bb": hex(int(self.user_black_bb) & FULL_BOARD_MASK),
            "user_white_bb": hex(int(self.user_white_bb) & FULL_BOARD_MASK),
            "mask_bb": hex(int(self.mask_bb) & FULL_BOARD_MASK),
            "region_ops": [
                [op.rect[0], op.rect[1], op.rect[2], op.rect[3], bool(op.subtract)] for op in self.region_ops
            ],
        }

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> PatternSpec:
        ub = int(str(data.get("user_black_bb", "0")), 0) & FULL_BOARD_MASK
        uw = int(str(data.get("user_white_bb", "0")), 0) & FULL_BOARD_MASK
        mb = int(str(data.get("mask_bb", "0")), 0) & FULL_BOARD_MASK
        ops: List[RegionOp] = []
        for raw_op in data.get("region_ops") or []:
            if isinstance(raw_op, list) and len(raw_op) >= 5:
                ops.append(
                    RegionOp(
                        rect=(int(raw_op[0]), int(raw_op[1]), int(raw_op[2]), int(raw_op[3])),
                        subtract=bool(raw_op[4]),
                    )
                )
        return cls(user_black_bb=ub, user_white_bb=uw, mask_bb=mb, region_ops=tuple(ops))


def suggest_save_title(pattern: PatternSpec) -> str:
    parts: List[str] = []
    b_coords = [coord_to_gtp(c) for c in bb_to_coords(pattern.user_black_bb)]
    w_coords = [coord_to_gtp(c) for c in bb_to_coords(pattern.user_white_bb)]
    if b_coords:
        parts.append("B " + " ".join(b_coords[:3]) + ("+" if len(b_coords) > 3 else ""))
    if w_coords:
        parts.append("W " + " ".join(w_coords[:3]) + ("+" if len(w_coords) > 3 else ""))
    if not parts:
        parts.append("Empty Region")
    if pattern.region_ops:
        r0 = pattern.region_ops[0].rect
        c1 = coord_to_gtp((min(r0[0], r0[1]), min(r0[2], r0[3])))
        c2 = coord_to_gtp((max(r0[0], r0[1]), max(r0[2], r0[3])))
        extra = f"+{len(pattern.region_ops) - 1}" if len(pattern.region_ops) > 1 else ""
        parts.append(f"[{c1}:{c2}{extra}]")
    return " ".join(parts)


# --- Compact Binary Codecs for `(BoardKey, SeqKey, NodeEvalCacheEntry)` ---


def _int_to_bb_bytes(val: int) -> bytes:
    return (int(val) & FULL_BOARD_MASK).to_bytes(_BB_BYTE_LEN, "little")


def _bb_bytes_to_int(raw: bytes) -> int:
    return int.from_bytes(raw, "little") & FULL_BOARD_MASK


def encode_board_key(bkey: BoardKey) -> bytes:
    base_b, base_w, init_p, komi_x2, rules_s = bkey
    p_byte = 1 if init_p == "W" else 0
    r_bytes = str(rules_s).encode("utf-8")[:64]
    return (
        _int_to_bb_bytes(base_b)
        + _int_to_bb_bytes(base_w)
        + struct.pack("<bhB", p_byte, max(-32000, min(32000, int(komi_x2))), len(r_bytes))
        + r_bytes
    )


def decode_board_key(blob: bytes) -> BoardKey:
    min_len = _BB_BYTE_LEN * 2 + 4
    if len(blob) < min_len:
        raise ValueError("Truncated BoardKey blob")
    base_b = _bb_bytes_to_int(blob[:_BB_BYTE_LEN])
    base_w = _bb_bytes_to_int(blob[_BB_BYTE_LEN : _BB_BYTE_LEN * 2])
    p_byte, komi_x2, r_len = struct.unpack_from("<bhB", blob, _BB_BYTE_LEN * 2)
    rules_s = blob[min_len : min_len + r_len].decode("utf-8", errors="replace")
    return (base_b, base_w, "W" if p_byte == 1 else "B", int(komi_x2), rules_s)


def _coord_to_u16(c: Coord) -> int:
    return int(c[1]) * BOARD_SIZE + int(c[0])


def _u16_to_coord(idx: int) -> Coord:
    return (idx % BOARD_SIZE, idx // BOARD_SIZE)


def encode_seq_key(seq: SeqKey) -> bytes:
    if not seq:
        return b""
    codes = [((1 << 9) if pl == "W" else 0) | _coord_to_u16(c) for pl, c in seq]
    return struct.pack(f"<{len(codes)}H", *codes)


def decode_seq_key(blob: bytes) -> SeqKey:
    if not blob:
        return ()
    if len(blob) & 1:
        raise ValueError("Invalid SeqKey length")
    n = len(blob) // 2
    codes = struct.unpack(f"<{n}H", blob)
    out: List[SeqStep] = []
    for code in codes:
        pl = "W" if (code & (1 << 9)) else "B"
        idx = code & 0x1FF
        if idx >= NUM_POINTS:
            raise ValueError("Out-of-bounds coord in SeqKey")
        out.append((pl, _u16_to_coord(idx)))
    return tuple(out)


def encode_coord_tuple(coords: Sequence[Coord], cap: int = 32) -> bytes:
    sub = coords[:cap]
    if not sub:
        return b""
    return struct.pack(f"<{len(sub)}H", *[_coord_to_u16(c) for c in sub])


def decode_coord_tuple(blob: bytes) -> Tuple[Coord, ...]:
    if not blob:
        return ()
    n = len(blob) // 2
    return tuple(_u16_to_coord(idx) for idx in struct.unpack(f"<{n}H", blob[: n * 2]) if idx < NUM_POINTS)


def _plain_or_bits_board(base_b: int, base_w: int, seq: SeqKey) -> Tuple[int, int]:
    """Fast `O(|seq|)` captureless board state (`base` ORed with played stones)."""
    b = base_b
    w = base_w
    for pl, (x, y) in seq:
        bit = BIT[y * BOARD_SIZE + x]
        if pl == "W":
            w |= bit
        else:
            b |= bit
    return (b, w)


def encode_eval_entry(bkey: BoardKey, seq: SeqKey, ent: NodeEvalCacheEntry) -> bytes:
    """Compactly encode `NodeEvalCacheEntry` (~15x smaller via sparse policy & captureless bitboards)."""
    plain_b, plain_w = _plain_or_bits_board(bkey[0], bkey[1], seq)
    has_captures = (ent.board_b != plain_b) or (ent.board_w != plain_w)

    sparse_pol: List[Tuple[int, float]] = []
    if ent.policy_arr is not None and len(ent.policy_arr) >= NUM_POINTS:
        above = [(i, float(p)) for i, p in enumerate(ent.policy_arr[:NUM_POINTS]) if float(p) >= _SPARSE_POLICY_MIN]
        above.sort(key=lambda item: -item[1])
        sparse_pol = above[:_SPARSE_POLICY_MAX_ITEMS]

    flags = 0
    if ent.has_root_moves:
        flags |= _FLAG_HAS_ROOT_MOVES
    if has_captures:
        flags |= _FLAG_HAS_CAPTURES
    if ent.policy_arr is not None:
        flags |= _FLAG_HAS_POLICY

    mcts_sub = ent.mcts_coords[:20]
    c_scores = list(ent.child_move_scores.items())[:20]
    bpv_sub = ent.best_pv[:24]
    cpvs_sub = [(c, pv[:16]) for c, pv in list(ent.child_pvs.items())[:12] if pv]

    buf = bytearray()
    buf.extend(
        struct.pack(
            "<ffHBBBBBB",
            float(ent.score_lead_black),
            float(ent.cumulative_loss),
            min(65535, max(0, int(ent.visits_run))),
            flags,
            len(mcts_sub),
            len(c_scores),
            len(bpv_sub),
            len(cpvs_sub),
            len(sparse_pol),
        )
    )
    if has_captures:
        buf.extend(_int_to_bb_bytes(ent.board_b))
        buf.extend(_int_to_bb_bytes(ent.board_w))
    if mcts_sub:
        buf.extend(struct.pack(f"<{len(mcts_sub)}H", *[_coord_to_u16(c) for c in mcts_sub]))
    for c, sc in c_scores:
        buf.extend(struct.pack("<Hf", _coord_to_u16(c), float(sc)))
    if bpv_sub:
        buf.extend(struct.pack(f"<{len(bpv_sub)}H", *[_coord_to_u16(c) for c in bpv_sub]))
    for c, pv in cpvs_sub:
        buf.extend(struct.pack("<HB", _coord_to_u16(c), len(pv)))
        buf.extend(struct.pack(f"<{len(pv)}H", *[_coord_to_u16(pc) for pc in pv]))
    for pol_idx, pol_val in sparse_pol:
        buf.extend(struct.pack("<Hf", int(pol_idx), float(pol_val)))

    return zlib.compress(bytes(buf), level=1)


def decode_eval_entry(bkey: BoardKey, seq: SeqKey, payload: bytes) -> NodeEvalCacheEntry:
    raw = zlib.decompress(payload)
    offset = 0
    hdr_fmt = "<ffHBBBBBB"
    hdr_sz = struct.calcsize(hdr_fmt)
    (
        score_b,
        cum_loss,
        vis_run,
        flags,
        n_mcts,
        n_cscores,
        n_bpv,
        n_cpvs,
        n_spol,
    ) = struct.unpack_from(hdr_fmt, raw, offset)
    offset += hdr_sz

    if flags & _FLAG_HAS_CAPTURES:
        board_b = _bb_bytes_to_int(raw[offset : offset + _BB_BYTE_LEN])
        offset += _BB_BYTE_LEN
        board_w = _bb_bytes_to_int(raw[offset : offset + _BB_BYTE_LEN])
        offset += _BB_BYTE_LEN
    else:
        board_b, board_w = _plain_or_bits_board(bkey[0], bkey[1], seq)

    mcts_coords: Tuple[Coord, ...] = ()
    if n_mcts:
        idxs = struct.unpack_from(f"<{n_mcts}H", raw, offset)
        offset += 2 * n_mcts
        mcts_coords = tuple(_u16_to_coord(i) for i in idxs if i < NUM_POINTS)

    child_scores: Dict[Coord, float] = {}
    for _ in range(n_cscores):
        c_idx, sc = struct.unpack_from("<Hf", raw, offset)
        offset += 6
        if c_idx < NUM_POINTS:
            child_scores[_u16_to_coord(c_idx)] = float(sc)

    best_pv: Tuple[Coord, ...] = ()
    if n_bpv:
        idxs = struct.unpack_from(f"<{n_bpv}H", raw, offset)
        offset += 2 * n_bpv
        best_pv = tuple(_u16_to_coord(i) for i in idxs if i < NUM_POINTS)

    child_pvs: Dict[Coord, Tuple[Coord, ...]] = {}
    for _ in range(n_cpvs):
        c_idx, pv_len = struct.unpack_from("<HB", raw, offset)
        offset += 3
        pv_idxs = struct.unpack_from(f"<{pv_len}H", raw, offset)
        offset += 2 * pv_len
        if c_idx < NUM_POINTS:
            child_pvs[_u16_to_coord(c_idx)] = tuple(_u16_to_coord(i) for i in pv_idxs if i < NUM_POINTS)

    policy_arr: Optional[Tuple[float, ...]] = None
    if flags & _FLAG_HAS_POLICY:
        arr = [0.0] * NUM_POINTS
        for _ in range(n_spol):
            p_idx, p_val = struct.unpack_from("<Hf", raw, offset)
            offset += 6
            if 0 <= p_idx < NUM_POINTS:
                arr[p_idx] = float(p_val)
        policy_arr = tuple(arr)

    return NodeEvalCacheEntry(
        score_lead_black=float(score_b),
        cumulative_loss=float(cum_loss),
        board_b=board_b,
        board_w=board_w,
        child_move_scores=child_scores,
        mcts_coords=mcts_coords,
        best_pv=best_pv,
        child_pvs=child_pvs,
        policy_arr=policy_arr,
        has_root_moves=bool(flags & _FLAG_HAS_ROOT_MOVES),
        visits_run=int(vis_run),
    )


# --- Summary Records & Schema ---


class SaveFormatError(ValueError):
    """Raised for `.jstate` files written by a different (older or newer) save format."""


@dataclass(frozen=True)
class SaveStateSummary:
    path: Path
    title: str
    pattern: PatternSpec
    pattern_desc: str
    eval_node_count: int
    updated_at: float
    corrupt_error: str = ""
    size_bytes: int = 0  # on disk, including SQLite's write-ahead log when present

    @property
    def size_text(self) -> str:
        return format_file_size(self.size_bytes)


def save_file_size(path: Path) -> int:
    """Bytes a save takes on disk: the `.jstate` file plus its write-ahead log, if any."""
    total = 0
    for f in (path, path.with_name(path.name + "-wal")):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


def format_file_size(num_bytes: int) -> str:
    n = max(0, int(num_bytes))
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    if n < 1024**3:
        return f"{n / 1024**2:.1f} MB"
    return f"{n / 1024**3:.2f} GB"


def _init_save_schema(conn: sqlite3.Connection) -> None:
    """Create the save tables.

    Only what is expensive to recompute is stored: KataGo evaluations and hover lines. Pattern matches
    are deliberately NOT stored — a full rescan of ~75k games takes about 3 seconds and is deterministic.
    Each starting board is stored once in `boards`; evaluation rows reference it by integer id.
    """
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS boards (
            board_id INTEGER PRIMARY KEY,
            bkey_blob BLOB NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS eval_nodes (
            board_id INTEGER NOT NULL,
            seq_blob BLOB NOT NULL,
            is_illegal INTEGER NOT NULL,
            payload BLOB,
            PRIMARY KEY (board_id, seq_blob)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS extended_pvs (
            board_id INTEGER NOT NULL,
            seq_blob BLOB NOT NULL,
            coord_idx INTEGER NOT NULL,
            pv_blob BLOB NOT NULL,
            PRIMARY KEY (board_id, seq_blob, coord_idx)
        ) WITHOUT ROWID;
        """
    )
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SAVE_SCHEMA_VERSION),),
        )


def _connect_checked(path: Path, timeout: float, create: bool) -> sqlite3.Connection:
    """Open a save file, creating the schema for a brand-new file and rejecting any other format version."""
    conn = sqlite3.connect(str(path), timeout=timeout)
    try:
        has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'").fetchone()
        if has_meta:
            ver_r = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            ver = str(ver_r[0]) if ver_r else "?"
            if ver != str(SAVE_SCHEMA_VERSION):
                raise SaveFormatError(
                    f"{path.name} uses save format {ver}; this version reads format {SAVE_SCHEMA_VERSION}"
                )
        elif create:
            _init_save_schema(conn)
        else:
            raise SaveFormatError(f"{path.name} is not a Joseki save file")
    except BaseException:
        conn.close()
        raise
    return conn


def list_save_states(saves_dir: Optional[Path] = None) -> List[SaveStateSummary]:
    """List all `.jstate` files in `saves_dir` (newest first), handling unreadable files gracefully."""
    sdir = saves_dir or default_saves_dir()
    if not sdir.exists():
        return []
    out: List[SaveStateSummary] = []
    for fpath in sdir.glob(f"*{SAVE_EXTENSION}"):
        if not fpath.is_file():
            continue
        try:
            conn = _connect_checked(fpath.resolve(), timeout=2.0, create=False)
            try:
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                pat = PatternSpec.from_json_dict(json.loads(meta.get("pattern_json", "{}")))
                title = str(meta.get("title") or fpath.stem)
                upd = float(meta.get("updated_at") or fpath.stat().st_mtime)
                ev_cnt_r = conn.execute("SELECT COUNT(*) FROM eval_nodes").fetchone()
                out.append(
                    SaveStateSummary(
                        path=fpath.resolve(),
                        title=title,
                        pattern=pat,
                        pattern_desc=suggest_save_title(pat),
                        eval_node_count=int(ev_cnt_r[0]) if ev_cnt_r else 0,
                        updated_at=upd,
                        size_bytes=save_file_size(fpath),
                    )
                )
            finally:
                conn.close()
        except Exception as exc:
            out.append(
                SaveStateSummary(
                    path=fpath.resolve(),
                    title=fpath.stem,
                    pattern=PatternSpec(0, 0, 0),
                    pattern_desc="(Unreadable save file)",
                    eval_node_count=0,
                    updated_at=fpath.stat().st_mtime if fpath.exists() else 0.0,
                    corrupt_error=str(exc),
                    size_bytes=save_file_size(fpath),
                )
            )
    out.sort(key=lambda item: -item.updated_at)
    return out


class JosekiSaveStore:
    """Continuous, debounced, umbrella Save State store for a single `PatternSpec`."""

    def __init__(
        self,
        path: Path,
        pattern: PatternSpec,
        title: str = "",
        flush_interval_sec: float = 2.5,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.path: Path = path.resolve()
        self.pattern: PatternSpec = pattern
        self.title: str = title.strip() or suggest_save_title(pattern)
        self.flush_interval_sec: float = max(0.15, float(flush_interval_sec))
        self.on_error = on_error

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._closed = False

        self._flush_lock = threading.Lock()
        self._board_ids: Dict[BoardKey, int] = {}
        self._ui_settings: Dict[str, Any] = {}
        self._persisted_eval_count: int = 0

        # Dirty queues (all foreground mutations are O(1) dict/set inserts!)
        self._dirty_meta: bool = False
        self._dirty_ui_settings: Optional[Dict[str, Any]] = None

        self._dirty_evals: Dict[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]] = {}
        self._dirty_pvs: Dict[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]] = {}

        self._attached_cache: Optional[JosekiEvalCache] = None
        self._init_or_load_db()

        self._flusher_thread = threading.Thread(
            target=self._flush_loop,
            name=f"JosekiSaveFlusher-{self.path.stem}",
            daemon=True,
        )
        self._flusher_thread.start()

    @classmethod
    def create_new(
        cls,
        pattern: PatternSpec,
        title: str = "",
        saves_dir: Optional[Path] = None,
        flush_interval_sec: float = 2.5,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> JosekiSaveStore:
        sdir = saves_dir or default_saves_dir()
        sdir.mkdir(parents=True, exist_ok=True)
        clean_title = title.strip() or suggest_save_title(pattern)
        slug = _slugify_filename(clean_title)
        candidate = sdir / f"{slug}{SAVE_EXTENSION}"
        if candidate.exists():
            stamp = int(time.time())
            candidate = sdir / f"{slug}_{stamp}{SAVE_EXTENSION}"
        return cls(
            path=candidate,
            pattern=pattern,
            title=clean_title,
            flush_interval_sec=flush_interval_sec,
            on_error=on_error,
        )

    @classmethod
    def open_existing(
        cls,
        path: Path,
        flush_interval_sec: float = 2.5,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> JosekiSaveStore:
        resolved = path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Save file not found: {resolved}")
        conn = _connect_checked(resolved, timeout=5.0, create=False)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if "pattern_json" not in meta:
                raise ValueError(f"Save file missing filter pattern metadata: {resolved.name}")
            pat = PatternSpec.from_json_dict(json.loads(meta["pattern_json"]))
            title = str(meta.get("title") or resolved.stem)
        finally:
            conn.close()
        return cls(
            path=resolved,
            pattern=pat,
            title=title,
            flush_interval_sec=flush_interval_sec,
            on_error=on_error,
        )

    def _report_error(self, msg: str) -> None:
        if self.on_error is not None:
            try:
                self.on_error(msg)
            except Exception:
                pass

    def _init_or_load_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        conn = _connect_checked(self.path, timeout=5.0, create=True)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if "pattern_json" in meta:
                disk_pat = PatternSpec.from_json_dict(json.loads(meta["pattern_json"]))
                self.pattern = disk_pat
                if meta.get("title"):
                    self.title = str(meta["title"])
                if meta.get("ui_settings_json"):
                    try:
                        parsed_ui = json.loads(meta["ui_settings_json"])
                        if isinstance(parsed_ui, dict):
                            self._ui_settings = parsed_ui
                    except Exception:
                        pass
            else:
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                        [
                            ("title", self.title),
                            ("created_at", str(now)),
                            ("updated_at", str(now)),
                            ("pattern_json", json.dumps(self.pattern.to_json_dict())),
                        ],
                    )

            for bid, b_blob in conn.execute("SELECT board_id, bkey_blob FROM boards"):
                try:
                    self._board_ids[decode_board_key(b_blob)] = int(bid)
                except Exception:
                    continue
            cnt_r = conn.execute("SELECT COUNT(*) FROM eval_nodes").fetchone()
            self._persisted_eval_count = int(cnt_r[0]) if cnt_r else 0
        finally:
            conn.close()

    @property
    def ui_settings(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._ui_settings)

    @property
    def approx_eval_count(self) -> int:
        with self._lock:
            return self._persisted_eval_count + len(self._dirty_evals)

    def attach_eval_cache(self, eval_cache: JosekiEvalCache, seed_existing_from_ram: bool = False) -> Tuple[int, int]:
        """Load saved evaluations into `eval_cache` and subscribe to all future `put` / `put_extended_pv` calls."""
        loaded_nodes = 0
        loaded_pvs = 0
        try:
            conn = _connect_checked(self.path, timeout=5.0, create=False)
            try:
                boards: Dict[int, BoardKey] = {}
                for bid, b_blob in conn.execute("SELECT board_id, bkey_blob FROM boards"):
                    try:
                        boards[int(bid)] = decode_board_key(b_blob)
                    except Exception:
                        continue
                self._board_ids = {bk: bid for bid, bk in boards.items()}

                nodes_dict: Dict[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]] = {}
                for bid, s_blob, is_ill, payload in conn.execute(
                    "SELECT board_id, seq_blob, is_illegal, payload FROM eval_nodes"
                ):
                    try:
                        bkey = boards[int(bid)]
                        skey = decode_seq_key(s_blob)
                        if is_ill or payload is None:
                            nodes_dict[(bkey, skey)] = None
                        else:
                            nodes_dict[(bkey, skey)] = decode_eval_entry(bkey, skey, payload)
                        loaded_nodes += 1
                    except Exception:
                        # Skip individual corrupted row without failing the save restore
                        continue

                pvs_dict: Dict[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]] = {}
                for bid, s_blob, c_idx, pv_blob in conn.execute(
                    "SELECT board_id, seq_blob, coord_idx, pv_blob FROM extended_pvs"
                ):
                    try:
                        c_int = int(c_idx)
                        if not (0 <= c_int < NUM_POINTS):
                            continue
                        bkey = boards[int(bid)]
                        skey = decode_seq_key(s_blob)
                        pv = decode_coord_tuple(pv_blob)
                        if pv:
                            pvs_dict[(bkey, skey, _u16_to_coord(c_int))] = pv
                            loaded_pvs += 1
                    except Exception:
                        continue

                if nodes_dict or pvs_dict:
                    eval_cache.import_bulk(nodes_dict, pvs_dict)
            finally:
                conn.close()
        except Exception as exc:
            self._report_error(f"Could not read cached evaluations from {self.path.name}: {exc}")

        if seed_existing_from_ram:
            ram_nodes, ram_pvs = eval_cache.export_snapshot()
            with self._cond:
                self._dirty_evals.update(ram_nodes)
                self._dirty_pvs.update(ram_pvs)
                self._cond.notify_all()

        self._attached_cache = eval_cache
        eval_cache.on_put = self._on_cache_put
        eval_cache.on_pv = self._on_cache_pv
        return (loaded_nodes, loaded_pvs)

    def detach_eval_cache(self) -> None:
        cache = self._attached_cache
        if cache is not None:
            if cache.on_put == self._on_cache_put:
                cache.on_put = None
            if cache.on_pv == self._on_cache_pv:
                cache.on_pv = None
            self._attached_cache = None

    def _on_cache_put(self, key: Tuple[BoardKey, SeqKey], val: Optional[NodeEvalCacheEntry]) -> None:
        with self._cond:
            if self._closed:
                return
            self._dirty_evals[key] = val
            self._cond.notify_all()

    def _on_cache_pv(self, key: Tuple[BoardKey, SeqKey, Coord], pv: Tuple[Coord, ...]) -> None:
        with self._cond:
            if self._closed:
                return
            self._dirty_pvs[key] = pv
            self._cond.notify_all()

    def update_ui_settings(self, settings: Dict[str, Any]) -> None:
        """Queue updated UI / filter / sort / explorer settings (`O(1)`, flushed asynchronously)."""
        with self._cond:
            if self._closed:
                return
            self._ui_settings = dict(settings)
            self._dirty_ui_settings = dict(settings)
            self._cond.notify_all()

    # --- Debounced Background SQLite WAL Persistence ---

    def _has_dirty_unlocked(self) -> bool:
        return bool(self._dirty_meta or self._dirty_ui_settings is not None or self._dirty_evals or self._dirty_pvs)

    def _flush_once(self) -> None:
        # Serialised: the flusher thread and `flush_sync()` callers must not assign board ids concurrently.
        with self._flush_lock:
            self._flush_once_serialised()

    def _flush_once_serialised(self) -> None:
        with self._lock:
            if not self._has_dirty_unlocked():
                return
            ui_snap = self._dirty_ui_settings
            self._dirty_ui_settings = None
            meta_dirty = self._dirty_meta
            self._dirty_meta = False
            evals_batch = dict(self._dirty_evals)
            self._dirty_evals.clear()
            pvs_batch = dict(self._dirty_pvs)
            self._dirty_pvs.clear()

        now = time.time()
        # Encode binary payloads OUTSIDE `self._lock` so foreground callers never wait!
        encoded_evals: List[Tuple[BoardKey, bytes, int, Optional[bytes]]] = []
        for (bkey, skey), ent in evals_batch.items():
            try:
                s_blob = encode_seq_key(skey)
                if ent is None:
                    encoded_evals.append((bkey, s_blob, 1, None))
                else:
                    encoded_evals.append((bkey, s_blob, 0, encode_eval_entry(bkey, skey, ent)))
            except Exception:
                continue

        encoded_pvs: List[Tuple[BoardKey, bytes, int, bytes]] = []
        for (bkey, skey, coord), pv in pvs_batch.items():
            if not pv:
                continue
            try:
                encoded_pvs.append((bkey, encode_seq_key(skey), _coord_to_u16(coord), encode_coord_tuple(pv)))
            except Exception:
                continue

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = _connect_checked(self.path, timeout=10.0, create=True)
            try:
                new_ids: Dict[BoardKey, int] = {}
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('updated_at', ?)",
                        (str(now),),
                    )
                    if meta_dirty:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES ('title', ?)",
                            (self.title,),
                        )
                    if ui_snap is not None:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta(key, value) VALUES ('ui_settings_json', ?)",
                            (json.dumps(ui_snap),),
                        )

                    # Each starting board is stored once; evaluation rows reference it by a small integer id.
                    def _board_id(bkey: BoardKey) -> int:
                        bid = self._board_ids.get(bkey) or new_ids.get(bkey)
                        if bid is None:
                            b_blob = encode_board_key(bkey)
                            conn.execute("INSERT OR IGNORE INTO boards(bkey_blob) VALUES (?)", (b_blob,))
                            bid = int(
                                conn.execute("SELECT board_id FROM boards WHERE bkey_blob = ?", (b_blob,)).fetchone()[0]
                            )
                            new_ids[bkey] = bid
                        return bid

                    if encoded_evals:
                        conn.executemany(
                            "INSERT OR REPLACE INTO eval_nodes(board_id, seq_blob, is_illegal, payload) VALUES (?, ?, ?, ?)",
                            [(_board_id(bk), sb, ill, pl) for bk, sb, ill, pl in encoded_evals],
                        )
                    if encoded_pvs:
                        conn.executemany(
                            "INSERT OR REPLACE INTO extended_pvs(board_id, seq_blob, coord_idx, pv_blob) VALUES (?, ?, ?, ?)",
                            [(_board_id(bk), sb, ci, pv) for bk, sb, ci, pv in encoded_pvs],
                        )
                    cnt_r = conn.execute("SELECT COUNT(*) FROM eval_nodes").fetchone()
                # Committed: only now are the new board ids safe to reuse in later flushes.
                self._board_ids.update(new_ids)
                if cnt_r:
                    with self._lock:
                        self._persisted_eval_count = int(cnt_r[0])
            finally:
                conn.close()
        except Exception as exc:
            # Nothing was committed: put the batch back so the next flush retries instead of losing it.
            with self._lock:
                for k, v in evals_batch.items():
                    self._dirty_evals.setdefault(k, v)
                for k, v in pvs_batch.items():
                    self._dirty_pvs.setdefault(k, v)
                if ui_snap is not None and self._dirty_ui_settings is None:
                    self._dirty_ui_settings = ui_snap
            self._report_error(f"Save auto-flush warning ({self.path.name}): {exc}")

    def _flush_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._has_dirty_unlocked():
                    self._cond.wait(timeout=1.0)
                if self._closed:
                    break
            # Debounce window so rapid bursts of evaluations batch into ONE SQLite WAL commit!
            deadline = time.perf_counter() + self.flush_interval_sec
            with self._cond:
                while not self._closed:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=min(0.25, rem))
            self._flush_once()

        # Final flush on close
        self._flush_once()

    def flush_sync(self) -> None:
        """Immediately flush all pending dirty changes to disk."""
        self._flush_once()

    def close(self) -> None:
        self.detach_eval_cache()
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        if self._flusher_thread.is_alive() and threading.current_thread() is not self._flusher_thread:
            self._flusher_thread.join(timeout=3.0)
        self._flush_once()
