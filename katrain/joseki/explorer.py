"""Interactive game-backed Joseki Line Explorer with global sort streaming & persistent cache.

Evaluates a user-driven local joseki sequence `seq = [(p_0, c_1), (p_1, c_2), ...]`
across real human game contexts:
- Streams through ALL Step-1 matched games in the current global `Sort By` order,
  populating up to `max_games` (default 50) unique surviving games where playing out
  the complete selected joseki line loses at most `max_line_points_lost` (default 2.0pt).
- Dynamically tops up from further down the globally sorted game list whenever playing
  moves reduces the surviving pool below `max_games`.
- Persists every KataGo evaluation in a thread-safe `JosekiEvalCache` keyed by canonical
  board state `(board_b, board_w, initial_player, komi, rules, seq)` so duplicate fuseki
  boards across games, re-sorting, threshold tweaks, and tree navigation never recompute.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from katrain.core.engine import BaseEngine
from katrain.joseki.ai_filter import (
    AIMatchedPosition,
    QueryFn,
    clamp_katago_komi,
    coord_to_policy_index,
    gtp_to_coord,
    player_sign,
)
from katrain.joseki.dataset import FastBoard19, IndexedGame, MatchSpan
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    NUM_POINTS,
    Coord,
    bb_to_coords,
    coord_to_gtp,
    swap_color,
)
from katrain.joseki.variation_tree import build_rollout_katago_query, opposite_player

SeqStep = Tuple[str, Coord]  # (player 'B'|'W', (x, y))
SeqKey = Tuple[SeqStep, ...]
BoardKey = Tuple[int, int, str, int, str]  # (base_b, base_w, initial_player, round(komi*2), rules_str)

MIN_ROOT_REGION_POLICY_MASS = 0.0015
MIN_POLICY_NOMINATION_PROB = 0.004
MAX_POLICY_NOMINATIONS = 4


def make_board_key(base_b: int, base_w: int, initial_player: str, komi: float, rules: Any) -> BoardKey:
    return (int(base_b), int(base_w), initial_player.upper(), int(round(float(komi) * 2.0)), str(rules))


def compute_minimax_path_loss(
    scores_black: Sequence[float],
    move_players: Sequence[str],
) -> Tuple[float, float]:
    """Compute `(cumulative_line_loss, last_step_loss)` with backward minimax horizon correction.

    `scores_black` has length `k + 1` (`[S_0, S_1, ..., S_k]`) and `move_players` has length `k`
    (`[p_1, ..., p_k]`). Propagates tactical refutations discovered at deeper plies back to the
    earlier move that allowed them, so horizon-delayed blunders are never hidden as opponent 'gains'.
    """
    k = len(move_players)
    if k == 0 or len(scores_black) != k + 1:
        return (0.0, 0.0)

    refined = [float(s) for s in scores_black]
    for i in range(k - 1, -1, -1):
        if move_players[i] == "B":
            if refined[i + 1] > refined[i]:
                refined[i] = refined[i + 1]
        else:
            if refined[i + 1] < refined[i]:
                refined[i] = refined[i + 1]

    total_loss = 0.0
    last_step_loss = 0.0
    for i in range(k):
        sign = player_sign(move_players[i])
        ref_loss = max(0.0, sign * (refined[i] - refined[i + 1]))
        raw_loss = max(0.0, sign * (float(scores_black[i]) - float(scores_black[i + 1])))
        step_loss = max(ref_loss, raw_loss)
        total_loss += step_loss
        if i == k - 1:
            last_step_loss = step_loss
    return (total_loss, last_step_loss)


@dataclass
class ExplorerParams:
    max_line_points_lost: float = 2.0
    fast_eval_visits: int = 10
    eval_visits: int = 24
    cand_eval_visits: int = 6
    child_seed_min_visits: int = 3
    uncertainty_margin: float = 0.85
    use_minimax_path_loss: bool = True
    require_root_on_line: bool = True
    enable_depth1_prefetch: bool = True
    bfs_depth: int = 1
    bfs_local_only: bool = True  # precompute only moves inside the highlighted region
    enable_background_stabilize: bool = True
    max_games: int = 15
    max_scan_games: int = 400
    max_turns_per_game: int = 4
    max_candidates_shown: int = 7
    min_outside_games: int = 5
    max_outside_candidates: int = 12
    max_time_per_query: float = 25.0
    wide_root_noise: float = 0.0
    max_in_flight: int = 12


@dataclass
class BaseGameContext:
    """One candidate `(game, span, turn)` starting state in User Space."""

    ctx_id: int
    span: MatchSpan
    turn: int
    initial_player: str  # 'B' or 'W'
    board_b: int
    board_w: int
    komi: float
    rules: Any
    board_key: BoardKey = field(init=False)
    base_score_black: Optional[float] = None
    initial_move_scores: Dict[Coord, float] = field(default_factory=dict)
    initial_nominated: List[Coord] = field(default_factory=list)
    initial_outside_nominated: List[Coord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.board_key = make_board_key(
            self.board_b,
            self.board_w,
            self.initial_player,
            self.komi,
            self.rules,
        )


@dataclass(frozen=True)
class CandidateGameDetail:
    """Per-game evaluation and principal variation (`PV`) for a candidate move on the displayed game."""

    step_loss: float
    cumulative_loss: float
    pv_coords: Tuple[Coord, ...] = ()


@dataclass
class NodeEvalCacheEntry:
    """Mask-independent cached KataGo evaluation of `(board_key, seq_key)`."""

    score_lead_black: float
    cumulative_loss: float  # monotonic points lost across `seq` from `base_score_black`
    board_b: int
    board_w: int
    child_move_scores: Dict[Coord, float] = field(default_factory=dict)
    mcts_coords: Tuple[Coord, ...] = ()
    best_pv: Tuple[Coord, ...] = ()
    child_pvs: Dict[Coord, Tuple[Coord, ...]] = field(default_factory=dict)
    policy_arr: Optional[Tuple[float, ...]] = None
    has_root_moves: bool = False
    visits_run: int = 0

    def split_nominated_for_mask(self, mask_bb: int) -> Tuple[List[Coord], List[Coord]]:
        """Partition root candidate moves into `(inside_mask, outside_mask)` for `mask_bb`."""
        occ = self.board_b | self.board_w
        inside: List[Coord] = []
        inside_set: Set[Coord] = set()
        outside: List[Coord] = []

        for c in self.mcts_coords:
            bit = BIT[c[1] * BOARD_SIZE + c[0]]
            if occ & bit:
                continue
            if mask_bb & bit:
                inside.append(c)
                inside_set.add(c)
            else:
                outside.append(c)

        # Supplement inside-mask nominations from policy network when MCTS visits went elsewhere (e.g. empty corners)
        if self.policy_arr is not None and len(self.policy_arr) >= NUM_POINTS and mask_bb:
            empty_mask = mask_bb & ~occ
            pol_cands: List[Tuple[float, Coord]] = []
            for cx, cy in bb_to_coords(empty_mask):
                if (cx, cy) in inside_set:
                    continue
                p_val = float(self.policy_arr[coord_to_policy_index(cx, cy)])
                if p_val >= MIN_POLICY_NOMINATION_PROB:
                    pol_cands.append((p_val, (cx, cy)))
            pol_cands.sort(key=lambda item: -item[0])
            for _p, c in pol_cands[:MAX_POLICY_NOMINATIONS]:
                inside.append(c)
                inside_set.add(c)

        return inside, outside

    def is_viable_at_root(self, mask_bb: int) -> bool:
        """Return False if an urgent fight elsewhere leaves near-zero policy & 0 MCTS visits in `mask_bb`."""
        if not mask_bb:
            return True
        occ = self.board_b | self.board_w
        for c in self.mcts_coords:
            bit = BIT[c[1] * BOARD_SIZE + c[0]]
            if (mask_bb & bit) and not (occ & bit):
                return True
        if self.policy_arr is None or len(self.policy_arr) < NUM_POINTS:
            return True
        empty_mask = mask_bb & ~occ
        if not empty_mask:
            return False
        mass = sum(max(0.0, float(self.policy_arr[coord_to_policy_index(x, y)])) for x, y in bb_to_coords(empty_mask))
        return mass >= MIN_ROOT_REGION_POLICY_MASS


class JosekiEvalCache:
    """Persistent thread-safe cache of KataGo evaluations keyed by `(BoardKey, SeqKey)`."""

    def __init__(
        self,
        max_entries: int = 250000,
        on_put: Optional[Callable[[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]], None]] = None,
        on_pv: Optional[Callable[[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1000, int(max_entries))
        self._data: Dict[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]] = {}
        self._extended_pvs: Dict[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]] = {}
        self.on_put = on_put
        self.on_pv = on_pv

    def get_extended_pv(self, key: Tuple[BoardKey, SeqKey, Coord]) -> Tuple[Coord, ...]:
        with self._lock:
            return self._extended_pvs.get(key, ())

    def put_extended_pv(self, key: Tuple[BoardKey, SeqKey, Coord], pv: Tuple[Coord, ...]) -> None:
        cb = None
        with self._lock:
            prev = self._extended_pvs.get(key, ())
            if len(pv) > len(prev):
                if len(self._extended_pvs) >= self._max_entries:
                    self._extended_pvs.clear()
                self._extended_pvs[key] = pv
                cb = self.on_pv
        if cb is not None:
            try:
                cb(key, pv)
            except Exception:
                pass

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def contains(self, key: Tuple[BoardKey, SeqKey]) -> bool:
        with self._lock:
            return key in self._data

    def get(self, key: Tuple[BoardKey, SeqKey]) -> Tuple[bool, Optional[NodeEvalCacheEntry]]:
        with self._lock:
            if key not in self._data:
                return False, None
            return True, self._data[key]

    def put(self, key: Tuple[BoardKey, SeqKey], value: Optional[NodeEvalCacheEntry], overwrite: bool = True) -> None:
        cb = None
        with self._lock:
            if not overwrite and key in self._data:
                return
            if key not in self._data and len(self._data) >= self._max_entries:
                # Evict oldest 10% FIFO (preferring non-root leaf nodes first)
                drop_n = max(1, self._max_entries // 10)
                removed = 0
                for old_k in list(self._data.keys()):
                    if old_k[1]:
                        self._data.pop(old_k, None)
                        removed += 1
                        if removed >= drop_n:
                            break
                if removed < drop_n:
                    for old_k in list(self._data.keys())[: drop_n - removed]:
                        self._data.pop(old_k, None)
            self._data[key] = value
            cb = self.on_put
        if cb is not None:
            try:
                cb(key, value)
            except Exception:
                pass

    def import_bulk(
        self,
        nodes: Dict[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]],
        extended_pvs: Optional[Dict[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]]] = None,
    ) -> None:
        """Bulk-populate cache from a Save State without firing dirty-write callbacks."""
        with self._lock:
            self._data.update(nodes)
            if extended_pvs:
                for k, pv in extended_pvs.items():
                    if len(pv) > len(self._extended_pvs.get(k, ())):
                        self._extended_pvs[k] = pv

    def export_snapshot(
        self,
    ) -> Tuple[
        Dict[Tuple[BoardKey, SeqKey], Optional[NodeEvalCacheEntry]],
        Dict[Tuple[BoardKey, SeqKey, Coord], Tuple[Coord, ...]],
    ]:
        with self._lock:
            return dict(self._data), dict(self._extended_pvs)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._extended_pvs.clear()


@dataclass(frozen=True)
class CandidateContinuation:
    """A possible next move annotated with how many unique games remain in filter."""

    player: str
    coord: Coord
    move_gtp: str
    surviving_games: int
    evaluated_games: int
    total_parent_games: int
    in_region: bool = True

    @property
    def fully_evaluated(self) -> bool:
        return self.evaluated_games >= self.total_parent_games


@dataclass
class ValidGameTurn:
    span: MatchSpan
    turn: int
    line_loss: float
    ctx_id: int
    # Total loss of the line if this game's best evaluated local (in-region) move is played next;
    # `None` until at least one local candidate has been evaluated for this position.
    best_local_loss: Optional[float] = None

    @property
    def sort_loss(self) -> float:
        """Points lost used by the `Points lost` sort: the best the corner can do from here in this game."""
        return self.line_loss if self.best_local_loss is None else self.best_local_loss


@dataclass
class MatchedExplorerGame:
    """One unique human game where the current joseki sequence loses `<= max_line_points_lost`."""

    game: IndexedGame
    valid_turns: List[ValidGameTurn]  # sorted by turn ascending

    @property
    def best_line_loss(self) -> float:
        return min(vt.line_loss for vt in self.valid_turns) if self.valid_turns else 0.0

    def format_summary_line(self, active_turn_idx: int = 0) -> str:
        if not self.valid_turns:
            return self.game.black_name
        idx = max(0, min(len(self.valid_turns) - 1, active_turn_idx))
        vt = self.valid_turns[idx]
        sp = vt.span
        from katrain.joseki.ranks import format_rank_val

        br = format_rank_val(sp.mapped_black_rank)
        wr = format_rank_val(sp.mapped_white_rank)
        return (
            f"B({br}) {sp.mapped_black_name[:12]} vs W({wr}) {sp.mapped_white_name[:12]}  "
            f"|  T{vt.turn}  |  Loss {vt.line_loss:.2f}pt"
        )


@dataclass
class ExplorerSnapshot:
    """Immutable UI state snapshot emitted by `JosekiExplorerSession`."""

    first_player: str
    full_seq: List[SeqStep]
    cursor: int
    max_line_points_lost: float
    matched_games: List[MatchedExplorerGame]
    candidates: List[CandidateContinuation]
    busy: bool
    queries_done: int
    queries_total: int
    progress_frac: float
    status_text: str
    total_pool_games: int = 0
    bfs_depth: int = 1
    bfs_active_layer: int = 0
    bfs_progress_frac: float = 0.0

    @property
    def active_seq(self) -> List[SeqStep]:
        return self.full_seq[: self.cursor]

    @property
    def next_player(self) -> str:
        if not self.active_seq:
            return self.first_player
        return opposite_player(self.active_seq[-1][0])


def build_contexts_from_ai_matches(
    ai_matches: Sequence[AIMatchedPosition],
    first_player: str,
    max_games: int = 50,
    max_turns_per_game: int = 5,
) -> List[BaseGameContext]:
    """Build `BaseGameContext`s from `AIMatchedPosition`s across matched games."""
    target_p = first_player.upper()
    per_game_turns: Dict[int, List[AIMatchedPosition]] = {}
    ordered_game_uids: List[int] = []

    sorted_matches = sorted(
        ai_matches,
        key=lambda m: (
            1 if m.span.game.has_bot_player else 0,
            0 if m.player_to_move.upper() == target_p else 1,
            m.best_local_move.points_lost,
            m.span.game.uid,
            m.turn,
        ),
    )

    for m in sorted_matches:
        guid = m.span.game.uid
        if guid not in per_game_turns:
            if len(ordered_game_uids) >= max_games:
                continue
            ordered_game_uids.append(guid)
            per_game_turns[guid] = []
        bucket = per_game_turns[guid]
        if len(bucket) < max_turns_per_game and all(x.turn != m.turn for x in bucket):
            bucket.append(m)

    contexts: List[BaseGameContext] = []
    cid = 0
    for guid in ordered_game_uids:
        matched_items = sorted(per_game_turns[guid], key=lambda x: x.turn)
        added_turns: Set[int] = set()
        state_cache: Optional[List[Tuple[int, int]]] = None

        for m in matched_items:
            if len(added_turns) >= max_turns_per_game:
                break
            if m.turn in added_turns:
                continue
            added_turns.add(m.turn)
            game = m.span.game
            raw_komi = -game.komi if m.span.transform.color_swap else game.komi
            komi = clamp_katago_komi(raw_komi)
            rules = BaseEngine.get_rules(game.rules)
            same_p = m.player_to_move.upper() == target_p
            init_scores: Dict[Coord, float] = {}
            init_nom: List[Coord] = []
            init_out_nom: List[Coord] = []
            if same_p:
                for cand in m.local_candidates:
                    init_nom.append(cand.coord)
                    if cand.visits >= 1:
                        init_scores[cand.coord] = cand.score_lead_black
                for ocand in getattr(m, "outside_candidates", ()):
                    init_out_nom.append(ocand.coord)
                    if ocand.visits >= 1:
                        init_scores[ocand.coord] = ocand.score_lead_black
            contexts.append(
                BaseGameContext(
                    ctx_id=cid,
                    span=m.span,
                    turn=m.turn,
                    initial_player=target_p,
                    board_b=m.board_b,
                    board_w=m.board_w,
                    komi=komi,
                    rules=rules,
                    base_score_black=m.global_score_lead_black if same_p else None,
                    initial_move_scores=init_scores,
                    initial_nominated=init_nom,
                    initial_outside_nominated=init_out_nom,
                )
            )
            cid += 1

        for m in matched_items:
            sp = m.span
            game = sp.game
            raw_komi = -game.komi if sp.transform.color_swap else game.komi
            komi = clamp_katago_komi(raw_komi)
            rules = BaseEngine.get_rules(game.rules)
            extra_candidates = [sp.start_turn, (sp.start_turn + sp.end_turn) // 2, sp.end_turn]
            for ext_t in extra_candidates:
                if len(added_turns) >= max_turns_per_game or ext_t in added_turns:
                    continue
                if state_cache is None:
                    state_cache = game.reconstruct_board_states()
                if 0 <= ext_t < len(state_cache):
                    added_turns.add(ext_t)
                    gb, gw = state_cache[ext_t]
                    ub, uw = sp.transform.map_game_bitboards_to_user(gb, gw)
                    contexts.append(
                        BaseGameContext(
                            ctx_id=cid,
                            span=sp,
                            turn=ext_t,
                            initial_player=target_p,
                            board_b=ub,
                            board_w=uw,
                            komi=komi,
                            rules=rules,
                            base_score_black=None,
                        )
                    )
                    cid += 1
    return contexts


def _user_player_at_turn(
    moves: Sequence[Tuple[str, Optional[Coord]]],
    turn: int,
    color_swap: bool,
) -> Optional[str]:
    """Return User-Space player ('B' or 'W') who actually moved from state `turn` in the game."""
    if not moves:
        return None
    if 0 <= turn < len(moves):
        return swap_color(moves[turn][0], color_swap)
    prev_p = swap_color(moves[-1][0], color_swap)
    return opposite_player(prev_p) if prev_p in ("B", "W") else None


def build_game_contexts_for_spans(
    spans: Sequence[MatchSpan],
    first_player: str,
    max_turns_per_game: int = 4,
    start_ctx_id: int = 0,
    allow_parity_fallback: bool = False,
) -> List[BaseGameContext]:
    """Build representative User-Space `BaseGameContext`s covering start, interior, and end of `spans`."""
    if not spans:
        return []
    target_p = first_player.upper()
    game = spans[0].game
    moves = game.decode_moves()
    max_state_idx = game.num_turns

    chosen: List[Tuple[MatchSpan, int]] = []
    for sp in spans:
        cswap = sp.transform.color_swap
        matching_t = [
            t
            for t in range(sp.start_turn, min(sp.end_turn + 1, max_state_idx + 1))
            if _user_player_at_turn(moves, t, cswap) in (None, target_p)
        ]
        if matching_t:
            n_m = len(matching_t)
            reps = [
                matching_t[0],
                matching_t[n_m // 3],
                matching_t[(2 * n_m) // 3],
                matching_t[-1],
            ]
            for rt in reps:
                if all(t_ex != rt for _sp_ex, t_ex in chosen):
                    chosen.append((sp, rt))
        elif allow_parity_fallback:
            for rt in (sp.end_turn, sp.start_turn):
                if 0 <= rt <= max_state_idx and all(t_ex != rt for _sp_ex, t_ex in chosen):
                    chosen.append((sp, rt))

    if not chosen:
        return []

    states_by_t = game.board_states_at_turns([t for _sp, t in chosen])
    contexts: List[BaseGameContext] = []
    seen_boards: Set[Tuple[int, int]] = set()
    cid = start_ctx_id
    for sp, t in sorted(chosen, key=lambda item: item[1]):
        if len(contexts) >= max_turns_per_game:
            break
        gb, gw = states_by_t.get(t, (game.init_b, game.init_w))
        ub, uw = sp.transform.map_game_bitboards_to_user(gb, gw)
        if (ub, uw) in seen_boards:
            continue
        seen_boards.add((ub, uw))
        raw_komi = -game.komi if sp.transform.color_swap else game.komi
        komi = clamp_katago_komi(raw_komi)
        rules = BaseEngine.get_rules(game.rules)
        contexts.append(
            BaseGameContext(
                ctx_id=cid,
                span=sp,
                turn=t,
                initial_player=target_p,
                board_b=ub,
                board_w=uw,
                komi=komi,
                rules=rules,
            )
        )
        cid += 1
    return contexts


def replay_seq_on_board(base_b: int, base_w: int, seq: Sequence[SeqStep]) -> Optional[Tuple[int, int]]:
    """Replay `seq` strictly on `(base_b, base_w)`. Returns `None` if a move in `seq` is illegal/occupied."""
    board = FastBoard19(base_b, base_w)
    for player, (x, y) in seq:
        try:
            board.play_idx(player == "W", y * BOARD_SIZE + x, strict=True)
        except ValueError:
            return None
    return (board.black, board.white)


@dataclass
class _EvalJob:
    epoch: int
    board_key: BoardKey
    base_b: int
    base_w: int
    initial_player: str
    komi: float
    rules: Any
    seq_key: SeqKey
    parent_score_black: float
    parent_cum_loss: float
    last_move_player: Optional[str]
    is_speculative_cand: bool = False
    is_prefetch: bool = False
    is_boundary_confirm: bool = False
    is_span_scan: bool = False  # checks one more turn of the selected game for the timeline


_GAME_PASSED = "passed"
_GAME_PENDING = "pending"
_GAME_FAILED = "failed"


class JosekiExplorerSession:
    """Stateful, globally-sorted streaming & persistently cached Joseki Line Explorer."""

    _seq_counter = 0
    _seq_lock = threading.Lock()

    def __init__(
        self,
        mask_bb: int,
        ai_matches: Sequence[AIMatchedPosition] = (),
        pattern_spans: Sequence[MatchSpan] = (),
        params: Optional[ExplorerParams] = None,
        sort_config: Optional[Any] = None,
        eval_cache: Optional[JosekiEvalCache] = None,
        first_player: Optional[str] = None,
        initial_seq: Sequence[SeqStep] = (),
        initial_cursor: Optional[int] = None,
        engine: Optional[Any] = None,
        query_fn: Optional[QueryFn] = None,
        on_update: Optional[Callable[[ExplorerSnapshot], None]] = None,
    ) -> None:
        from katrain.joseki.sorting import JosekiSortConfig

        with JosekiExplorerSession._seq_lock:
            JosekiExplorerSession._seq_counter += 1
            self._session_id = JosekiExplorerSession._seq_counter

        self.mask_bb: int = int(mask_bb) & FULL_BOARD_MASK
        self.params: ExplorerParams = replace(params) if params is not None else ExplorerParams()
        self._has_explicit_sort_config: bool = sort_config is not None
        self.sort_config: JosekiSortConfig = sort_config if sort_config is not None else JosekiSortConfig()
        self.eval_cache: JosekiEvalCache = eval_cache if eval_cache is not None else JosekiEvalCache()
        self.engine = engine
        self.query_fn = query_fn
        self.on_update = on_update

        self._ai_matches = list(ai_matches)
        self._pattern_spans = list(pattern_spans)

        if first_player in ("B", "W"):
            self.first_player = first_player
        elif self._ai_matches:
            w_games = len({m.span.game.uid for m in self._ai_matches if m.player_to_move == "W"})
            b_games = len({m.span.game.uid for m in self._ai_matches if m.player_to_move == "B"})
            self.first_player = "W" if w_games >= b_games and w_games > 0 else ("B" if b_games > 0 else "W")
        else:
            self.first_player = "W"

        self.full_seq: List[SeqStep] = list(initial_seq)
        self.cursor: int = (
            len(self.full_seq) if initial_cursor is None else max(0, min(len(self.full_seq), int(initial_cursor)))
        )

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._next_ctx_id: int = 0
        self._ordered_game_spans: List[Tuple[int, List[MatchSpan]]] = []
        self._ordered_turn_candidates: List[Tuple[BaseGameContext, float]] = []
        self._turns_by_guid: Dict[int, List[Tuple[BaseGameContext, float]]] = {}
        # Timeline scan of the selected game: every eligible turn, checked against the line on screen.
        self._span_ctxs: List[BaseGameContext] = []
        self._span_order: List[int] = []
        self._span_key: Optional[Tuple] = None
        self._span_dirty: bool = False
        self._shown_local_coords: List[Coord] = []
        self._game_contexts: Dict[Tuple[int, str], List[BaseGameContext]] = {}
        self._using_ai_matches: bool = bool(self._ai_matches)

        self._context_epoch = 0
        self._closed = False
        self._paused = False
        self._query_counter = 0
        self._in_flight: Dict[str, Tuple[float, int, _EvalJob]] = {}
        self._prefetch_in_flight: Dict[str, Tuple[float, int, _EvalJob]] = {}
        self._hover_pv_inflight: Set[Tuple[BoardKey, SeqKey, Coord, int]] = set()
        self._pending_jobs: Deque[_EvalJob] = deque()
        self._prefetch_jobs: Deque[_EvalJob] = deque()
        self._completed_jobs: Deque[Tuple[str, _EvalJob, Optional[Dict[str, Any]], bool]] = deque()
        self._queries_done = 0
        self._queries_total = 0
        self._bfs_active_layer = 0
        self._bfs_frac = 0.0
        self._bfs_layer = 0
        self._bfs_layer_done = 0
        self._bfs_layer_total = 0
        self._bfs_layer_truncated = False

        self._rebuild_pool_order_unlocked()

        self._worker_thread: Optional[threading.Thread] = None
        if self.engine is not None or self.query_fn is not None:
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name=f"JosekiExplorer-{self._session_id}",
                daemon=True,
            )
            self._worker_thread.start()
            self._schedule_evaluations_for_current_state()

    def _rebuild_pool_order_unlocked(self) -> None:
        """Index unique games in the exact global `Sort By` order of `_pattern_spans` (or `_ai_matches`)."""
        self._ordered_game_spans.clear()
        if self._ai_matches:
            self._using_ai_matches = True
            all_ai_games = len({m.span.game.uid for m in self._ai_matches})
            ctxs = build_contexts_from_ai_matches(
                self._ai_matches,
                first_player=self.first_player,
                max_games=max(self.params.max_games, all_ai_games),
                max_turns_per_game=max(self.params.max_turns_per_game, 5),
            )
            by_guid: Dict[int, List[BaseGameContext]] = {}
            span_by_guid: Dict[int, List[MatchSpan]] = {}
            for c in ctxs:
                guid = c.span.game.uid
                by_guid.setdefault(guid, []).append(c)
                span_by_guid.setdefault(guid, []).append(c.span)
                if c.base_score_black is not None:
                    all_mcts = tuple([*c.initial_nominated, *c.initial_outside_nominated])
                    entry = NodeEvalCacheEntry(
                        score_lead_black=c.base_score_black,
                        cumulative_loss=0.0,
                        board_b=c.board_b,
                        board_w=c.board_w,
                        child_move_scores=dict(c.initial_move_scores),
                        mcts_coords=all_mcts,
                        has_root_moves=True,
                        visits_run=max(24, int(self.params.eval_visits)),
                    )
                    self.eval_cache.put((c.board_key, ()), entry, overwrite=False)
                    for mv_coord, mv_score_b in c.initial_move_scores.items():
                        replayed = replay_seq_on_board(c.board_b, c.board_w, [(self.first_player, mv_coord)])
                        if replayed is not None:
                            step_loss = max(0.0, player_sign(self.first_player) * (c.base_score_black - mv_score_b))
                            self.eval_cache.put(
                                (c.board_key, ((self.first_player, mv_coord),)),
                                NodeEvalCacheEntry(
                                    score_lead_black=mv_score_b,
                                    cumulative_loss=step_loss,
                                    board_b=replayed[0],
                                    board_w=replayed[1],
                                    has_root_moves=False,
                                ),
                                overwrite=False,
                            )
            for guid, g_ctxs in by_guid.items():
                self._game_contexts[(guid, self.first_player)] = g_ctxs
                self._ordered_game_spans.append((guid, span_by_guid[guid]))
            self._rebuild_turn_candidates_unlocked()
            return

        self._using_ai_matches = False
        by_game: Dict[int, List[MatchSpan]] = {}
        for sp in self._pattern_spans:
            guid = sp.game.uid
            if guid not in by_game:
                by_game[guid] = []
            by_game[guid].append(sp)
        self._ordered_game_spans = list(by_game.items())
        self._rebuild_turn_candidates_unlocked()

    def _rebuild_turn_candidates_unlocked(self) -> None:
        """Build `_ordered_turn_candidates` sorted strictly by each `(game, turn)` state's own `Sort By` score."""
        from katrain.joseki.sorting import maybe_get_tracer

        self._ordered_turn_candidates.clear()
        self._turns_by_guid = {}
        if not self._ordered_game_spans:
            return

        any_parity_match = False
        for guid_chk, spans_chk in self._ordered_game_spans[:30]:
            if self._get_game_contexts_unlocked(guid_chk, spans_chk, allow_parity_fallback=False):
                any_parity_match = True
                break
        use_fallback = not any_parity_match

        tracer = maybe_get_tracer(self.sort_config, self.mask_bb) if self._has_explicit_sort_config else None
        raw_items: List[Tuple[Tuple, BaseGameContext, float]] = []
        pool_cap = max(800, int(self.params.max_scan_games) * 2, int(self.params.max_games) * 12)

        for game_order_idx, (guid, spans) in enumerate(self._ordered_game_spans[:pool_cap]):
            ctxs = self._get_game_contexts_unlocked(guid, spans, allow_parity_fallback=use_fallback)
            for ctx in ctxs:
                g = ctx.span.game
                if self._has_explicit_sort_config:
                    net_tau: Optional[float] = None
                    if tracer is not None:
                        net_tau = tracer.net_thickness_user_board(ctx.board_b, ctx.board_w)
                    sc = self.sort_config.score_turn(
                        ctx.turn,
                        g.num_turns,
                        g.black_rank,
                        g.white_rank,
                        net_thickness=net_tau,
                    )
                    sort_key: Tuple = (1 if g.has_bot_player else 0, -sc, game_order_idx, ctx.turn)
                else:
                    sc = -float(game_order_idx)
                    sort_key = (game_order_idx, ctx.turn)
                raw_items.append((sort_key, ctx, sc))

        raw_items.sort(key=lambda item: item[0])
        self._ordered_turn_candidates = [(ctx, sc) for _k, ctx, sc in raw_items]
        self._turns_by_guid = {}
        for ctx, sc in self._ordered_turn_candidates:
            self._turns_by_guid.setdefault(ctx.span.game.uid, []).append((ctx, sc))

    def _get_game_contexts_unlocked(
        self,
        guid: int,
        spans: Sequence[MatchSpan],
        allow_parity_fallback: bool = False,
    ) -> List[BaseGameContext]:
        key = (guid, self.first_player)
        if key in self._game_contexts and (not allow_parity_fallback or self._game_contexts[key]):
            return self._game_contexts[key]
        ctxs = build_game_contexts_for_spans(
            spans,
            first_player=self.first_player,
            max_turns_per_game=self.params.max_turns_per_game,
            start_ctx_id=self._next_ctx_id,
            allow_parity_fallback=allow_parity_fallback,
        )
        self._next_ctx_id += len(ctxs)
        self._game_contexts[key] = ctxs
        return ctxs

    # --- Interactive User Actions ---

    def close(self) -> None:
        qids: List[str] = []
        with self._cond:
            self._closed = True
            self._paused = False
            self._context_epoch += 1
            self._pending_jobs.clear()
            self._prefetch_jobs.clear()
            self._hover_pv_inflight.clear()
            qids = list(self._in_flight.keys()) + list(self._prefetch_in_flight.keys())
            self._in_flight.clear()
            self._prefetch_in_flight.clear()
            self._cond.notify_all()
        self._cancel_qids(qids)

    def pause(self) -> None:
        """Suspend background KataGo queries while preserving `full_seq`, `cursor`, and `eval_cache`."""
        qids: List[str] = []
        with self._cond:
            if self._closed or self._paused:
                return
            self._paused = True
            self._context_epoch += 1
            self._pending_jobs.clear()
            self._prefetch_jobs.clear()
            self._hover_pv_inflight.clear()
            qids = list(self._in_flight.keys()) + list(self._prefetch_in_flight.keys())
            self._in_flight.clear()
            self._prefetch_in_flight.clear()
            self._queries_done = 0
            self._queries_total = 0
            self._cond.notify_all()
        self._cancel_qids(qids)

    def resume(self, engine: Optional[Any] = None) -> None:
        """Resume evaluations after returning to the Joseki Tree view."""
        with self._cond:
            if self._closed:
                return
            if engine is not None:
                self.engine = engine
            was_paused = self._paused
            self._paused = False
            if self._worker_thread is None and (self.engine is not None or self.query_fn is not None):
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name=f"JosekiExplorer-{self._session_id}",
                    daemon=True,
                )
                self._worker_thread.start()
        if was_paused:
            self._schedule_evaluations_for_current_state()

    def wait_idle(self, timeout: float = 10.0, include_prefetch: bool = False) -> bool:
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._closed:
                fg_busy = bool(self._pending_jobs or self._in_flight or self._completed_jobs)
                bg_busy = bool(self._prefetch_jobs or self._prefetch_in_flight) if include_prefetch else False
                if not fg_busy and not bg_busy:
                    return True
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, rem))
            return True

    def wait_prefetch_idle(self, timeout: float = 15.0) -> bool:
        return self.wait_idle(timeout=timeout, include_prefetch=True)

    def set_sorted_spans(
        self,
        sorted_spans: Sequence[MatchSpan],
        sort_config: Optional[Any] = None,
    ) -> None:
        """Update global `Sort By` turn & game order over ALL filtered games while keeping `eval_cache` intact!"""
        with self._cond:
            if sort_config is not None:
                self.sort_config = sort_config
                self._has_explicit_sort_config = True
            self._pattern_spans = list(sorted_spans)
            if not self._using_ai_matches:
                by_game: Dict[int, List[MatchSpan]] = {}
                for sp in self._pattern_spans:
                    by_game.setdefault(sp.game.uid, []).append(sp)
                self._ordered_game_spans = list(by_game.items())
            self._rebuild_turn_candidates_unlocked()
        self._schedule_evaluations_for_current_state()

    def set_first_player(self, player: str) -> None:
        p = player.strip().upper()
        if p not in ("B", "W"):
            return
        with self._cond:
            if p == self.first_player and not self.full_seq:
                return
            self.first_player = p
            self.full_seq = []
            self.cursor = 0
            self._rebuild_pool_order_unlocked()
        self._schedule_evaluations_for_current_state()

    def set_max_points_lost(self, max_loss: float) -> None:
        val = max(0.0, float(max_loss))
        with self._cond:
            self.params.max_line_points_lost = val
        self._schedule_evaluations_for_current_state()

    def set_min_outside_games(self, min_games: int) -> None:
        val = max(1, int(min_games))
        with self._cond:
            self.params.min_outside_games = val
        self._schedule_evaluations_for_current_state()

    def _effective_bfs_depth_unlocked(self) -> int:
        if not self.params.enable_depth1_prefetch:
            return 0
        return max(0, int(self.params.bfs_depth))

    def set_bfs_depth(self, depth: int) -> None:
        """Set BFS precompute depth from the current line on screen (`0` = off, `1` = default, `2+` = deeper)."""
        val = max(0, int(depth))
        cancel_qids: List[str] = []
        with self._cond:
            self.params.bfs_depth = val
            self.params.enable_depth1_prefetch = val > 0
            if val == 0:
                self._bfs_active_layer = 0
                self._prefetch_jobs.clear()
                cancel_qids = list(self._prefetch_in_flight.keys())
                self._prefetch_in_flight.clear()
        if cancel_qids:
            self._cancel_qids(cancel_qids)
        self._schedule_evaluations_for_current_state()

    def set_max_games(self, max_games: int) -> None:
        val = max(1, int(max_games))
        with self._cond:
            self.params.max_games = val
            self.params.max_scan_games = max(400, val * 8)
        self._schedule_evaluations_for_current_state()

    def play_move(self, coord: Coord) -> bool:
        """Append `coord` (inside or outside `mask_bb`) at `cursor` and evaluate across surviving games."""
        x, y = coord
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
            return False
        with self._cond:
            active = self.full_seq[: self.cursor]
            nxt_p = self.first_player if not active else opposite_player(active[-1][0])
            if self.cursor < len(self.full_seq) and self.full_seq[self.cursor] == (nxt_p, (x, y)):
                self.cursor += 1
            else:
                self.full_seq = [*active, (nxt_p, (x, y))]
                self.cursor = len(self.full_seq)
        self._schedule_evaluations_for_current_state()
        return True

    def step_left(self) -> bool:
        """Unplace the last stone along `full_seq` while remembering `full_seq` for Right-arrow."""
        with self._cond:
            if self.cursor <= 0:
                return False
            self.cursor -= 1
        self._schedule_evaluations_for_current_state()
        return True

    def step_right(self) -> bool:
        """Re-place the next stone already in `full_seq`. Never auto-plays new moves."""
        with self._cond:
            if self.cursor >= len(self.full_seq):
                return False
            self.cursor += 1
        self._schedule_evaluations_for_current_state()
        return True

    def reset_line(self) -> None:
        with self._cond:
            self.full_seq = []
            self.cursor = 0
        self._schedule_evaluations_for_current_state()

    # --- Timeline: which turns of the selected game suit the line on screen ---

    MAX_SPAN_SCAN_TURNS = 160

    def spans_for_game(self, guid: int) -> List[MatchSpan]:
        with self._lock:
            for g, spans in self._ordered_game_spans:
                if g == guid:
                    return list(spans)
        return []

    def set_span_focus(self, spans: Sequence[MatchSpan], focus_turn: Optional[int] = None) -> List[int]:
        """Scan every eligible turn of one game (all `spans` share its board orientation) in the background.

        Eligible turns are those inside a span where the first player of the line is to move. They are
        checked in a coarse-to-fine order, starting with `focus_turn`, so the highlighted stretches of the
        timeline appear across the whole game early and then sharpen. Returns the eligible turns.
        """
        spans = list(spans)
        if not spans:
            with self._cond:
                self._span_ctxs, self._span_order, self._span_key = [], [], None
            return []
        game = spans[0].game
        moves = game.decode_moves()
        turns: List[Tuple[int, MatchSpan]] = []
        seen: Set[int] = set()
        for sp in sorted(spans, key=lambda x: x.start_turn):
            for t in range(sp.start_turn, min(sp.end_turn, game.num_turns) + 1):
                if t not in seen and _user_player_at_turn(moves, t, sp.transform.color_swap) in (
                    None,
                    self.first_player,
                ):
                    seen.add(t)
                    turns.append((t, sp))
        if len(turns) > self.MAX_SPAN_SCAN_TURNS:
            step = len(turns) / float(self.MAX_SPAN_SCAN_TURNS)
            turns = [turns[int(i * step)] for i in range(self.MAX_SPAN_SCAN_TURNS)]
        key = (game.uid, self.first_player, tuple(t for t, _sp in turns), spans[0].transform)
        with self._cond:
            if key != self._span_key:
                states = game.board_states_at_turns([t for t, _sp in turns])
                ctxs: List[BaseGameContext] = []
                for i, (t, sp) in enumerate(turns):
                    gb, gw = states.get(t, (game.init_b, game.init_w))
                    ub, uw = sp.transform.map_game_bitboards_to_user(gb, gw)
                    ctxs.append(
                        BaseGameContext(
                            ctx_id=-1 - i,
                            span=sp,
                            turn=t,
                            initial_player=self.first_player,
                            board_b=ub,
                            board_w=uw,
                            komi=clamp_katago_komi(-game.komi if sp.transform.color_swap else game.komi),
                            rules=BaseEngine.get_rules(game.rules),
                        )
                    )
                self._span_ctxs = ctxs
                self._span_key = key
            n = len(self._span_ctxs)
            # Coarse-to-fine: ends first, then repeatedly the middle of every gap.
            order: List[int] = []
            if n:
                order = [0] + ([n - 1] if n > 1 else [])
                gaps = [(0, n - 1)]
                while gaps:
                    nxt = []
                    for lo, hi in gaps:
                        if hi - lo > 1:
                            mid = (lo + hi) // 2
                            order.append(mid)
                            nxt += [(lo, mid), (mid, hi)]
                    gaps = nxt
            if focus_turn is not None and n:
                near = min(range(n), key=lambda i: abs(self._span_ctxs[i].turn - int(focus_turn)))
                order = [near] + [i for i in order if i != near]
            self._span_order = order
            self._span_dirty = True
            self._cond.notify_all()
            return [c.turn for c in self._span_ctxs]

    def span_for_scan_turn(self, turn: int) -> Optional[MatchSpan]:
        with self._lock:
            for ctx in self._span_ctxs:
                if ctx.turn == int(turn):
                    return ctx.span
        return None

    def span_status(self) -> Dict[int, str]:
        """`{turn: 'ok' | 'fail' | 'pending'}` for the scanned game against the line on screen."""
        with self._lock:
            seq_key: SeqKey = tuple(self.full_seq[: self.cursor])
            tol = self.params.max_line_points_lost
            out: Dict[int, str] = {}
            for ctx in self._span_ctxs:
                st, _ent, _step = self._classify_ctx_unlocked(ctx, seq_key, tol)
                out[ctx.turn] = "ok" if st == _GAME_PASSED else ("fail" if st == _GAME_FAILED else "pending")
            return out

    def _enqueue_span_jobs_unlocked(self) -> int:
        """Queue the next evaluations the timeline scan needs, ahead of BFS precompute."""
        if (self.engine is None and self.query_fn is None) or self._paused or not self._span_ctxs:
            return 0
        seq_key: SeqKey = tuple(self.full_seq[: self.cursor])
        tol = self.params.max_line_points_lost
        # Timeline checks still waiting are dropped and queued afresh in priority order. Otherwise each
        # new batch would jump ahead of the ones already waiting, and the early, widely spread checks
        # (such as the far end of the stretch) would keep being pushed back.
        if any(j.is_span_scan for j in self._prefetch_jobs):
            self._prefetch_jobs = deque(j for j in self._prefetch_jobs if not j.is_span_scan)
        queued = (
            {(j.board_key, j.seq_key) for j in self._pending_jobs}
            | {(j.board_key, j.seq_key) for _t, _g, j in self._in_flight.values()}
            | {(j.board_key, j.seq_key) for j in self._prefetch_jobs}
            | {(j.board_key, j.seq_key) for _t, _g, j in self._prefetch_in_flight.values()}
        )
        room = max(1, 2 * int(self.params.max_in_flight))
        new_jobs: List[_EvalJob] = []
        # The turn under the slider first: once the line holds there, evaluate the candidate moves shown
        # on the board for that turn, so their losses appear like they do for a listed position.
        if self._span_order and room > 0:
            fctx = self._span_ctxs[self._span_order[0]]
            f_st, f_ent, _f_step = self._classify_ctx_unlocked(fctx, seq_key, tol)
            if f_st == _GAME_PASSED and f_ent is not None:
                nxt_p = self.first_player if not seq_key else opposite_player(seq_key[-1][0])
                for coord in self._shown_local_coords:
                    child_key: SeqKey = (*seq_key, (nxt_p, coord))
                    ckey = (fctx.board_key, child_key)
                    if ckey in queued or self.eval_cache.contains(ckey):
                        continue
                    if replay_seq_on_board(fctx.board_b, fctx.board_w, child_key) is None:
                        self.eval_cache.put(ckey, None)
                        continue
                    queued.add(ckey)
                    new_jobs.append(
                        _EvalJob(
                            epoch=self._context_epoch,
                            board_key=fctx.board_key,
                            base_b=fctx.board_b,
                            base_w=fctx.board_w,
                            initial_player=fctx.initial_player,
                            komi=fctx.komi,
                            rules=fctx.rules,
                            seq_key=child_key,
                            parent_score_black=f_ent.score_lead_black,
                            parent_cum_loss=f_ent.cumulative_loss,
                            last_move_player=nxt_p,
                            is_speculative_cand=True,
                            is_prefetch=True,
                            is_span_scan=True,
                        )
                    )
        for idx in self._span_order:
            if len(new_jobs) >= room:
                break
            ctx = self._span_ctxs[idx]
            st, _ent, step = self._classify_ctx_unlocked(ctx, seq_key, tol)
            if st != _GAME_PENDING or step is None:
                continue
            miss_seq, p_score_b, p_cum_loss, last_p, is_confirm = step
            if (ctx.board_key, miss_seq) in queued:
                continue
            queued.add((ctx.board_key, miss_seq))
            new_jobs.append(
                _EvalJob(
                    epoch=self._context_epoch,
                    board_key=ctx.board_key,
                    base_b=ctx.board_b,
                    base_w=ctx.board_w,
                    initial_player=ctx.initial_player,
                    komi=ctx.komi,
                    rules=ctx.rules,
                    seq_key=miss_seq,
                    parent_score_black=p_score_b,
                    parent_cum_loss=p_cum_loss,
                    last_move_player=last_p,
                    is_prefetch=True,
                    is_boundary_confirm=is_confirm,
                    is_span_scan=True,
                )
            )
        for job in reversed(new_jobs):
            self._prefetch_jobs.appendleft(job)
        return len(new_jobs)

    def snapshot(self) -> ExplorerSnapshot:
        with self._lock:
            return self._build_snapshot_unlocked()

    def candidate_details_for_game_turn(
        self,
        span: MatchSpan,
        turn: int,
        seq: Sequence[SeqStep],
        candidate_coords: Sequence[Coord],
    ) -> Dict[Coord, Optional[CandidateGameDetail]]:
        """Return `{coord: CandidateGameDetail | None}` for `span @ turn` in User Space."""
        game = span.game
        gb, gw = game.board_state_at(turn)
        ub, uw = span.transform.map_game_bitboards_to_user(gb, gw)
        raw_komi = -game.komi if span.transform.color_swap else game.komi
        komi = clamp_katago_komi(raw_komi)
        rules = BaseEngine.get_rules(game.rules)
        bkey = make_board_key(ub, uw, self.first_player, komi, rules)

        seq_key: SeqKey = tuple(seq)
        nxt_p = self.first_player if not seq_key else opposite_player(seq_key[-1][0])

        prefix_scores: List[float] = []
        parent_ent: Optional[NodeEvalCacheEntry] = None
        chain_ready = True
        for plen in range(len(seq_key) + 1):
            has_p, pent = self.eval_cache.get((bkey, seq_key[:plen]))
            if not has_p or pent is None:
                chain_ready = False
                break
            prefix_scores.append(pent.score_lead_black)
            if plen == len(seq_key):
                parent_ent = pent

        replayed_cur = replay_seq_on_board(ub, uw, seq_key)
        occ_cur = (replayed_cur[0] | replayed_cur[1]) if replayed_cur is not None else FULL_BOARD_MASK

        out: Dict[Coord, Optional[CandidateGameDetail]] = {}
        seq_players = [pl for pl, _c in seq_key]
        for coord in candidate_coords:
            bit = BIT[coord[1] * BOARD_SIZE + coord[0]]
            if replayed_cur is None or (occ_cur & bit):
                out[coord] = CandidateGameDetail(float("inf"), float("inf"), ())
                continue
            child_key: SeqKey = (*seq_key, (nxt_p, coord))
            has_c, cent = self.eval_cache.get((bkey, child_key))
            if not has_c or not chain_ready:
                out[coord] = None
            elif cent is None:
                out[coord] = CandidateGameDetail(float("inf"), float("inf"), ())
            else:
                cum_l, step_l = compute_minimax_path_loss(
                    [*prefix_scores, cent.score_lead_black],
                    [*seq_players, nxt_p],
                )
                pv_from_parent = parent_ent.child_pvs.get(coord, ()) if parent_ent is not None else ()
                pv_from_child = (coord, *cent.best_pv) if cent.best_pv else (coord,)
                ext_pv = self.eval_cache.get_extended_pv((bkey, seq_key, coord))
                best_branch = max((ext_pv, pv_from_child, pv_from_parent), key=len)
                out[coord] = CandidateGameDetail(
                    step_loss=step_l,
                    cumulative_loss=max(cent.cumulative_loss, cum_l),
                    pv_coords=best_branch,
                )
        return out

    def request_hover_pv(
        self,
        span: MatchSpan,
        turn: int,
        seq: Sequence[SeqStep],
        coord: Coord,
        target_len: int = 12,
    ) -> None:
        """Asynchronously extend `(span, turn, seq, coord)`'s PV up to `target_len` moves (whole board)."""
        t_len = max(1, min(40, int(target_len)))
        if t_len <= 1 or (self.engine is None and self.query_fn is None):
            return

        cur_det = self.candidate_details_for_game_turn(span, turn, seq, [coord]).get(coord)
        if cur_det is None or math.isinf(cur_det.cumulative_loss) or len(cur_det.pv_coords) >= t_len:
            return

        game = span.game
        gb, gw = game.board_state_at(turn)
        ub, uw = span.transform.map_game_bitboards_to_user(gb, gw)
        raw_komi = -game.komi if span.transform.color_swap else game.komi
        komi = clamp_katago_komi(raw_komi)
        rules = BaseEngine.get_rules(game.rules)
        bkey = make_board_key(ub, uw, self.first_player, komi, rules)
        seq_key: SeqKey = tuple(seq)
        inflight_key = (bkey, seq_key, coord, t_len)

        with self._lock:
            if self._closed or self._paused or inflight_key in self._hover_pv_inflight:
                return
            self._hover_pv_inflight.add(inflight_key)

        seed_pv = list(cur_det.pv_coords) if cur_det.pv_coords else [coord]

        def _step_extend(pv_so_far: List[Coord], hops_left: int) -> None:
            with self._lock:
                if self._closed or self._paused:
                    self._hover_pv_inflight.discard(inflight_key)
                    return

            # Build full move list from `ub, uw` (`seq` + `pv_so_far`)
            moves_seq: List[SeqStep] = list(seq_key)
            nxt_p = self.first_player if not moves_seq else opposite_player(moves_seq[-1][0])
            for pvc in pv_so_far:
                moves_seq.append((nxt_p, pvc))
                nxt_p = opposite_player(nxt_p)

            if replay_seq_on_board(ub, uw, moves_seq) is None:
                with self._lock:
                    self._hover_pv_inflight.discard(inflight_key)
                return

            with self._lock:
                self._query_counter += 1
                qid = f"JOSEKI_HPV:{self._session_id}:{self._query_counter}"

            base_prio = int(getattr(self.engine, "base_priority", 0)) if self.engine is not None else 0
            q = build_rollout_katago_query(
                base_b=ub,
                base_w=uw,
                initial_player=self.first_player,
                moves_played=[(pl, coord_to_gtp(c)) for pl, c in moves_seq],
                komi=komi,
                rules=rules,
                max_visits=max(24, int(self.params.eval_visits)),
                wide_root_noise=0.0,
                max_time_per_query=10.0,
                query_id=qid,
                priority=base_prio + 1,
                include_policy=False,
            )

            def _on_res(analysis: Dict[str, Any], partial: bool = False) -> None:
                if partial or analysis.get("isDuringSearch", False):
                    return
                rmoves = sorted(
                    list(analysis.get("moveInfos") or []),
                    key=lambda d: (d.get("order", 999), -int(d.get("visits", 0))),
                )
                added_coords: List[Coord] = []
                if rmoves:
                    top_d = rmoves[0]
                    raw_tail = top_d.get("pv")
                    if isinstance(raw_tail, list) and raw_tail:
                        for pm in raw_tail:
                            pc = gtp_to_coord(str(pm))
                            if pc is None:
                                break
                            added_coords.append(pc)
                    else:
                        pc0 = gtp_to_coord(str(top_d.get("move", "")))
                        if pc0 is not None:
                            added_coords.append(pc0)

                # Validate legality step-by-step on the board
                valid_ext = list(pv_so_far)
                test_seq = list(moves_seq)
                cur_pl = nxt_p
                for ac in added_coords:
                    if len(valid_ext) >= t_len:
                        break
                    if replay_seq_on_board(ub, uw, [*test_seq, (cur_pl, ac)]) is None:
                        break
                    valid_ext.append(ac)
                    test_seq.append((cur_pl, ac))
                    cur_pl = opposite_player(cur_pl)

                if len(valid_ext) > len(pv_so_far):
                    self.eval_cache.put_extended_pv((bkey, seq_key, coord), tuple(valid_ext))
                    if self.on_update is not None:
                        try:
                            self.on_update(self.snapshot())
                        except Exception:
                            pass

                if len(valid_ext) < t_len and len(valid_ext) > len(pv_so_far) and hops_left > 1:
                    _step_extend(valid_ext, hops_left - 1)
                else:
                    with self._lock:
                        self._hover_pv_inflight.discard(inflight_key)

            def _on_err(_e: Any = None) -> None:
                with self._lock:
                    self._hover_pv_inflight.discard(inflight_key)

            try:
                if self.query_fn is not None:
                    self.query_fn(q, _on_res, _on_err)
                else:
                    self.engine.send_query(q, _on_res, _on_err)
            except Exception:
                _on_err()

        _step_extend(seed_pv, hops_left=max(2, (t_len // 3) + 2))

    def candidate_losses_for_game_turn(
        self,
        span: MatchSpan,
        turn: int,
        seq: Sequence[SeqStep],
        candidate_coords: Sequence[Coord],
    ) -> Dict[Coord, Optional[Tuple[float, float]]]:
        """Return `{coord: (step_loss, cumulative_loss) | None}` for `span @ turn` in User Space."""
        details = self.candidate_details_for_game_turn(span, turn, seq, candidate_coords)
        return {c: (None if det is None else (det.step_loss, det.cumulative_loss)) for c, det in details.items()}

    # --- Streaming Pool Classification & Snapshot Calculation ---

    def _classify_ctx_unlocked(
        self,
        ctx: BaseGameContext,
        seq_key: SeqKey,
        tol: float,
    ) -> Tuple[str, Optional[NodeEvalCacheEntry], Optional[Tuple[SeqKey, float, float, Optional[str], bool]]]:
        """Classify `ctx` along `() .. seq_key` from `eval_cache` with uncertainty-band early stopping.

        Only positions whose `cumulative_loss` falls inside `[tol - margin, tol + margin]` need full
        `eval_visits` boundary confirmation; clearly safe (`< tol - margin`) or clearly busted (`> tol + margin`)
        lines resolve immediately at `fast_eval_visits`!
        """
        has_engine = self.engine is not None or self.query_fn is not None
        margin = max(0.0, float(self.params.uncertainty_margin))
        confirm_vis = max(2, int(self.params.eval_visits))
        fast_vis = max(2, min(confirm_vis, int(self.params.fast_eval_visits)))

        has_root, root_ent = self.eval_cache.get((ctx.board_key, ()))
        if not has_root:
            return (_GAME_PENDING, None, ((), 0.0, 0.0, None, False))
        if root_ent is None or not root_ent.is_viable_at_root(self.mask_bb):
            return (_GAME_FAILED, None, None)

        if not seq_key:
            # At Depth 0 (Joseki Head), require at least ONE local move inside `mask_bb` to be viable (`<= tol`)
            # so games where an urgent fight elsewhere makes EVERY local move a >2.0pt blunder are filtered out!
            if self.mask_bb and has_engine and (root_ent.mcts_coords or root_ent.policy_arr is not None):
                in_cands, _ = root_ent.split_nominated_for_mask(self.mask_bb)
                if not in_cands:
                    return (_GAME_FAILED, None, None)

                # Pass immediately if any already-evaluated local move in `mask_bb` is confirmed `<= tol`
                pending_confirm_c: Optional[Coord] = None
                for c in in_cands:
                    c_seq: SeqKey = ((ctx.initial_player, c),)
                    has_c, cent = self.eval_cache.get((ctx.board_key, c_seq))
                    if not has_c or cent is None:
                        continue
                    in_band = margin > 0.0 and (tol - margin < cent.cumulative_loss <= tol + margin)
                    if in_band and cent.visits_run < confirm_vis and confirm_vis > fast_vis:
                        if pending_confirm_c is None:
                            pending_confirm_c = c
                        continue
                    if cent.cumulative_loss <= tol:
                        return (_GAME_PASSED, root_ent, None)

                if pending_confirm_c is not None:
                    return (
                        _GAME_PENDING,
                        None,
                        (
                            ((ctx.initial_player, pending_confirm_c),),
                            root_ent.score_lead_black,
                            0.0,
                            ctx.initial_player,
                            True,
                        ),
                    )

                # Probe up to top-2 local moves for this game before declaring no viable local move exists
                first_loss: Optional[float] = None
                for idx_c, c in enumerate(in_cands[:2]):
                    if idx_c == 1 and first_loss is not None and first_loss > tol + 2.5:
                        break  # #1 local move already lost >4.5pt (big fight elsewhere) — skip #2 probe!
                    c_seq = ((ctx.initial_player, c),)
                    has_c, cent = self.eval_cache.get((ctx.board_key, c_seq))
                    if not has_c:
                        if replay_seq_on_board(ctx.board_b, ctx.board_w, c_seq) is None:
                            self.eval_cache.put((ctx.board_key, c_seq), None)
                            continue
                        return (
                            _GAME_PENDING,
                            None,
                            (c_seq, root_ent.score_lead_black, 0.0, ctx.initial_player, False),
                        )
                    if idx_c == 0 and cent is not None:
                        first_loss = cent.cumulative_loss

                return (_GAME_FAILED, None, None)

            return (_GAME_PASSED, root_ent, None)

        # A game only belongs to a deeper line if it already belonged to the Joseki Head (Depth 0).
        # Without this gate, games rejected at Depth 0 re-entered as soon as a move was played and,
        # sorting higher, displaced the games the candidate's surviving-game count was computed from.
        head_st, _head_ent, head_step = self._classify_ctx_unlocked(ctx, (), tol)
        if head_st != _GAME_PASSED:
            return (head_st, None, head_step)

        prev_ent = root_ent
        for plen in range(1, len(seq_key) + 1):
            cur_key = seq_key[:plen]
            is_tip = plen == len(seq_key)
            last_p = cur_key[-1][0]
            has_cur, cur_ent = self.eval_cache.get((ctx.board_key, cur_key))
            if not has_cur:
                replayed = replay_seq_on_board(ctx.board_b, ctx.board_w, cur_key)
                if replayed is None:
                    self.eval_cache.put((ctx.board_key, cur_key), None)
                    return (_GAME_FAILED, None, None)
                return (
                    _GAME_PENDING,
                    None,
                    (cur_key, prev_ent.score_lead_black, prev_ent.cumulative_loss, last_p, False),
                )

            if cur_ent is None:
                return (_GAME_FAILED, None, None)

            # 1. Clearly beyond `tol + margin` -> reject immediately without confirmation visits!
            if cur_ent.cumulative_loss > tol + margin:
                return (_GAME_FAILED, None, None)

            # 2. Inside uncertainty band `[tol - margin, tol + margin]` and not yet confirmed at `confirm_vis`:
            #    only run deeper `confirm_vis` when `confirm_vis > fast_vis`!
            in_uncertainty_band = margin > 0.0 and (tol - margin < cur_ent.cumulative_loss <= tol + margin)
            if has_engine and in_uncertainty_band and cur_ent.visits_run < confirm_vis and confirm_vis > fast_vis:
                return (
                    _GAME_PENDING,
                    None,
                    (cur_key, prev_ent.score_lead_black, prev_ent.cumulative_loss, last_p, True),
                )

            if cur_ent.cumulative_loss > tol:
                return (_GAME_FAILED, None, None)

            # 3. Confidently `<= tol`: ensure active-line plies have at least `fast_vis` root `moveInfos` expanded!
            if not cur_ent.has_root_moves and has_engine:
                if self.params.require_root_on_line and not is_tip:
                    return (
                        _GAME_PENDING,
                        None,
                        (cur_key, prev_ent.score_lead_black, prev_ent.cumulative_loss, last_p, False),
                    )
                if is_tip:
                    return (
                        _GAME_PASSED,
                        cur_ent,
                        (cur_key, prev_ent.score_lead_black, prev_ent.cumulative_loss, last_p, False),
                    )

            prev_ent = cur_ent

        return (_GAME_PASSED, prev_ent, None)

    def _scan_sorted_pool_unlocked(
        self,
        seq_key: SeqKey,
        tol: float,
    ) -> Tuple[
        List[Tuple[int, IndexedGame, List[Tuple[BaseGameContext, NodeEvalCacheEntry, float]]]],
        List[Tuple[BaseGameContext, Tuple[SeqKey, float, float, Optional[str]]]],
        int,
    ]:
        """Walk `_ordered_turn_candidates` in strict per-turn `Sort By` order to fill `max_games` surviving games.

        Crucially, an opening turn `T3` of a game whose endgame turn `T195` failed KataGo NEVER
        inherits `T195`'s rank — `T3` stays down at its own turn-score position in `_ordered_turn_candidates`.
        """
        target_games = max(1, int(self.params.max_games))
        scan_cap = max(target_games * 6, int(self.params.max_scan_games) * 2)
        overscan = max(6, int(self.params.max_in_flight) * 2)

        passed_by_guid: Dict[int, List[Tuple[BaseGameContext, NodeEvalCacheEntry, float]]] = {}
        passed_guids_order: List[int] = []
        game_by_guid: Dict[int, IndexedGame] = {}
        pending_guids: Set[int] = set()
        frontier_steps: List[Tuple[BaseGameContext, Tuple[SeqKey, float, float, Optional[str]]]] = []
        scanned_guids: Set[int] = set()

        for ctx, t_score in self._ordered_turn_candidates:
            guid = ctx.span.game.uid
            if len(passed_guids_order) >= target_games and not pending_guids and guid not in passed_by_guid:
                break
            if len(scanned_guids) >= scan_cap and len(passed_guids_order) > 0 and guid not in passed_by_guid:
                break
            if len(scanned_guids) >= scan_cap * 2:
                break

            frontier_full = len(passed_guids_order) + len(pending_guids) >= target_games + overscan
            if frontier_full and guid not in passed_by_guid and guid not in pending_guids:
                if len(passed_guids_order) >= target_games:
                    break
                # Frontier is full of newly-added pending games, so do NOT enqueue more uncached games yet —
                # keep scanning already-cached save-state entries so saved games display immediately!
                if not self.eval_cache.contains((ctx.board_key, ())):
                    continue

            scanned_guids.add(guid)
            st, ent, needed_step = self._classify_ctx_unlocked(ctx, seq_key, tol)

            if st == _GAME_PASSED and ent is not None:
                if guid not in passed_by_guid:
                    if len(passed_guids_order) >= target_games and not pending_guids:
                        continue
                    passed_by_guid[guid] = []
                    passed_guids_order.append(guid)
                    game_by_guid[guid] = ctx.span.game
                    pending_guids.discard(guid)
                passed_by_guid[guid].append((ctx, ent, t_score))
                if needed_step is not None and len(passed_guids_order) <= target_games:
                    frontier_steps.append((ctx, needed_step))
            elif st == _GAME_PENDING and needed_step is not None:
                if guid in passed_by_guid or guid in pending_guids:
                    frontier_steps.append((ctx, needed_step))
                elif not frontier_full:
                    pending_guids.add(guid)
                    frontier_steps.append((ctx, needed_step))

        top_guids = passed_guids_order[:target_games]

        # Other sampled positions of the games that made the list. The walk above stops once enough games are
        # found, so with a phase-weighted sort (where a game's later turns score far lower than its first)
        # those later turns were never reached and every game showed a single moment.
        for guid in top_guids:
            have = {id(c) for c, _e, _s in passed_by_guid[guid]}
            for ctx, t_score in self._turns_by_guid.get(guid, ()):
                if id(ctx) in have:
                    continue
                st, ent, needed_step = self._classify_ctx_unlocked(ctx, seq_key, tol)
                if st == _GAME_PASSED and ent is not None:
                    passed_by_guid[guid].append((ctx, ent, t_score))
                if needed_step is not None and st in (_GAME_PASSED, _GAME_PENDING):
                    frontier_steps.append((ctx, needed_step))

        passed_games = [(guid, game_by_guid[guid], passed_by_guid[guid]) for guid in top_guids]
        return passed_games, frontier_steps, len(scanned_guids)

    def _nominated_candidate_coords_unlocked(
        self,
        seq_key: SeqKey,
        surviving: Sequence[Tuple[BaseGameContext, NodeEvalCacheEntry]],
    ) -> Tuple[List[Coord], List[Coord]]:
        """Return `(inside_mask_coords, outside_mask_coords)` to evaluate across surviving games."""
        inside_votes: Dict[Coord, float] = {}
        outside_votes: Dict[Coord, float] = {}
        outside_game_uids: Dict[Coord, Set[int]] = {}
        parent_unique_games = len({ctx.span.game.uid for ctx, _ent in surviving})
        allow_outside_followups = bool(seq_key) and parent_unique_games >= max(1, int(self.params.min_outside_games))

        for ctx, ent in surviving:
            in_list, out_list = ent.split_nominated_for_mask(self.mask_bb)
            for rank_idx, coord in enumerate(in_list):
                inside_votes[coord] = inside_votes.get(coord, 0.0) + (1.0 / (1.0 + 0.35 * rank_idx))

            if allow_outside_followups:
                guid = ctx.span.game.uid
                for rank_idx, coord in enumerate(out_list):
                    outside_votes[coord] = outside_votes.get(coord, 0.0) + (1.0 / (1.0 + 0.35 * rank_idx))
                    outside_game_uids.setdefault(coord, set()).add(guid)

        ranked_in = [
            c for c, _v in sorted(inside_votes.items(), key=lambda kv: -kv[1])[: self.params.max_candidates_shown]
        ]
        ranked_out = [
            c
            for c, _v in sorted(
                outside_votes.items(),
                key=lambda kv: (-len(outside_game_uids.get(kv[0], ())), -kv[1]),
            )[: self.params.max_outside_candidates]
        ]
        return ranked_in, ranked_out

    def _build_snapshot_unlocked(self) -> ExplorerSnapshot:
        seq_key: SeqKey = tuple(self.full_seq[: self.cursor])
        tol = self.params.max_line_points_lost
        target_games = max(1, int(self.params.max_games))
        total_pool_games = len(self._ordered_game_spans)

        passed_games, _frontier, scanned = self._scan_sorted_pool_unlocked(seq_key, tol)

        matched_games: List[MatchedExplorerGame] = []
        surviving: List[Tuple[BaseGameContext, NodeEvalCacheEntry]] = []

        use_turn_scores = self._has_explicit_sort_config and self.sort_config.uses_turn_specific_signals
        vt_by_ctx: Dict[int, ValidGameTurn] = {}
        for _guid, game_obj, ctx_entries in passed_games:
            scored_turns: List[Tuple[float, ValidGameTurn]] = []
            for ctx, ent, t_score in ctx_entries:
                vt = ValidGameTurn(span=ctx.span, turn=ctx.turn, line_loss=ent.cumulative_loss, ctx_id=ctx.ctx_id)
                vt_by_ctx[id(ctx)] = vt
                scored_turns.append((t_score, vt))
                surviving.append((ctx, ent))
            if use_turn_scores:
                scored_turns.sort(key=lambda item: (-item[0], item[1].line_loss, item[1].turn))
            else:
                scored_turns.sort(key=lambda item: (item[1].turn, item[1].line_loss))
            matched_games.append(MatchedExplorerGame(game=game_obj, valid_turns=[vt for _sc, vt in scored_turns]))

        # At initial Depth 0 before baseline queries return, show the top pending `(game, turn)` states
        # in exact `_ordered_turn_candidates` order so Frame 1 already shows the #1 matching turn!
        if not seq_key and len(matched_games) < target_games and self._ordered_turn_candidates:
            by_placeholder_guid: Dict[int, List[ValidGameTurn]] = {}
            placeholder_order: List[Tuple[int, IndexedGame]] = []
            already_shown = {mg.game.uid for mg in matched_games}
            for ctx, _t_sc in self._ordered_turn_candidates:
                guid = ctx.span.game.uid
                if guid in already_shown:
                    continue
                if guid not in by_placeholder_guid and len(matched_games) + len(placeholder_order) >= target_games:
                    break
                has_r, _r_ent = self.eval_cache.get((ctx.board_key, ()))
                if not has_r:
                    if guid not in by_placeholder_guid:
                        by_placeholder_guid[guid] = []
                        placeholder_order.append((guid, ctx.span.game))
                    by_placeholder_guid[guid].append(
                        ValidGameTurn(span=ctx.span, turn=ctx.turn, line_loss=0.0, ctx_id=ctx.ctx_id)
                    )
            for guid, g_obj in placeholder_order:
                matched_games.append(MatchedExplorerGame(game=g_obj, valid_turns=by_placeholder_guid[guid]))

        # Compute exact unique surviving-game counts for each candidate next move!
        nxt_player = self.first_player if not seq_key else opposite_player(seq_key[-1][0])
        in_coords, out_coords = self._nominated_candidate_coords_unlocked(seq_key, surviving)
        parent_unique_game_uids = {ctx.span.game.uid for ctx, _ent in surviving}
        total_parent_games = len(parent_unique_game_uids)
        min_out = max(1, int(self.params.min_outside_games))

        candidates: List[CandidateContinuation] = []
        cand_eval_pairs = 0
        cand_total_pairs = 0

        for is_in_reg, coord_list in ((True, in_coords), (False, out_coords)):
            for coord in coord_list:
                child_key: SeqKey = (*seq_key, (nxt_player, coord))
                games_passing: Set[int] = set()
                games_evaluated: Set[int] = set()
                for ctx, _ent in surviving:
                    guid = ctx.span.game.uid
                    has_c, cent = self.eval_cache.get((ctx.board_key, child_key))
                    if has_c:
                        games_evaluated.add(guid)
                        if cent is not None and cent.cumulative_loss <= tol:
                            games_passing.add(guid)
                        if is_in_reg and cent is not None:
                            vt_c = vt_by_ctx.get(id(ctx))
                            if vt_c is not None and (
                                vt_c.best_local_loss is None or cent.cumulative_loss < vt_c.best_local_loss
                            ):
                                vt_c.best_local_loss = cent.cumulative_loss

                if is_in_reg:
                    cand_total_pairs += total_parent_games
                    cand_eval_pairs += len(games_evaluated)

                if not is_in_reg and len(games_passing) < min_out:
                    continue

                candidates.append(
                    CandidateContinuation(
                        player=nxt_player,
                        coord=coord,
                        move_gtp=coord_to_gtp(coord),
                        surviving_games=len(games_passing),
                        evaluated_games=len(games_evaluated),
                        total_parent_games=total_parent_games,
                        in_region=is_in_reg,
                    )
                )

        candidates.sort(key=lambda c: (-c.surviving_games, 0 if c.in_region else 1, c.move_gtp))
        self._shown_local_coords = [c.coord for c in candidates if c.in_region]

        busy = bool(self._pending_jobs or self._in_flight)
        pf_busy = bool(self._prefetch_jobs or self._prefetch_in_flight)
        eff_bfs = self._effective_bfs_depth_unlocked()
        active_bfs_layer = self._bfs_active_layer if (not busy and pf_busy and eff_bfs > 0) else 0
        goal_games = min(target_games, max(1, total_pool_games))
        if not self._ordered_game_spans:
            progress = 0.0
            status = "No matching games found — adjust pattern or rank filter in Tab 1."
        elif not busy:
            progress = 1.0
            bfs_tag = ""
            if active_bfs_layer > 0 and eff_bfs > 1:
                bfs_tag = f" | BFS d={active_bfs_layer}/{eff_bfs}..."
            status = (
                f"Showing {len(matched_games)} games (from {total_pool_games:,} filtered) "
                f"with line loss <= {tol:.1f}pt.{bfs_tag}"
            )
        else:
            pool_frac = min(
                1.0,
                max(
                    len(passed_games) / max(1, goal_games),
                    scanned / max(1, min(total_pool_games, self.params.max_scan_games)),
                ),
            )
            cand_frac = (cand_eval_pairs / max(1, cand_total_pairs)) if cand_total_pairs > 0 else 0.0
            progress = min(0.98, max(0.04, 0.55 * pool_frac + 0.45 * cand_frac))
            status = (
                f"Populating top games in sort order... {len(matched_games)} matched "
                f"(from {total_pool_games:,} filtered, <= {tol:.1f}pt loss)"
            )

        return ExplorerSnapshot(
            first_player=self.first_player,
            full_seq=list(self.full_seq),
            cursor=self.cursor,
            max_line_points_lost=tol,
            matched_games=matched_games,
            candidates=candidates,
            busy=busy,
            queries_done=self._queries_done,
            queries_total=self._queries_total,
            progress_frac=progress,
            status_text=status,
            total_pool_games=total_pool_games,
            bfs_depth=eff_bfs,
            bfs_active_layer=active_bfs_layer,
            bfs_progress_frac=self._bfs_progress_unlocked(busy, pf_busy),
        )

    # --- Background KataGo Evaluation Scheduler ---

    _BFS_MAX_BATCH = 64

    def _reset_bfs_progress_unlocked(self) -> None:
        self._bfs_frac = 0.0
        self._bfs_layer = 0
        self._bfs_layer_done = 0
        self._bfs_layer_total = 0
        self._bfs_layer_truncated = False

    def _note_bfs_batch_unlocked(self, layer: int, added: int) -> None:
        if layer != self._bfs_layer:
            self._bfs_layer = layer
            self._bfs_layer_done = 0
            self._bfs_layer_total = 0
        self._bfs_layer_total += added
        self._bfs_layer_truncated = added >= self._BFS_MAX_BATCH

    def _bfs_progress_unlocked(self, busy: bool, pf_busy: bool) -> float:
        """Estimated fraction of the whole BFS precompute (`1 .. bfs_depth` layers) finished for the line on screen.

        The tree is discovered while it is searched, so the total is not known up front: each layer is
        worth `1 / bfs_depth` and the bar never moves backwards when a layer turns out larger than expected.
        """
        eff = self._effective_bfs_depth_unlocked()
        if eff <= 0 or (self.engine is None and self.query_fn is None) or not self._ordered_game_spans:
            return 0.0
        if self._paused:
            return self._bfs_frac
        if not busy and not pf_busy:
            return 1.0
        if self._bfs_layer > 0:
            denom = self._bfs_layer_total + (self._BFS_MAX_BATCH if self._bfs_layer_truncated else 0)
            within = min(1.0, self._bfs_layer_done / max(1, denom))
            frac = (min(self._bfs_layer, eff) - 1 + within) / eff
            self._bfs_frac = max(self._bfs_frac, min(0.99, frac))
        return min(0.99, self._bfs_frac)

    def _cancel_qids(self, qids: Sequence[str]) -> None:
        if not qids or self.engine is None:
            return
        term = getattr(self.engine, "terminate_query", None)
        if callable(term):
            for qid in qids:
                try:
                    term(qid)
                except Exception:
                    pass

    def _schedule_evaluations_for_current_state(self) -> None:
        snap: Optional[ExplorerSnapshot] = None
        stale_prefetch_qids: List[str] = []
        with self._cond:
            new_target: SeqKey = tuple(self.full_seq[: self.cursor])
            self._pending_jobs.clear()
            self._prefetch_jobs.clear()
            if self._paused:
                self._queries_done = 0
                self._queries_total = 0
                snap = self._build_snapshot_unlocked()
                self._cond.notify_all()
            else:
                # Promote in-flight prefetch jobs that match `new_target` (or its children) into foreground `_in_flight`;
                # cancel prefetch jobs for unchosen sibling branches so GPU threads pivot immediately!
                self._span_dirty = True
                for pqid, (pts, pgen, pjob) in list(self._prefetch_in_flight.items()):
                    if (
                        not pjob.is_span_scan
                        and len(pjob.seq_key) >= len(new_target)
                        and pjob.seq_key[: len(new_target)] == new_target
                    ):
                        pjob.is_prefetch = False
                        self._prefetch_in_flight.pop(pqid, None)
                        self._in_flight[pqid] = (pts, pgen, pjob)
                    else:
                        self._prefetch_in_flight.pop(pqid, None)
                        stale_prefetch_qids.append(pqid)

                self._queries_done = 0
                self._queries_total = len(self._in_flight)
                self._bfs_active_layer = 0
                self._reset_bfs_progress_unlocked()
                self._enqueue_needed_jobs_unlocked()
                if not self._pending_jobs and not self._in_flight and self._effective_bfs_depth_unlocked() > 0:
                    self._enqueue_depth1_prefetch_unlocked()
                snap = self._build_snapshot_unlocked()
                self._cond.notify_all()
        if stale_prefetch_qids:
            self._cancel_qids(stale_prefetch_qids)
        if snap is not None and self.on_update is not None:
            self.on_update(snap)

    def _enqueue_needed_jobs_unlocked(self) -> int:
        """Queue missing `(board_key, seq)` evaluations for the rolling top-`max_games` pool & candidates."""
        if (self.engine is None and self.query_fn is None) or self._paused:
            return 0

        epoch = self._context_epoch
        target_seq: SeqKey = tuple(self.full_seq[: self.cursor])
        tol = self.params.max_line_points_lost
        queued_keys: Set[Tuple[BoardKey, SeqKey]] = {(j.board_key, j.seq_key) for j in self._pending_jobs} | {
            (j.board_key, j.seq_key) for _t, _g, j in self._in_flight.values()
        }
        added = 0

        passed_games, frontier_steps, _scanned = self._scan_sorted_pool_unlocked(target_seq, tol)

        # 1. Queue prefix / tip evaluations needed to fill or expand the top `max_games` surviving games!
        for ctx, (miss_seq, p_score_b, p_cum_loss, last_p, is_confirm) in frontier_steps:
            bkey = (ctx.board_key, miss_seq)
            if bkey in queued_keys:
                continue
            self._pending_jobs.append(
                _EvalJob(
                    epoch=epoch,
                    board_key=ctx.board_key,
                    base_b=ctx.board_b,
                    base_w=ctx.board_w,
                    initial_player=ctx.initial_player,
                    komi=ctx.komi,
                    rules=ctx.rules,
                    seq_key=miss_seq,
                    parent_score_black=p_score_b,
                    parent_cum_loss=p_cum_loss,
                    last_move_player=last_p,
                    is_boundary_confirm=is_confirm,
                )
            )
            queued_keys.add(bkey)
            added += 1

        # 2. Evaluate nominated candidate next moves across the confirmed surviving games!
        surviving_eval: List[Tuple[BaseGameContext, NodeEvalCacheEntry]] = []
        for _guid, _g, ctx_entries in passed_games:
            for ctx, ent, _tsc in ctx_entries:
                surviving_eval.append((ctx, ent))

        if surviving_eval:
            nxt_p = self.first_player if not target_seq else opposite_player(target_seq[-1][0])
            in_coords, out_coords = self._nominated_candidate_coords_unlocked(target_seq, surviving_eval)
            min_out = max(1, int(self.params.min_outside_games))
            for is_in_reg, coord_list in ((True, in_coords), (False, out_coords)):
                for coord in coord_list:
                    child_key: SeqKey = (*target_seq, (nxt_p, coord))
                    if not is_in_reg:
                        possible_guids: Set[int] = set()
                        for ctx, _pent in surviving_eval:
                            guid = ctx.span.game.uid
                            if guid in possible_guids:
                                continue
                            has_c, cent = self.eval_cache.get((ctx.board_key, child_key))
                            if has_c:
                                if cent is not None and cent.cumulative_loss <= tol:
                                    possible_guids.add(guid)
                            elif replay_seq_on_board(ctx.board_b, ctx.board_w, child_key) is not None:
                                possible_guids.add(guid)
                        if len(possible_guids) < min_out:
                            continue

                    for ctx, pent in surviving_eval:
                        ckey = (ctx.board_key, child_key)
                        if ckey in queued_keys or self.eval_cache.contains(ckey):
                            continue
                        replayed = replay_seq_on_board(ctx.board_b, ctx.board_w, child_key)
                        if replayed is None:
                            self.eval_cache.put(ckey, None)
                            continue
                        self._pending_jobs.append(
                            _EvalJob(
                                epoch=epoch,
                                board_key=ctx.board_key,
                                base_b=ctx.board_b,
                                base_w=ctx.board_w,
                                initial_player=ctx.initial_player,
                                komi=ctx.komi,
                                rules=ctx.rules,
                                seq_key=child_key,
                                parent_score_black=pent.score_lead_black,
                                parent_cum_loss=pent.cumulative_loss,
                                last_move_player=nxt_p,
                                is_speculative_cand=True,
                            )
                        )
                        queued_keys.add(ckey)
                        added += 1

        self._queries_total += added
        return added

    def _viable_child_seqs_for_parent_unlocked(
        self,
        parent_seq: SeqKey,
        tol: float,
        include_outside: bool = True,
    ) -> List[SeqKey]:
        """Return viable 1-step extensions of `parent_seq` ordered by `-surviving_games` from `eval_cache`."""
        passed_p, _fp, _sp = self._scan_sorted_pool_unlocked(parent_seq, tol)
        surv_p: List[Tuple[BaseGameContext, NodeEvalCacheEntry]] = [
            (ctx, ent) for _guid, _g, entries in passed_p for (ctx, ent, _sc) in entries
        ]
        if not surv_p:
            return []
        nxt_p = self.first_player if not parent_seq else opposite_player(parent_seq[-1][0])
        in_coords, out_coords = self._nominated_candidate_coords_unlocked(parent_seq, surv_p)
        min_out = max(1, int(self.params.min_outside_games))
        scored: List[Tuple[int, int, str, SeqKey]] = []
        for is_in_reg, coord_list in ((True, in_coords), (False, out_coords if include_outside else [])):
            for coord in coord_list:
                child_key: SeqKey = (*parent_seq, (nxt_p, coord))
                passing_guids: Set[int] = set()
                for ctx, _ent in surv_p:
                    guid = ctx.span.game.uid
                    if guid in passing_guids:
                        continue
                    has_c, cent = self.eval_cache.get((ctx.board_key, child_key))
                    if has_c and cent is not None and cent.cumulative_loss <= tol:
                        passing_guids.add(guid)
                cnt = len(passing_guids)
                if (is_in_reg and cnt > 0) or (not is_in_reg and cnt >= min_out):
                    scored.append((-cnt, 0 if is_in_reg else 1, coord_to_gtp(coord), child_key))
        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in scored]

    def _enqueue_depth1_prefetch_unlocked(self) -> int:
        """Breadth-first speculative precompute of layers `1 .. bfs_depth` rooted at `target_seq` on screen.

        Runs ONLY after the foreground loading bar completes (`not _pending_jobs and not _in_flight`):
          - If `bfs_depth <= 0` (or `enable_depth1_prefetch == False`), skips precompute completely.
          - Wave 0 stabilizes displayed games & viable candidates on `target_seq` up to `eval_visits`.
          - For each layer `d = 1 .. bfs_depth` (strictly finishing layer `d` before advancing to `d + 1`):
              1. Wave A expands full root searches & dynamic backfill games for viable layer-`d` sequences
                 in descending viability order (`-surviving_games`).
              2. Wave B evaluates immediate candidate reply counts `(step_seq + r_j)` so clicking into
                 any layer-`d` move renders its next layer instantaneously from `eval_cache`.
        """
        eff_depth = self._effective_bfs_depth_unlocked()
        if (self.engine is None and self.query_fn is None) or eff_depth <= 0 or self._paused:
            self._bfs_active_layer = 0
            return 0

        epoch = self._context_epoch
        target_seq: SeqKey = tuple(self.full_seq[: self.cursor])
        tol = self.params.max_line_points_lost
        min_out = max(1, int(self.params.min_outside_games))
        max_batch = self._BFS_MAX_BATCH
        local_only = bool(self.params.bfs_local_only)

        snap_cur = self._build_snapshot_unlocked()
        viable_cands = [c for c in snap_cur.candidates if c.surviving_games > 0]
        if not viable_cands:
            self._bfs_active_layer = 0
            return 0

        queued_keys: Set[Tuple[BoardKey, SeqKey]] = (
            {(j.board_key, j.seq_key) for j in self._pending_jobs}
            | {(j.board_key, j.seq_key) for _t, _g, j in self._in_flight.values()}
            | {(j.board_key, j.seq_key) for j in self._prefetch_jobs}
            | {(j.board_key, j.seq_key) for _t, _g, j in self._prefetch_in_flight.values()}
        )

        added = 0

        # Wave 0 (Progressive Loss Stabilization): Refine fast `10v`/`6v` evaluations on the current
        # displayed games & viable candidates up to full `eval_visits` (`24v+`) so displayed point-loss
        # numbers smoothly stabilize in the background right after the loading bar finishes!
        if self.params.enable_background_stabilize:
            confirm_vis = max(2, int(self.params.eval_visits))
            passed_cur, _fcur, _scur = self._scan_sorted_pool_unlocked(target_seq, tol)
            surv_cur: List[Tuple[BaseGameContext, NodeEvalCacheEntry]] = []
            for _guid, _g, entries_cur in passed_cur:
                for ctx, ent, _tsc in entries_cur:
                    surv_cur.append((ctx, ent))
                    if ent.visits_run < confirm_vis and (ctx.board_key, target_seq) not in queued_keys:
                        p_sc_b = 0.0
                        p_cl = 0.0
                        last_pl: Optional[str] = None
                        if target_seq:
                            last_pl = target_seq[-1][0]
                            has_p, pent = self.eval_cache.get((ctx.board_key, target_seq[:-1]))
                            if has_p and pent is not None:
                                p_sc_b = pent.score_lead_black
                                p_cl = pent.cumulative_loss
                        self._prefetch_jobs.append(
                            _EvalJob(
                                epoch=epoch,
                                board_key=ctx.board_key,
                                base_b=ctx.board_b,
                                base_w=ctx.board_w,
                                initial_player=ctx.initial_player,
                                komi=ctx.komi,
                                rules=ctx.rules,
                                seq_key=target_seq,
                                parent_score_black=p_sc_b,
                                parent_cum_loss=p_cl,
                                last_move_player=last_pl,
                                is_speculative_cand=False,
                                is_prefetch=True,
                                is_boundary_confirm=True,
                            )
                        )
                        queued_keys.add((ctx.board_key, target_seq))
                        added += 1

            for cand in viable_cands:
                step1_seq_s: SeqKey = (*target_seq, (cand.player, cand.coord))
                for ctx, pent in surv_cur:
                    skey = (ctx.board_key, step1_seq_s)
                    if skey in queued_keys:
                        continue
                    has_s, sent = self.eval_cache.get(skey)
                    if has_s and sent is not None and sent.visits_run < confirm_vis:
                        self._prefetch_jobs.append(
                            _EvalJob(
                                epoch=epoch,
                                board_key=ctx.board_key,
                                base_b=ctx.board_b,
                                base_w=ctx.board_w,
                                initial_player=ctx.initial_player,
                                komi=ctx.komi,
                                rules=ctx.rules,
                                seq_key=step1_seq_s,
                                parent_score_black=pent.score_lead_black,
                                parent_cum_loss=pent.cumulative_loss,
                                last_move_player=cand.player,
                                is_speculative_cand=False,
                                is_prefetch=True,
                                is_boundary_confirm=True,
                            )
                        )
                        queued_keys.add(skey)
                        added += 1

        parent_layer_seqs: List[SeqKey] = [target_seq]
        for layer_d in range(1, eff_depth + 1):
            if layer_d == 1:
                # Precompute stays local: tenuki candidates are still evaluated and shown for the position
                # on screen (subject to `min_outside_games`), but BFS does not expand the lines behind them.
                layer_step_seqs: List[SeqKey] = [
                    (*target_seq, (c.player, c.coord)) for c in viable_cands if c.in_region or not local_only
                ]
            else:
                layer_step_seqs = []
                for p_seq in parent_layer_seqs:
                    layer_step_seqs.extend(
                        self._viable_child_seqs_for_parent_unlocked(p_seq, tol, include_outside=not local_only)
                    )

            if not layer_step_seqs:
                self._bfs_active_layer = 0
                break

            passed_by_step: List[Tuple[SeqKey, List[Tuple[BaseGameContext, NodeEvalCacheEntry]]]] = []

            # Wave A (Breadth-First across layer `d`): Full root expansion & backfill for each viable move
            for step_seq in layer_step_seqs:
                passed_s, frontier_s, _scs = self._scan_sorted_pool_unlocked(step_seq, tol)
                surv_s: List[Tuple[BaseGameContext, NodeEvalCacheEntry]] = []
                for _guid, _g, entries_s in passed_s:
                    for ctx, ent, _tsc in entries_s:
                        if ent.has_root_moves:
                            surv_s.append((ctx, ent))
                passed_by_step.append((step_seq, surv_s))

                for ctx, (miss_seq, p_score_b, p_cum_loss, last_p, is_confirm) in frontier_s:
                    bkey = (ctx.board_key, miss_seq)
                    if bkey in queued_keys:
                        continue
                    self._prefetch_jobs.append(
                        _EvalJob(
                            epoch=epoch,
                            board_key=ctx.board_key,
                            base_b=ctx.board_b,
                            base_w=ctx.board_w,
                            initial_player=ctx.initial_player,
                            komi=ctx.komi,
                            rules=ctx.rules,
                            seq_key=miss_seq,
                            parent_score_black=p_score_b,
                            parent_cum_loss=p_cum_loss,
                            last_move_player=last_p,
                            is_speculative_cand=False,
                            is_prefetch=True,
                            is_boundary_confirm=is_confirm,
                        )
                    )
                    queued_keys.add(bkey)
                    added += 1
                    if added >= max_batch:
                        break
                if added >= max_batch:
                    break

            # Wave B (Breadth-First across layer `d`): Candidate reply counts `(step_seq + r_j)`
            if added < max_batch:
                for step_seq, surv_s in passed_by_step:
                    if not surv_s:
                        continue
                    opp_p = opposite_player(step_seq[-1][0])
                    in_s, out_s = self._nominated_candidate_coords_unlocked(step_seq, surv_s)
                    for is_in_reg, clist in ((True, in_s), (False, [] if local_only else out_s)):
                        for r_coord in clist:
                            reply_key: SeqKey = (*step_seq, (opp_p, r_coord))
                            if not is_in_reg:
                                possible_guids: Set[int] = set()
                                for ctx, _pent in surv_s:
                                    guid = ctx.span.game.uid
                                    if guid in possible_guids:
                                        continue
                                    has_c, cent = self.eval_cache.get((ctx.board_key, reply_key))
                                    if has_c:
                                        if cent is not None and cent.cumulative_loss <= tol:
                                            possible_guids.add(guid)
                                    elif replay_seq_on_board(ctx.board_b, ctx.board_w, reply_key) is not None:
                                        possible_guids.add(guid)
                                if len(possible_guids) < min_out:
                                    continue

                            for ctx, pent in surv_s:
                                rkey = (ctx.board_key, reply_key)
                                if rkey in queued_keys or self.eval_cache.contains(rkey):
                                    continue
                                if replay_seq_on_board(ctx.board_b, ctx.board_w, reply_key) is None:
                                    self.eval_cache.put(rkey, None)
                                    continue
                                self._prefetch_jobs.append(
                                    _EvalJob(
                                        epoch=epoch,
                                        board_key=ctx.board_key,
                                        base_b=ctx.board_b,
                                        base_w=ctx.board_w,
                                        initial_player=ctx.initial_player,
                                        komi=ctx.komi,
                                        rules=ctx.rules,
                                        seq_key=reply_key,
                                        parent_score_black=pent.score_lead_black,
                                        parent_cum_loss=pent.cumulative_loss,
                                        last_move_player=opp_p,
                                        is_speculative_cand=True,
                                        is_prefetch=True,
                                    )
                                )
                                queued_keys.add(rkey)
                                added += 1
                                if added >= max_batch:
                                    break
                            if added >= max_batch:
                                break
                        if added >= max_batch:
                            break
                    if added >= max_batch:
                        break

            # Strict BFS gate: do NOT advance to `layer_d + 1` until `layer_d` has 0 queued & 0 in-flight jobs!
            layer_inflight = any(
                len(pjob.seq_key) - len(target_seq) <= layer_d + 1
                for _ts, _gn, pjob in self._prefetch_in_flight.values()
            )
            if added > 0 or layer_inflight:
                self._note_bfs_batch_unlocked(layer_d, added)
                self._bfs_active_layer = layer_d
                return added

            parent_layer_seqs = [s for s, surv in passed_by_step if surv]
            if not parent_layer_seqs:
                self._bfs_active_layer = 0
                break
        else:
            self._bfs_active_layer = 0

        return added

    def _dispatch_job(self, job: _EvalJob) -> None:
        eng_gen = int(getattr(self.engine, "query_generation", 0)) if self.engine is not None else 0
        with self._cond:
            if self._closed or self._paused or job.epoch != self._context_epoch:
                return
            self._query_counter += 1
            qid = f"JOSEKI_EXP:{self._session_id}:{self._query_counter}"
            if job.is_prefetch:
                self._prefetch_in_flight[qid] = (time.perf_counter(), eng_gen, job)
            else:
                self._in_flight[qid] = (time.perf_counter(), eng_gen, job)

        moves_played = [(pl, coord_to_gtp(c)) for pl, c in job.seq_key]
        base_prio = int(getattr(self.engine, "base_priority", 0)) if self.engine is not None else 0
        prio = (base_prio - 1) if job.is_prefetch else base_prio
        confirm_vis = max(2, int(self.params.eval_visits))
        fast_vis = max(2, min(confirm_vis, int(self.params.fast_eval_visits)))
        cand_vis = max(2, min(fast_vis, int(self.params.cand_eval_visits)))
        if job.is_boundary_confirm:
            req_vis = confirm_vis
        elif job.is_speculative_cand:
            req_vis = cand_vis
        else:
            req_vis = fast_vis
        query = build_rollout_katago_query(
            base_b=job.base_b,
            base_w=job.base_w,
            initial_player=job.initial_player,
            moves_played=moves_played,
            komi=job.komi,
            rules=job.rules,
            max_visits=req_vis,
            wide_root_noise=self.params.wide_root_noise,
            max_time_per_query=self.params.max_time_per_query,
            query_id=qid,
            priority=prio,
            include_policy=not bool(job.seq_key),
        )

        def _on_res(analysis: Dict[str, Any], partial: bool = False) -> None:
            if partial or analysis.get("isDuringSearch", False):
                return
            with self._cond:
                if qid in self._in_flight:
                    _, _, tracked_job = self._in_flight.pop(qid)
                elif qid in self._prefetch_in_flight:
                    _, _, tracked_job = self._prefetch_in_flight.pop(qid)
                else:
                    return
                self._completed_jobs.append((qid, tracked_job, analysis, False))
                self._cond.notify_all()

        def _on_err(_err: Optional[Dict[str, Any]] = None) -> None:
            with self._cond:
                if qid in self._in_flight:
                    _, _, tracked_job = self._in_flight.pop(qid)
                elif qid in self._prefetch_in_flight:
                    _, _, tracked_job = self._prefetch_in_flight.pop(qid)
                else:
                    return
                self._completed_jobs.append((qid, tracked_job, None, True))
                self._cond.notify_all()

        try:
            if self.query_fn is not None:
                self.query_fn(query, _on_res, _on_err)
            else:
                self.engine.send_query(query, _on_res, _on_err)
        except Exception:
            _on_err({"error": "send failed"})

    def _apply_completed_job_unlocked(self, job: _EvalJob, analysis: Optional[Dict[str, Any]], failed: bool) -> None:
        if not job.is_prefetch:
            self._queries_done += 1
        if failed or analysis is None:
            return

        replayed = replay_seq_on_board(job.base_b, job.base_w, job.seq_key)
        if replayed is None:
            self.eval_cache.put((job.board_key, job.seq_key), None)
            return

        root_info = analysis.get("rootInfo") or {}
        raw_moves = sorted(
            list(analysis.get("moveInfos") or []),
            key=lambda d: (d.get("order", 999), -int(d.get("visits", 0))),
        )
        if "scoreLead" in root_info:
            score_b = float(root_info["scoreLead"])
        elif "scoreMean" in root_info:
            score_b = float(root_info["scoreMean"])
        elif raw_moves:
            score_b = float(raw_moves[0].get("scoreLead", raw_moves[0].get("scoreMean", 0.0)))
        else:
            score_b = 0.0

        if not job.seq_key or job.last_move_player is None:
            cum_loss = 0.0
            prefix_scores: Optional[List[float]] = [score_b]
        else:
            step_loss = max(0.0, player_sign(job.last_move_player) * (job.parent_score_black - score_b))
            cum_loss = job.parent_cum_loss + step_loss
            prefix_scores = []
            for plen in range(len(job.seq_key)):
                has_p, pent = self.eval_cache.get((job.board_key, job.seq_key[:plen]))
                if not has_p or pent is None:
                    prefix_scores = None
                    break
                prefix_scores.append(pent.score_lead_black)
            if prefix_scores is not None and self.params.use_minimax_path_loss:
                prefix_scores.append(score_b)
                mm_cum, _mm_step = compute_minimax_path_loss(
                    prefix_scores,
                    [pl for pl, _c in job.seq_key],
                )
                cum_loss = max(cum_loss, mm_cum)
            elif prefix_scores is not None:
                prefix_scores.append(score_b)

        child_scores: Dict[Coord, float] = {}
        child_pvs: Dict[Coord, Tuple[Coord, ...]] = {}
        best_pv_coords: Tuple[Coord, ...] = ()
        mcts_coords: List[Coord] = []
        nxt_player = job.initial_player if not job.seq_key else opposite_player(job.seq_key[-1][0])
        occupied = replayed[0] | replayed[1]
        seq_players = [pl for pl, _c in job.seq_key]
        seed_min_vis = max(2, int(self.params.child_seed_min_visits))

        for d in raw_moves:
            c = gtp_to_coord(str(d.get("move", "")))
            if c is None:
                continue
            bit = BIT[c[1] * BOARD_SIZE + c[0]]
            if occupied & bit:
                continue
            mcts_coords.append(c)
            raw_pv = d.get("pv")
            pv_parsed: List[Coord] = []
            if isinstance(raw_pv, list) and raw_pv:
                for pv_m in raw_pv[:64]:
                    pvc = gtp_to_coord(str(pv_m))
                    if pvc is None:
                        break  # stop at pass
                    pv_parsed.append(pvc)
            if not pv_parsed or pv_parsed[0] != c:
                pv_parsed = [c, *pv_parsed]
            pv_tup = tuple(pv_parsed)
            child_pvs[c] = pv_tup
            if not best_pv_coords:
                best_pv_coords = pv_tup

            vis = int(d.get("visits", 0))
            if vis >= seed_min_vis:
                mv_score_b = float(d.get("scoreLead", d.get("scoreMean", score_b)))
                child_scores[c] = mv_score_b
                child_replayed = replay_seq_on_board(replayed[0], replayed[1], [(nxt_player, c)])
                if child_replayed is not None:
                    c_loss = cum_loss + max(0.0, player_sign(nxt_player) * (score_b - mv_score_b))
                    if prefix_scores is not None and self.params.use_minimax_path_loss:
                        mm_c_loss, _ = compute_minimax_path_loss(
                            [*prefix_scores, mv_score_b],
                            [*seq_players, nxt_player],
                        )
                        c_loss = max(c_loss, mm_c_loss)
                    child_key: SeqKey = (*job.seq_key, (nxt_player, c))
                    self.eval_cache.put(
                        (job.board_key, child_key),
                        NodeEvalCacheEntry(
                            score_lead_black=mv_score_b,
                            cumulative_loss=c_loss,
                            board_b=child_replayed[0],
                            board_w=child_replayed[1],
                            best_pv=pv_tup[1:],
                            has_root_moves=False,
                        ),
                        overwrite=False,
                    )

        raw_pol = analysis.get("policy")
        pol_tuple: Optional[Tuple[float, ...]] = None
        if isinstance(raw_pol, list) and len(raw_pol) >= NUM_POINTS:
            pol_tuple = tuple(float(x) for x in raw_pol[:NUM_POINTS])

        is_full_root = (not job.is_speculative_cand) or (
            int(self.params.cand_eval_visits) >= int(self.params.fast_eval_visits)
        )
        confirm_vis = max(2, int(self.params.eval_visits))
        fast_vis = max(2, min(confirm_vis, int(self.params.fast_eval_visits)))
        cand_vis = max(2, min(fast_vis, int(self.params.cand_eval_visits)))
        intended_vis = confirm_vis if job.is_boundary_confirm else (cand_vis if job.is_speculative_cand else fast_vis)
        reported_vis = max(intended_vis, int(root_info.get("visits", 0)))
        has_prev, prev_ent = self.eval_cache.get((job.board_key, job.seq_key))
        merged_mcts = tuple(mcts_coords) if mcts_coords else (prev_ent.mcts_coords if prev_ent is not None else ())
        self.eval_cache.put(
            (job.board_key, job.seq_key),
            NodeEvalCacheEntry(
                score_lead_black=score_b,
                cumulative_loss=cum_loss,
                board_b=replayed[0],
                board_w=replayed[1],
                child_move_scores=child_scores or (dict(prev_ent.child_move_scores) if prev_ent is not None else {}),
                mcts_coords=merged_mcts,
                best_pv=best_pv_coords or (prev_ent.best_pv if prev_ent is not None else ()),
                child_pvs=child_pvs or (dict(prev_ent.child_pvs) if prev_ent is not None else {}),
                policy_arr=pol_tuple
                if pol_tuple is not None
                else (prev_ent.policy_arr if prev_ent is not None else None),
                has_root_moves=is_full_root,
                visits_run=reported_vis,
            ),
            overwrite=True,
        )

    def _worker_loop(self) -> None:
        last_emit = 0.0
        while True:
            to_dispatch: List[_EvalJob] = []
            snap_to_emit: Optional[ExplorerSnapshot] = None

            with self._cond:
                if self._closed:
                    return

                had_completions = bool(self._completed_jobs)
                had_fg_completions = False
                while self._completed_jobs:
                    _qid, job, analysis, failed = self._completed_jobs.popleft()
                    if not job.is_prefetch:
                        had_fg_completions = True
                    elif job.epoch == self._context_epoch and not job.is_span_scan:
                        self._bfs_layer_done += 1
                    if job.epoch == self._context_epoch:
                        self._apply_completed_job_unlocked(job, analysis, failed)

                if had_completions:
                    self._enqueue_needed_jobs_unlocked()

                if self._paused:
                    self._cond.wait(timeout=0.05)
                    continue

                now = time.perf_counter()
                max_fly = max(1, int(self.params.max_in_flight))
                cur_eng_gen = int(getattr(self.engine, "query_generation", 0)) if self.engine is not None else 0

                timed_out_qids: List[str] = []
                had_dropped_gen = False
                for qid, (sent_ts, sent_gen, job) in list(self._in_flight.items()):
                    if sent_gen != cur_eng_gen:
                        self._in_flight.pop(qid, None)
                        self._queries_done += 1
                        had_dropped_gen = True
                    elif now - sent_ts > max(30.0, self.params.max_time_per_query * 2.5):
                        self._in_flight.pop(qid, None)
                        self._queries_done += 1
                        timed_out_qids.append(qid)
                for qid, (sent_ts, sent_gen, _pjob) in list(self._prefetch_in_flight.items()):
                    if sent_gen != cur_eng_gen:
                        self._prefetch_in_flight.pop(qid, None)
                        had_dropped_gen = True
                    elif now - sent_ts > max(30.0, self.params.max_time_per_query * 2.5):
                        self._prefetch_in_flight.pop(qid, None)
                        timed_out_qids.append(qid)

                if had_dropped_gen:
                    self._enqueue_needed_jobs_unlocked()

                # 1. Foreground jobs ALWAYS take strict priority until the loading bar hits 100%!
                while len(self._in_flight) + len(to_dispatch) < max_fly and self._pending_jobs:
                    to_dispatch.append(self._pending_jobs.popleft())

                all_fg_done = not self._pending_jobs and not self._in_flight and not to_dispatch

                # 2. Once foreground loading bar is 100% complete, feed breadth-first BFS prefetch jobs!
                if all_fg_done:
                    # The timeline scan of the selected game runs first; BFS precompute follows it.
                    if self._span_dirty or had_completions:
                        self._span_dirty = False
                        self._enqueue_span_jobs_unlocked()
                    if self._effective_bfs_depth_unlocked() > 0 and not self._prefetch_jobs and had_completions:
                        self._enqueue_depth1_prefetch_unlocked()
                    max_pf_fly = max(1, max_fly - 2) if max_fly >= 4 else max_fly
                    while len(self._prefetch_in_flight) + len(to_dispatch) < max_pf_fly and self._prefetch_jobs:
                        to_dispatch.append(self._prefetch_jobs.popleft())

                all_pf_done = not self._prefetch_jobs and not self._prefetch_in_flight and not to_dispatch
                if all_fg_done and all_pf_done:
                    self._bfs_active_layer = 0

                if had_fg_completions and (all_fg_done or (now - last_emit >= 0.12)):
                    snap_to_emit = self._build_snapshot_unlocked()
                    last_emit = now
                elif had_completions and all_fg_done and (all_pf_done or (now - last_emit >= 0.30)):
                    # Refresh candidate accuracies/PVs & BFS layer status as background waves complete
                    snap_to_emit = self._build_snapshot_unlocked()
                    last_emit = now

                if not to_dispatch and snap_to_emit is None and not self._completed_jobs:
                    self._cond.wait(timeout=0.05)
                    continue

            if timed_out_qids:
                self._cancel_qids(timed_out_qids)
            for job in to_dispatch:
                self._dispatch_job(job)

            if snap_to_emit is not None and self.on_update is not None:
                try:
                    self.on_update(snap_to_emit)
                except Exception:
                    pass
