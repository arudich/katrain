"""Multi-stage KataGo local-move urgency funnel, heuristics, budgeting, and runner.

Checkpoint 2 of Deep Joseki Teacher:
Given symmetry-matched turn spans `[start_turn, end_turn]` from `katrain.joseki.dataset`
and a user-highlighted region bitmask `mask_bb` in User Space, this module samples
candidate board positions, transforms them into User Space, and evaluates whether KataGo
wants to play inside `mask_bb` via a configurable 3-stage funnel:
  - Stage 1: 1-visit raw policy gate (`maxVisits=1`)
  - Stage 2: Fast MCTS verification (`fast_visits`, plus optional `avoidMoves` local probe)
  - Stage 3: Optional deep MCTS confirmation (`deep_visits`)

All evaluations run with `reportAnalysisWinratesAs = "BLACK"` to match `KataGoEngine`.
Consequently, `scoreLead` and `winrate` reported by KataGo are always from Black's
perspective, and `points_lost` / `winrate_lost` are computed with `player_sign(player_to_move)`
(`+1` for `"B"`, `-1` for `"W"`).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from katrain.core.engine import BaseEngine
from katrain.joseki.dataset import MatchSpan
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    GTP_COLS,
    NUM_POINTS,
    Coord,
    bb_to_coords,
    coord_to_gtp,
)

# Span sampling modes
SAMPLING_ENDPOINTS_AND_STRIDE = "endpoints_and_stride"
SAMPLING_SPAN_START_AND_END = "span_start_and_end"
SAMPLING_SPAN_END_ONLY = "span_end_only"
SAMPLING_ALL_TURNS = "all_turns"

SPAN_SAMPLING_MODES: Tuple[str, ...] = (
    SAMPLING_ENDPOINTS_AND_STRIDE,
    SAMPLING_SPAN_START_AND_END,
    SAMPLING_SPAN_END_ONLY,
    SAMPLING_ALL_TURNS,
)

# Player side-to-move evaluation modes
PLAYER_MODE_BOTH = "both"
PLAYER_MODE_ACTUAL = "actual"
PLAYER_MODE_BLACK = "black"
PLAYER_MODE_WHITE = "white"

PLAYER_MODES: Tuple[str, ...] = (
    PLAYER_MODE_BOTH,
    PLAYER_MODE_ACTUAL,
    PLAYER_MODE_BLACK,
    PLAYER_MODE_WHITE,
)

KATAGO_KOMI_MIN = -150.0
KATAGO_KOMI_MAX = 150.0

QueryCallback = Callable[[Dict[str, Any], bool], None]
ErrorCallback = Callable[[Dict[str, Any]], None]
QueryFn = Callable[[Dict[str, Any], Callable[..., None], Optional[ErrorCallback]], Any]


def player_sign(player: str) -> float:
    """Return +1.0 for Black ('B') and -1.0 for White ('W') for BLACK-perspective KataGo evals."""
    if player == "B":
        return 1.0
    if player == "W":
        return -1.0
    raise ValueError(f"Invalid player color: {player!r}")


def gtp_to_coord(gtp_str: str) -> Optional[Coord]:
    """Parse a 19x19 GTP move string (e.g. 'Q16', 'd4', 'pass') into `(x, y)` or `None` for pass."""
    if not gtp_str:
        return None
    s = gtp_str.strip().upper()
    if not s or s == "PASS":
        return None
    col_ch = s[0]
    row_str = s[1:]
    if not row_str.isdigit():
        return None
    x = GTP_COLS.find(col_ch)
    if x < 0:
        return None
    y = int(row_str) - 1
    if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
        return (x, y)
    return None


def coord_to_policy_index(x: int, y: int) -> int:
    """Map KaTrain `(x, y)` (`y=0` bottom row '1', `y=18` top row '19') to KataGo's 362-float policy index."""
    return (BOARD_SIZE - 1 - y) * BOARD_SIZE + x


def clamp_katago_komi(komi: float) -> float:
    """Clamp komi to KataGo's valid analysis range `[-150.0, 150.0]`."""
    return max(KATAGO_KOMI_MIN, min(KATAGO_KOMI_MAX, float(komi)))


@dataclass
class AIFilterParams:
    """User-tunable meta-parameters and multi-stage funnel heuristics."""

    # Span sampling
    span_sampling_mode: str = SAMPLING_ENDPOINTS_AND_STRIDE
    turn_stride: int = 4
    max_candidate_positions: int = 300
    deduplicate_board_states: bool = True

    # Player side-to-move evaluation ("both", "actual", "black", "white")
    player_mode: str = PLAYER_MODE_BOTH

    # Stage 1 — 1-visit Policy Gate
    use_policy_gate: bool = True
    min_region_policy_mass: float = 0.03
    min_best_region_policy: float = 0.015
    max_policy_rank_in_region: int = 12

    # Stage 2 — Fast MCTS
    fast_visits: int = 25
    require_global_top_in_region: bool = False
    max_points_lost: float = 0.75
    max_winrate_lost: float = 0.08
    probe_region_if_unseen: bool = False

    # Stage 3 — Optional Deep MCTS Confirmation
    enable_deep_confirm: bool = False
    deep_visits: int = 150

    # Compute & Time Budgets
    time_budget_sec: float = 30.0
    visit_budget: int = 15000
    max_time_per_query: float = 5.0
    wide_root_noise: float = 0.0
    max_in_flight: int = 8


@dataclass(frozen=True)
class LocalMoveCandidate:
    """A candidate move inside `mask_bb` in User Space evaluated by KataGo."""

    move_gtp: str
    coord: Coord
    visits: int
    score_lead_black: float
    winrate_black: float
    points_lost: float
    winrate_lost: float
    policy: float
    pv: List[str]
    is_global_best: bool


@dataclass
class AIMatchedPosition:
    """A User-Space board position where KataGo chooses or approves playing inside `mask_bb`."""

    span: MatchSpan
    turn: int
    player_to_move: str
    board_b: int
    board_w: int
    global_best_move: str
    global_score_lead_black: float
    global_winrate_black: float
    region_policy_mass: float
    best_local_move: LocalMoveCandidate
    local_candidates: List[LocalMoveCandidate]
    stage_reached: int
    outside_candidates: List[LocalMoveCandidate] = field(default_factory=list)

    def format_summary_line(self) -> str:
        mv = self.best_local_move
        top_tag = "TOP" if mv.is_global_best else f"{mv.points_lost:+.2f}pt"
        return (
            f"T{self.turn} {self.player_to_move}->{mv.move_gtp} ({top_tag}, {mv.visits}v, "
            f"pol {self.region_policy_mass:.1%})  |  {self.span.format_summary_line()}"
        )


@dataclass
class AIFilterTelemetry:
    """Live progress and funnel counters for `AIFilterRunner`."""

    total_spans_input: int = 0
    candidates_queued: int = 0
    duplicates_skipped: int = 0
    policy_screened: int = 0
    policy_passed: int = 0
    fast_mcts_evaluated: int = 0
    region_probes_sent: int = 0
    fast_mcts_passed: int = 0
    deep_mcts_evaluated: int = 0
    accepted_count: int = 0
    queries_sent: int = 0
    queries_completed: int = 0
    queries_failed: int = 0
    in_flight: int = 0
    visits_spent: int = 0
    elapsed_sec: float = 0.0
    running: bool = False
    paused: bool = False
    stopped_reason: str = ""

    @property
    def queries_per_sec(self) -> float:
        return self.queries_completed / self.elapsed_sec if self.elapsed_sec > 0.0 else 0.0

    def snapshot(self) -> "AIFilterTelemetry":
        return replace(self)


ProgressCallback = Callable[[AIFilterTelemetry, Optional[AIMatchedPosition]], None]


@dataclass(frozen=True)
class CandidateEvalPosition:
    """One sampled User-Space board state and side-to-move queued for KataGo evaluation."""

    span: MatchSpan
    turn: int
    player_to_move: str
    board_b: int
    board_w: int
    komi: float
    rules: Any


@dataclass(frozen=True)
class PolicyGateResult:
    """Stage-1 1-visit policy evaluation summary over `mask_bb`."""

    passed: bool
    region_policy_mass: float
    best_region_policy: float
    best_region_rank: int
    best_region_coord: Optional[Coord]


@dataclass
class MCTSStageResult:
    """Stage-2 or Stage-3 MCTS evaluation summary relative to the global best move."""

    passed: bool
    global_best_move: str
    global_score_lead_black: float
    global_winrate_black: float
    region_policy_mass: Optional[float]
    best_local_move: Optional[LocalMoveCandidate]
    local_candidates: List[LocalMoveCandidate]
    has_any_local_move: bool
    outside_candidates: List[LocalMoveCandidate] = field(default_factory=list)


def sample_span_turns(
    span: MatchSpan,
    sampling_mode: str = SAMPLING_ENDPOINTS_AND_STRIDE,
    turn_stride: int = 4,
) -> List[int]:
    """Select turn numbers within `[span.start_turn, span.end_turn]` according to `sampling_mode`."""
    st, en = span.start_turn, span.end_turn
    if en < st:
        return []
    if sampling_mode == SAMPLING_SPAN_END_ONLY:
        return [en]
    if sampling_mode == SAMPLING_SPAN_START_AND_END:
        return [st] if st == en else [st, en]
    if sampling_mode == SAMPLING_ALL_TURNS:
        return list(range(st, en + 1))
    if sampling_mode == SAMPLING_ENDPOINTS_AND_STRIDE:
        stride = max(1, int(turn_stride))
        turns = set(range(st, en + 1, stride))
        turns.add(st)
        turns.add(en)
        return sorted(turns)
    raise ValueError(f"Unknown span_sampling_mode: {sampling_mode!r}")


def _actual_user_player_at_turn(
    span: MatchSpan,
    turn: int,
    moves_decoded: Sequence[Tuple[str, Optional[Coord]]],
) -> str:
    """Determine which User-Space player ('B' or 'W') was next to play at `turn + 1` in `span.game`."""
    if 0 <= turn < len(moves_decoded):
        game_player = moves_decoded[turn][0]
    elif turn > 0 and moves_decoded:
        prev_player = moves_decoded[min(turn - 1, len(moves_decoded) - 1)][0]
        game_player = "W" if prev_player == "B" else "B"
    else:
        game_player = "W" if (span.game.handicap >= 2 or (span.game.init_b and not span.game.init_w)) else "B"
    return span.transform.map_game_color_to_user(game_player)


def _players_for_turn(
    span: MatchSpan,
    turn: int,
    player_mode: str,
    moves_decoded: Sequence[Tuple[str, Optional[Coord]]],
) -> Tuple[str, ...]:
    if player_mode == PLAYER_MODE_BOTH:
        return ("B", "W")
    if player_mode == PLAYER_MODE_ACTUAL:
        return (_actual_user_player_at_turn(span, turn, moves_decoded),)
    if player_mode == PLAYER_MODE_BLACK:
        return ("B",)
    if player_mode == PLAYER_MODE_WHITE:
        return ("W",)
    raise ValueError(f"Unknown player_mode: {player_mode!r}")


def generate_candidate_positions(
    spans: Sequence[MatchSpan],
    params: AIFilterParams,
) -> Tuple[List[CandidateEvalPosition], int]:
    """Sample turns across `spans` round-robin across spans/games so `max_candidate_positions`
    covers breadth of distinct games first rather than exhausting budget on one long span.

    Returns `(candidates, duplicates_skipped)`.
    """
    max_pos = max(0, int(params.max_candidate_positions))
    if max_pos == 0 or not spans:
        return [], 0

    candidates: List[CandidateEvalPosition] = []
    duplicates_skipped = 0
    seen_states: Set[Tuple[int, int, str]] = set()
    game_cache: Dict[int, Tuple[List[Tuple[int, int]], List[Tuple[str, Optional[Coord]]]]] = {}

    # Precompute prioritized turn lists per span: `end_turn` first (just before local action),
    # then `start_turn`, then remaining sampled turns in ascending order.
    span_turn_queues: List[Tuple[MatchSpan, List[int], float, Any]] = []
    max_turns_len = 0
    for span in spans:
        raw_turns = sample_span_turns(span, params.span_sampling_mode, params.turn_stride)
        if not raw_turns:
            continue
        prioritized: List[int] = []
        if span.end_turn in raw_turns:
            prioritized.append(span.end_turn)
        if span.start_turn in raw_turns and span.start_turn not in prioritized:
            prioritized.append(span.start_turn)
        for t in raw_turns:
            if t not in prioritized:
                prioritized.append(t)
        game = span.game
        raw_komi = -game.komi if span.transform.color_swap else game.komi
        komi = clamp_katago_komi(raw_komi)
        rules = BaseEngine.get_rules(game.rules)
        span_turn_queues.append((span, prioritized, komi, rules))
        if len(prioritized) > max_turns_len:
            max_turns_len = len(prioritized)

    for round_idx in range(max_turns_len):
        for span, turn_list, komi, rules in span_turn_queues:
            if round_idx >= len(turn_list):
                continue
            turn = turn_list[round_idx]
            game = span.game
            cached = game_cache.get(game.uid)
            if cached is None:
                cached = (game.reconstruct_board_states(), game.decode_moves())
                game_cache[game.uid] = cached
            raw_states, raw_moves = cached

            if turn < 0 or turn >= len(raw_states):
                continue
            gb, gw = raw_states[turn]
            board_b, board_w = span.transform.map_game_bitboards_to_user(gb, gw)
            players = _players_for_turn(span, turn, params.player_mode, raw_moves)
            for player in players:
                if params.deduplicate_board_states:
                    state_key = (board_b, board_w, player)
                    if state_key in seen_states:
                        duplicates_skipped += 1
                        continue
                    seen_states.add(state_key)

                candidates.append(
                    CandidateEvalPosition(
                        span=span,
                        turn=turn,
                        player_to_move=player,
                        board_b=board_b,
                        board_w=board_w,
                        komi=komi,
                        rules=rules,
                    )
                )
                if len(candidates) >= max_pos:
                    return candidates, duplicates_skipped

    return candidates, duplicates_skipped


def build_katago_query(
    candidate: CandidateEvalPosition,
    params: AIFilterParams,
    max_visits: int,
    include_policy: bool = True,
    avoid_outside_gtp_moves: Optional[List[str]] = None,
    query_id: Optional[str] = None,
    priority: int = 0,
) -> Dict[str, Any]:
    """Construct a User-Space KataGo analysis JSON query for `candidate`.

    Uses `initialStones` (`[color, gtp]` pairs) from the mapped bitboards at `candidate.turn`
    with `initialPlayer = candidate.player_to_move`, `moves = []`, and `analyzeTurns = [0]`.
    This uniformly supports both natural and color-flipped side-to-move queries (`player_mode="both"`)
    without replaying full 200-move game histories per query.
    """
    initial_stones: List[List[str]] = []
    for coord in bb_to_coords(candidate.board_b):
        initial_stones.append(["B", coord_to_gtp(coord)])
    for coord in bb_to_coords(candidate.board_w):
        initial_stones.append(["W", coord_to_gtp(coord)])

    override_settings: Dict[str, Any] = {
        "reportAnalysisWinratesAs": "BLACK",
        "wideRootNoise": float(params.wide_root_noise),
    }
    if params.max_time_per_query > 0:
        override_settings["maxTime"] = float(params.max_time_per_query)

    query: Dict[str, Any] = {
        "rules": candidate.rules,
        "priority": priority,
        "analyzeTurns": [0],
        "maxVisits": max(1, int(max_visits)),
        "komi": candidate.komi,
        "boardXSize": BOARD_SIZE,
        "boardYSize": BOARD_SIZE,
        "includeOwnership": False,
        "includeMovesOwnership": False,
        "includePolicy": bool(include_policy),
        "initialStones": initial_stones,
        "initialPlayer": candidate.player_to_move,
        "moves": [],
        "overrideSettings": override_settings,
    }
    if query_id is not None:
        query["id"] = query_id
    if avoid_outside_gtp_moves:
        query["avoidMoves"] = [
            {
                "moves": avoid_outside_gtp_moves,
                "player": candidate.player_to_move,
                "untilDepth": 1,
            }
        ]
    return query


def _extract_region_policy_stats(
    policy: Sequence[float],
    mask_bb: int,
    occupied_bb: int,
) -> Tuple[float, float, int, Optional[Coord]]:
    """Compute `(region_mass, best_region_policy, best_region_rank, best_coord)` across 361 board points."""
    if len(policy) < NUM_POINTS or mask_bb == 0:
        return 0.0, 0.0, NUM_POINTS + 1, None

    empty_mask_bb = mask_bb & ~occupied_bb
    if empty_mask_bb == 0:
        return 0.0, 0.0, NUM_POINTS + 1, None

    region_mass = 0.0
    best_in_region = 0.0
    best_coord: Optional[Coord] = None

    # Pass 1: accumulate region mass and find highest positive policy inside empty `mask_bb`
    rem = empty_mask_bb
    while rem:
        lsb = rem & -rem
        bit_idx = lsb.bit_length() - 1
        rem ^= lsb
        x, y = bit_idx % BOARD_SIZE, bit_idx // BOARD_SIZE
        prob = float(policy[coord_to_policy_index(x, y)])
        if prob > 0.0:
            region_mass += prob
            if prob > best_in_region:
                best_in_region = prob
                best_coord = (x, y)

    if best_in_region <= 0.0 or best_coord is None:
        return region_mass, 0.0, NUM_POINTS + 1, None

    # Pass 2: 1-based rank among all 361 board intersections.
    # Ties with intersections outside `mask_bb` count against the rank so uniform background
    # arrays cannot spuriously claim rank 1.
    higher_or_outside_ties = 0
    for idx in range(NUM_POINTS):
        bit = BIT[idx]
        if occupied_bb & bit:
            continue
        x, y = idx % BOARD_SIZE, idx // BOARD_SIZE
        prob = float(policy[coord_to_policy_index(x, y)])
        if prob > best_in_region:
            higher_or_outside_ties += 1
        elif prob == best_in_region and not (empty_mask_bb & bit):
            higher_or_outside_ties += 1

    best_rank = 1 + higher_or_outside_ties
    return region_mass, best_in_region, best_rank, best_coord


def evaluate_policy_gate(
    policy: Sequence[float],
    mask_bb: int,
    board_b: int,
    board_w: int,
    params: AIFilterParams,
) -> PolicyGateResult:
    """Evaluate Stage-1 policy gate over `mask_bb`."""
    occupied_bb = board_b | board_w
    mass, best_prob, best_rank, best_coord = _extract_region_policy_stats(policy, mask_bb, occupied_bb)
    passed = (
        best_prob >= params.min_best_region_policy
        or mass >= params.min_region_policy_mass
        or best_rank <= params.max_policy_rank_in_region
    )
    return PolicyGateResult(
        passed=passed,
        region_policy_mass=mass,
        best_region_policy=best_prob,
        best_region_rank=best_rank,
        best_region_coord=best_coord,
    )


def evaluate_mcts_response(
    analysis: Dict[str, Any],
    mask_bb: int,
    player_to_move: str,
    params: AIFilterParams,
    board_b: int = 0,
    board_w: int = 0,
    reference_global: Optional[Tuple[str, float, float]] = None,
) -> MCTSStageResult:
    """Evaluate a Stage-2 or Stage-3 KataGo MCTS response against `mask_bb` and thresholds.

    If `reference_global` `(global_best_move, global_score_lead_black, global_winrate_black)` is
    supplied (used when evaluating an `avoidMoves` local probe response), `points_lost` and
    `winrate_lost` are measured relative to that unconstrained global best move, and
    `is_global_best` is `False`.
    """
    sign = player_sign(player_to_move)
    root_info = analysis.get("rootInfo") or {}
    raw_moves = list(analysis.get("moveInfos") or [])
    policy_arr = analysis.get("policy")

    region_mass: Optional[float] = None
    if isinstance(policy_arr, list) and len(policy_arr) >= NUM_POINTS:
        region_mass, _, _, _ = _extract_region_policy_stats(policy_arr, mask_bb, board_b | board_w)

    ordered_moves = sorted(
        enumerate(raw_moves),
        key=lambda iv: (iv[1].get("order", iv[0]), -int(iv[1].get("visits", 0))),
    )

    if reference_global is not None:
        global_best_move, global_score_black, global_wr_black = reference_global
    elif ordered_moves:
        top_d = ordered_moves[0][1]
        global_best_move = str(top_d.get("move", "pass"))
        global_score_black = float(top_d.get("scoreLead", top_d.get("scoreMean", root_info.get("scoreLead", 0.0))))
        global_wr_black = float(top_d.get("winrate", root_info.get("winrate", 0.5)))
    else:
        global_best_move = "pass"
        global_score_black = float(root_info.get("scoreLead", 0.0))
        global_wr_black = float(root_info.get("winrate", 0.5))

    occupied_bb = board_b | board_w
    empty_mask_bb = mask_bb & ~occupied_bb

    raw_local: List[Tuple[bool, LocalMoveCandidate]] = []
    outside_cands: List[LocalMoveCandidate] = []
    for _idx, d in ordered_moves:
        move_gtp = str(d.get("move", ""))
        coord = gtp_to_coord(move_gtp)
        if coord is None:
            continue
        bit = BIT[coord[1] * BOARD_SIZE + coord[0]]
        if occupied_bb & bit:
            continue
        in_mask = bool(empty_mask_bb & bit)

        cand_score_black = float(d.get("scoreLead", d.get("scoreMean", global_score_black)))
        cand_wr_black = float(d.get("winrate", global_wr_black))
        visits = int(d.get("visits", 0))

        is_global_best = reference_global is None and (move_gtp.upper() == global_best_move.upper())
        if is_global_best:
            pts_lost = 0.0
            wr_lost = 0.0
        else:
            pts_lost = sign * (global_score_black - cand_score_black)
            wr_lost = sign * (global_wr_black - cand_wr_black)

        if "prior" in d and d["prior"] is not None:
            pol_prob = max(0.0, float(d["prior"]))
        elif isinstance(policy_arr, list) and len(policy_arr) >= NUM_POINTS:
            pol_prob = max(0.0, float(policy_arr[coord_to_policy_index(coord[0], coord[1])]))
        else:
            pol_prob = 0.0

        pv_raw = d.get("pv")
        pv = [str(m) for m in pv_raw] if isinstance(pv_raw, list) and pv_raw else [coord_to_gtp(coord)]

        cand = LocalMoveCandidate(
            move_gtp=coord_to_gtp(coord),
            coord=coord,
            visits=visits,
            score_lead_black=cand_score_black,
            winrate_black=cand_wr_black,
            points_lost=pts_lost,
            winrate_lost=wr_lost,
            policy=pol_prob,
            pv=pv,
            is_global_best=is_global_best,
        )

        if not in_mask:
            outside_cands.append(cand)
            continue

        if cand.is_global_best:
            cand_ok = True
        elif params.require_global_top_in_region:
            cand_ok = False
        else:
            cand_ok = cand.points_lost <= params.max_points_lost and cand.winrate_lost <= params.max_winrate_lost

        raw_local.append((cand_ok, cand))

    raw_local.sort(
        key=lambda item: (
            not item[0],
            not item[1].is_global_best,
            item[1].points_lost,
            item[1].winrate_lost,
            -item[1].visits,
        )
    )
    local_candidates = [c for _, c in raw_local]
    any_passed = any(ok for ok, _ in raw_local)
    best_local = local_candidates[0] if local_candidates else None

    return MCTSStageResult(
        passed=any_passed and best_local is not None,
        global_best_move=global_best_move,
        global_score_lead_black=global_score_black,
        global_winrate_black=global_wr_black,
        region_policy_mass=region_mass,
        best_local_move=best_local,
        local_candidates=local_candidates,
        has_any_local_move=bool(local_candidates),
        outside_candidates=outside_cands,
    )


# Internal pipeline stages
_STAGE_POLICY = "policy"
_STAGE_FAST_MCTS = "fast_mcts"
_STAGE_FAST_PROBE = "fast_probe"
_STAGE_DEEP_MCTS = "deep_mcts"
_STAGE_DEEP_PROBE = "deep_probe"


@dataclass
class _QueryTask:
    candidate: CandidateEvalPosition
    stage: str
    requested_visits: int
    region_policy_mass: float = 0.0
    reference_global: Optional[Tuple[str, float, float]] = None


class AIFilterRunner:
    """Background orchestrator running the multi-stage KataGo local-move filter funnel.

    Supports either a live `KataGoEngine` (`engine.send_query` + `engine.terminate_query`)
    or an injected `query_fn(query, callback, error_callback)` for fast deterministic tests.
    """

    _runner_seq = 0
    _runner_seq_lock = threading.Lock()

    def __init__(
        self,
        spans: Sequence[MatchSpan],
        mask_bb: int,
        params: Optional[AIFilterParams] = None,
        engine: Optional[Any] = None,
        query_fn: Optional[QueryFn] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> None:
        if engine is None and query_fn is None:
            raise ValueError("AIFilterRunner requires either `engine` or `query_fn`.")

        with AIFilterRunner._runner_seq_lock:
            AIFilterRunner._runner_seq += 1
            self._runner_id = AIFilterRunner._runner_seq

        self.spans: List[MatchSpan] = list(spans)
        self.mask_bb: int = int(mask_bb) & FULL_BOARD_MASK
        self.params: AIFilterParams = replace(params) if params is not None else AIFilterParams()
        self.engine = engine
        self.query_fn = query_fn
        self.progress_cb = progress_cb

        outside_bb = FULL_BOARD_MASK & ~self.mask_bb
        self._outside_gtp_moves: List[str] = [coord_to_gtp(c) for c in bb_to_coords(outside_bb)] if outside_bb else []

        self._cond = threading.Condition()
        self._done_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        self._stop_requested = False
        self._paused = False
        self._query_seq = 0

        self._in_flight_qids: Dict[str, Tuple[int, float, _QueryTask]] = {}  # qid -> (visits, sent_ts, task)
        self._cancelled_qids: Set[str] = set()
        self._completed_events: Deque[Tuple[str, _QueryTask, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = (
            deque()
        )
        self._matches: List[AIMatchedPosition] = []
        self._telemetry = AIFilterTelemetry(total_spans_input=len(self.spans))

        self._active_elapsed_accum = 0.0
        self._active_segment_start: Optional[float] = None

    @property
    def matches(self) -> List[AIMatchedPosition]:
        with self._cond:
            return list(self._matches)

    @property
    def telemetry(self) -> AIFilterTelemetry:
        with self._cond:
            self._sync_elapsed_unlocked()
            return self._telemetry.snapshot()

    @property
    def is_running(self) -> bool:
        with self._cond:
            return self._telemetry.running

    @property
    def is_paused(self) -> bool:
        with self._cond:
            return self._telemetry.paused

    def _sync_elapsed_unlocked(self) -> float:
        elapsed = self._active_elapsed_accum
        if self._active_segment_start is not None:
            elapsed += max(0.0, time.perf_counter() - self._active_segment_start)
        self._telemetry.elapsed_sec = elapsed
        return elapsed

    def start(self) -> "AIFilterRunner":
        """Start the background daemon orchestration thread."""
        with self._cond:
            if self._started:
                return self
            self._started = True
            self._telemetry.running = True
            self._active_segment_start = time.perf_counter()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"JosekiAIFilter-{self._runner_id}",
                daemon=True,
            )
            self._thread.start()
        return self

    def pause(self) -> None:
        """Pause dispatching new KataGo queries (active timer also pauses)."""
        notify_snap: Optional[AIFilterTelemetry] = None
        with self._cond:
            if self._telemetry.running and not self._paused and not self._stop_requested:
                if self._active_segment_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_segment_start)
                    self._active_segment_start = None
                self._paused = True
                self._telemetry.paused = True
                self._sync_elapsed_unlocked()
                notify_snap = self._telemetry.snapshot()
                self._cond.notify_all()
        if notify_snap is not None:
            self._emit_progress(notify_snap, None)

    def resume(self) -> None:
        """Resume dispatching KataGo queries after `pause()`."""
        notify_snap: Optional[AIFilterTelemetry] = None
        with self._cond:
            if self._telemetry.running and self._paused and not self._stop_requested:
                self._paused = False
                self._telemetry.paused = False
                self._active_segment_start = time.perf_counter()
                self._sync_elapsed_unlocked()
                notify_snap = self._telemetry.snapshot()
                self._cond.notify_all()
        if notify_snap is not None:
            self._emit_progress(notify_snap, None)

    def stop(self) -> None:
        """Request immediate stop and cancel all outstanding in-flight KataGo queries."""
        qids_to_cancel: List[str] = []
        with self._cond:
            if not self._started:
                self._stop_requested = True
                self._telemetry.stopped_reason = "stopped"
                self._done_event.set()
                return
            self._stop_requested = True
            if self._paused:
                self._paused = False
                self._telemetry.paused = False
            qids_to_cancel = list(self._in_flight_qids.keys())
            self._cond.notify_all()

        self._cancel_queries(qids_to_cancel)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the runner finishes or `timeout` seconds elapse."""
        if not self._started:
            return self._done_event.is_set()
        finished = self._done_event.wait(timeout=timeout)
        if finished and self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        return finished

    def run(self, timeout: Optional[float] = None) -> List[AIMatchedPosition]:
        """Start the runner, wait for completion, and return accepted `AIMatchedPosition`s."""
        self.start()
        self.wait(timeout=timeout)
        return self.matches

    def _cancel_queries(self, qids: Sequence[str]) -> None:
        if not qids or self.engine is None:
            return
        terminate_fn = getattr(self.engine, "terminate_query", None)
        if not callable(terminate_fn):
            return
        with self._cond:
            to_terminate = [qid for qid in qids if qid not in self._cancelled_qids]
            self._cancelled_qids.update(to_terminate)
        for qid in to_terminate:
            try:
                terminate_fn(qid)
            except Exception:
                pass

    def _emit_progress(self, snap: AIFilterTelemetry, latest_match: Optional[AIMatchedPosition]) -> None:
        if self.progress_cb is not None:
            try:
                self.progress_cb(snap, latest_match)
            except Exception:
                pass

    def _dispatch_task(self, task: _QueryTask) -> None:
        with self._cond:
            self._query_seq += 1
            qid = f"JOSEKI_AI:{self._runner_id}:{self._query_seq}"
            self._in_flight_qids[qid] = (task.requested_visits, time.perf_counter(), task)
            self._telemetry.queries_sent += 1
            self._telemetry.in_flight = len(self._in_flight_qids)
            if task.stage in (_STAGE_FAST_PROBE, _STAGE_DEEP_PROBE):
                self._telemetry.region_probes_sent += 1

        include_policy = task.stage in (_STAGE_POLICY, _STAGE_FAST_MCTS, _STAGE_DEEP_MCTS)
        avoid_moves = self._outside_gtp_moves if task.stage in (_STAGE_FAST_PROBE, _STAGE_DEEP_PROBE) else None
        base_prio = int(getattr(self.engine, "base_priority", 0)) if self.engine is not None else 0

        query = build_katago_query(
            candidate=task.candidate,
            params=self.params,
            max_visits=task.requested_visits,
            include_policy=include_policy,
            avoid_outside_gtp_moves=avoid_moves,
            query_id=qid,
            priority=base_prio,
        )

        def _on_result(analysis: Dict[str, Any], partial_result: bool = False) -> None:
            if partial_result or analysis.get("isDuringSearch", False):
                return
            with self._cond:
                if qid not in self._in_flight_qids:
                    return
                self._in_flight_qids.pop(qid, None)
                self._telemetry.in_flight = len(self._in_flight_qids)
                self._completed_events.append((qid, task, analysis, None))
                self._cond.notify_all()

        def _on_error(error_info: Optional[Dict[str, Any]] = None) -> None:
            with self._cond:
                if qid not in self._in_flight_qids:
                    return
                self._in_flight_qids.pop(qid, None)
                self._telemetry.in_flight = len(self._in_flight_qids)
                self._completed_events.append((qid, task, None, error_info or {"error": "query failed"}))
                self._cond.notify_all()

        try:
            if self.query_fn is not None:
                self.query_fn(query, _on_result, _on_error)
            else:
                self.engine.send_query(query, _on_result, _on_error)
        except Exception as exc:
            _on_error({"error": str(exc)})

    def _handle_completed_task(
        self,
        task: _QueryTask,
        analysis: Optional[Dict[str, Any]],
        error_info: Optional[Dict[str, Any]],
        followup_queue: Deque[_QueryTask],
    ) -> Optional[AIMatchedPosition]:
        """Process one finished query under lock and return a newly accepted `AIMatchedPosition` if any."""
        if error_info is not None or analysis is None:
            self._telemetry.queries_failed += 1
            return None

        self._telemetry.queries_completed += 1
        root_info = analysis.get("rootInfo") or {}
        actual_visits = int(root_info.get("visits", task.requested_visits))
        self._telemetry.visits_spent += max(1, actual_visits)

        cand = task.candidate
        empty_in_mask = self.mask_bb & ~(cand.board_b | cand.board_w)
        if empty_in_mask == 0:
            return None

        if task.stage == _STAGE_POLICY:
            self._telemetry.policy_screened += 1
            policy_arr = analysis.get("policy") or []
            gate = evaluate_policy_gate(
                policy=policy_arr,
                mask_bb=self.mask_bb,
                board_b=cand.board_b,
                board_w=cand.board_w,
                params=self.params,
            )
            if gate.passed:
                self._telemetry.policy_passed += 1
                followup_queue.appendleft(
                    _QueryTask(
                        candidate=cand,
                        stage=_STAGE_FAST_MCTS,
                        requested_visits=max(1, int(self.params.fast_visits)),
                        region_policy_mass=gate.region_policy_mass,
                    )
                )
            return None

        if task.stage in (_STAGE_FAST_MCTS, _STAGE_FAST_PROBE):
            if task.stage == _STAGE_FAST_MCTS:
                self._telemetry.fast_mcts_evaluated += 1

            res = evaluate_mcts_response(
                analysis=analysis,
                mask_bb=self.mask_bb,
                player_to_move=cand.player_to_move,
                params=self.params,
                board_b=cand.board_b,
                board_w=cand.board_w,
                reference_global=task.reference_global,
            )
            reg_mass = res.region_policy_mass if res.region_policy_mass is not None else task.region_policy_mass
            if reg_mass == 0.0 and res.local_candidates and task.region_policy_mass == 0.0:
                reg_mass = sum(m.policy for m in res.local_candidates)

            if (
                task.stage == _STAGE_FAST_MCTS
                and not res.has_any_local_move
                and self.params.probe_region_if_unseen
                and not self.params.require_global_top_in_region
                and self._outside_gtp_moves
            ):
                followup_queue.appendleft(
                    _QueryTask(
                        candidate=cand,
                        stage=_STAGE_FAST_PROBE,
                        requested_visits=max(1, int(self.params.fast_visits)),
                        region_policy_mass=reg_mass,
                        reference_global=(
                            res.global_best_move,
                            res.global_score_lead_black,
                            res.global_winrate_black,
                        ),
                    )
                )
                return None

            if not res.passed or res.best_local_move is None:
                return None

            self._telemetry.fast_mcts_passed += 1
            if self.params.enable_deep_confirm:
                followup_queue.appendleft(
                    _QueryTask(
                        candidate=cand,
                        stage=_STAGE_DEEP_MCTS,
                        requested_visits=max(1, int(self.params.deep_visits)),
                        region_policy_mass=reg_mass,
                    )
                )
                return None

            matched = AIMatchedPosition(
                span=cand.span,
                turn=cand.turn,
                player_to_move=cand.player_to_move,
                board_b=cand.board_b,
                board_w=cand.board_w,
                global_best_move=res.global_best_move,
                global_score_lead_black=res.global_score_lead_black,
                global_winrate_black=res.global_winrate_black,
                region_policy_mass=reg_mass,
                best_local_move=res.best_local_move,
                local_candidates=res.local_candidates,
                stage_reached=2,
                outside_candidates=res.outside_candidates,
            )
            self._matches.append(matched)
            self._telemetry.accepted_count = len(self._matches)
            return matched

        if task.stage in (_STAGE_DEEP_MCTS, _STAGE_DEEP_PROBE):
            if task.stage == _STAGE_DEEP_MCTS:
                self._telemetry.deep_mcts_evaluated += 1

            res = evaluate_mcts_response(
                analysis=analysis,
                mask_bb=self.mask_bb,
                player_to_move=cand.player_to_move,
                params=self.params,
                board_b=cand.board_b,
                board_w=cand.board_w,
                reference_global=task.reference_global,
            )
            reg_mass = res.region_policy_mass if res.region_policy_mass is not None else task.region_policy_mass
            if reg_mass == 0.0 and res.local_candidates and task.region_policy_mass == 0.0:
                reg_mass = sum(m.policy for m in res.local_candidates)

            if (
                task.stage == _STAGE_DEEP_MCTS
                and not res.has_any_local_move
                and self.params.probe_region_if_unseen
                and not self.params.require_global_top_in_region
                and self._outside_gtp_moves
            ):
                followup_queue.appendleft(
                    _QueryTask(
                        candidate=cand,
                        stage=_STAGE_DEEP_PROBE,
                        requested_visits=max(1, int(self.params.deep_visits)),
                        region_policy_mass=reg_mass,
                        reference_global=(
                            res.global_best_move,
                            res.global_score_lead_black,
                            res.global_winrate_black,
                        ),
                    )
                )
                return None

            if not res.passed or res.best_local_move is None:
                return None

            matched = AIMatchedPosition(
                span=cand.span,
                turn=cand.turn,
                player_to_move=cand.player_to_move,
                board_b=cand.board_b,
                board_w=cand.board_w,
                global_best_move=res.global_best_move,
                global_score_lead_black=res.global_score_lead_black,
                global_winrate_black=res.global_winrate_black,
                region_policy_mass=reg_mass,
                best_local_move=res.best_local_move,
                local_candidates=res.local_candidates,
                stage_reached=3,
                outside_candidates=res.outside_candidates,
            )
            self._matches.append(matched)
            self._telemetry.accepted_count = len(self._matches)
            return matched

        return None

    def _run_loop(self) -> None:
        stopped_reason = "completed"
        try:
            if self.mask_bb == 0 or not self.spans:
                stopped_reason = "completed"
                return

            candidates, dup_skipped = generate_candidate_positions(self.spans, self.params)
            initial_stage = _STAGE_POLICY if self.params.use_policy_gate else _STAGE_FAST_MCTS
            initial_visits = 1 if self.params.use_policy_gate else max(1, int(self.params.fast_visits))

            initial_queue: Deque[_QueryTask] = deque(
                _QueryTask(candidate=c, stage=initial_stage, requested_visits=initial_visits)
                for c in candidates
                if (self.mask_bb & ~(c.board_b | c.board_w)) != 0
            )
            followup_queue: Deque[_QueryTask] = deque()

            with self._cond:
                self._telemetry.candidates_queued = len(initial_queue)
                self._telemetry.duplicates_skipped = dup_skipped
                init_snap = self._telemetry.snapshot()
            self._emit_progress(init_snap, None)

            max_in_flight = max(1, int(self.params.max_in_flight))
            visit_budget = int(self.params.visit_budget)
            time_budget = float(self.params.time_budget_sec)

            while True:
                pending_notifications: List[Tuple[AIFilterTelemetry, Optional[AIMatchedPosition]]] = []
                tasks_to_dispatch: List[_QueryTask] = []

                with self._cond:
                    while self._completed_events:
                        _qid, done_task, analysis, err = self._completed_events.popleft()
                        new_match = self._handle_completed_task(done_task, analysis, err, followup_queue)
                        self._sync_elapsed_unlocked()
                        pending_notifications.append((self._telemetry.snapshot(), new_match))

                    elapsed = self._sync_elapsed_unlocked()
                    if self._stop_requested:
                        stopped_reason = "stopped"
                        break
                    if time_budget > 0.0 and elapsed >= time_budget:
                        stopped_reason = "time_budget"
                        break
                    if visit_budget > 0 and self._telemetry.visits_spent >= visit_budget:
                        stopped_reason = "visit_budget"
                        break

                    if not self._paused:
                        while len(self._in_flight_qids) + len(tasks_to_dispatch) < max_in_flight and (
                            followup_queue or initial_queue
                        ):
                            in_flight_visits = sum(v for v, _, _ in self._in_flight_qids.values()) + sum(
                                t.requested_visits for t in tasks_to_dispatch
                            )
                            if (
                                visit_budget > 0
                                and (self._telemetry.visits_spent + in_flight_visits) >= visit_budget
                                and (self._in_flight_qids or tasks_to_dispatch)
                            ):
                                break
                            nxt = followup_queue.popleft() if followup_queue else initial_queue.popleft()
                            tasks_to_dispatch.append(nxt)

                for snap, m in pending_notifications:
                    self._emit_progress(snap, m)

                for t in tasks_to_dispatch:
                    if self._stop_requested:
                        break
                    self._dispatch_task(t)

                with self._cond:
                    # Reap any queries silently dropped by KataGoEngine (e.g. `noResults=True`)
                    if self._in_flight_qids and self.engine is not None and hasattr(self.engine, "queries"):
                        wq = getattr(self.engine, "write_queue", None)
                        if wq is None or wq.empty():
                            now_ts = time.perf_counter()
                            eng_queries = self.engine.queries
                            for qid, (_v, sent_ts, qtask) in list(self._in_flight_qids.items()):
                                if (now_ts - sent_ts) > 0.35 and qid not in eng_queries:
                                    self._in_flight_qids.pop(qid, None)
                                    self._telemetry.in_flight = len(self._in_flight_qids)
                                    self._completed_events.append((qid, qtask, None, {"error": "noResults"}))

                    if self._completed_events:
                        continue
                    if self._stop_requested:
                        stopped_reason = "stopped"
                        break
                    elapsed = self._sync_elapsed_unlocked()
                    if time_budget > 0.0 and elapsed >= time_budget:
                        stopped_reason = "time_budget"
                        break
                    if visit_budget > 0 and self._telemetry.visits_spent >= visit_budget:
                        stopped_reason = "visit_budget"
                        break
                    if not followup_queue and not initial_queue and not self._in_flight_qids and not self._paused:
                        stopped_reason = "completed"
                        break

                    wait_timeout = 0.05
                    if not self._paused and time_budget > 0.0:
                        wait_timeout = min(wait_timeout, max(0.001, time_budget - elapsed))
                    self._cond.wait(timeout=wait_timeout)

        except Exception:
            stopped_reason = "error"
        finally:
            with self._cond:
                if self._active_segment_start is not None:
                    self._active_elapsed_accum += max(0.0, time.perf_counter() - self._active_segment_start)
                    self._active_segment_start = None
                leftover_qids = list(self._in_flight_qids.keys())
                self._in_flight_qids.clear()
                self._telemetry.in_flight = 0
                self._telemetry.running = False
                self._telemetry.paused = False
                self._telemetry.stopped_reason = stopped_reason
                self._sync_elapsed_unlocked()
                final_snap = self._telemetry.snapshot()
                self._done_event.set()
                self._cond.notify_all()

            self._cancel_queries(leftover_qids)
            self._emit_progress(final_snap, None)
