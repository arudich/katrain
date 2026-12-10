"""Composable bell-distribution sorting for Deep Joseki Teacher results.

Each criterion defines a normalized discrete probability-mass bell summing to 1.0:
  - Game Phase (Opening @ 0%, Middlegame @ 50%, Endgame @ 100%):
    weights within Game Phase form a normalized phase mixture `P_phase(turn)`.
  - Player Skill: bell over monotonic rank `[-29..18]` (`30k..9p`) centered at `ideal_rank`
    (default `9p` = `18` with weight `1.0`).
  - Points Lost: half-bell centered at `0.0` points lost (`[0.0 .. 5.0]` pts).
  - Surrounding Thickness: smooth-bubble continuous 2D outward ray-traced radiance
    `tau = R_B - R_W`, with target bells for `B`, `even`, or `W`.

Independent feature axes combine multiplicatively (`sum_axis w_axis * ln P_axis`), so a
high-rank game in the opening (`P_end ~ 0`) never crowds out genuine endgame games when
sorting by Endgame (and an empty opening board never crowds out thick boards when sorting
by Thickness), while single-axis sorts remain strictly monotonic in that bell's mass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from katrain.joseki.ranks import (
    MAX_RANK_VAL,
    MIN_RANK_VAL,
    RANK_UNKNOWN_SENTINEL,
    format_rank_val,
)
from katrain.joseki.thickness import SmoothBubbleRayTracer, get_bubble_ray_tracer

PHASE_BINS = 101  # 0%, 1%, ..., 100% of a specific game's length
MIN_FULL_GAME_TURNS = 180  # Prevents early resignations/disconnects (e.g. T23/24) from masquerading as Endgame
PHASE_SIGMA = 0.18
SKILL_SIGMA = 9.0

LOSS_BINS = 101
LOSS_MAX_PTS = 5.0
LOSS_SIGMA = 0.85

THICK_BINS = 101
THICK_RANGE = 0.45  # Clamped net radiance tau = R_B - R_W in [-0.45, +0.45]
THICK_SIGMA = 0.11

_LOG_FLOOR = 1e-12


def _build_normalized_grid_bell(
    num_bins: int,
    x_min: float,
    x_max: float,
    center: float,
    sigma: float,
) -> Tuple[float, ...]:
    step = (x_max - x_min) / max(1, num_bins - 1)
    raw = [math.exp(-0.5 * (((x_min + i * step) - center) / sigma) ** 2) for i in range(num_bins)]
    total = sum(raw)
    return tuple(v / total for v in raw)


OPENING_PHASE_DIST: Tuple[float, ...] = _build_normalized_grid_bell(PHASE_BINS, 0.0, 1.0, 0.0, PHASE_SIGMA)
MIDGAME_PHASE_DIST: Tuple[float, ...] = _build_normalized_grid_bell(PHASE_BINS, 0.0, 1.0, 0.5, PHASE_SIGMA)
ENDGAME_PHASE_DIST: Tuple[float, ...] = _build_normalized_grid_bell(PHASE_BINS, 0.0, 1.0, 1.0, PHASE_SIGMA)

LOSS_ZERO_DIST: Tuple[float, ...] = _build_normalized_grid_bell(LOSS_BINS, 0.0, LOSS_MAX_PTS, 0.0, LOSS_SIGMA)

THICK_B_DIST: Tuple[float, ...] = _build_normalized_grid_bell(
    THICK_BINS, -THICK_RANGE, THICK_RANGE, +THICK_RANGE, THICK_SIGMA
)
THICK_EVEN_DIST: Tuple[float, ...] = _build_normalized_grid_bell(
    THICK_BINS, -THICK_RANGE, THICK_RANGE, 0.0, THICK_SIGMA
)
THICK_W_DIST: Tuple[float, ...] = _build_normalized_grid_bell(
    THICK_BINS, -THICK_RANGE, THICK_RANGE, -THICK_RANGE, THICK_SIGMA
)

_SKILL_DIST_CACHE: Dict[int, Dict[int, float]] = {}


def skill_distribution(ideal_rank: int, sigma: float = SKILL_SIGMA) -> Dict[int, float]:
    """Normalized discrete bell distribution over `MIN_RANK_VAL .. MAX_RANK_VAL` summing to 1.0."""
    clamped_ideal = max(MIN_RANK_VAL, min(MAX_RANK_VAL, int(ideal_rank)))
    cached = _SKILL_DIST_CACHE.get(clamped_ideal)
    if cached is not None and sigma == SKILL_SIGMA:
        return cached

    raw: Dict[int, float] = {}
    total = 0.0
    for r in range(MIN_RANK_VAL, MAX_RANK_VAL + 1):
        val = math.exp(-0.5 * ((r - clamped_ideal) / sigma) ** 2)
        raw[r] = val
        total += val

    dist = {r: v / total for r, v in raw.items()}
    if sigma == SKILL_SIGMA:
        _SKILL_DIST_CACHE[clamped_ideal] = dist
    return dist


def phase_bin_index(turn: int, num_turns: int) -> int:
    if num_turns <= 0:
        return 0
    denom = float(max(num_turns, MIN_FULL_GAME_TURNS))
    frac = max(0.0, min(1.0, float(turn) / denom))
    return int(round(frac * (PHASE_BINS - 1)))


def phase_masses_at_turn(turn: int, num_turns: int) -> Tuple[float, float, float]:
    """Return `(opening_mass, midgame_mass, endgame_mass)` for `turn` within a `num_turns` game."""
    b_idx = phase_bin_index(turn, num_turns)
    return (OPENING_PHASE_DIST[b_idx], MIDGAME_PHASE_DIST[b_idx], ENDGAME_PHASE_DIST[b_idx])


def loss_mass(points_lost: float) -> float:
    """Return half-bell probability mass peaked at `0.0` points lost."""
    clamped = max(0.0, min(LOSS_MAX_PTS, float(points_lost)))
    idx = int(round((clamped / LOSS_MAX_PTS) * (LOSS_BINS - 1)))
    return LOSS_ZERO_DIST[idx]


def thickness_mass(net_tau: float, target: str = "B") -> float:
    """Return probability mass for `net_tau = R_B - R_W` under target `'B'`, `'even'`, or `'W'`."""
    clamped = max(-THICK_RANGE, min(THICK_RANGE, float(net_tau)))
    frac = (clamped + THICK_RANGE) / (2.0 * THICK_RANGE)
    idx = int(round(frac * (THICK_BINS - 1)))
    t_norm = target.strip().lower()
    if t_norm == "w":
        return THICK_W_DIST[idx]
    if t_norm == "even":
        return THICK_EVEN_DIST[idx]
    return THICK_B_DIST[idx]


def skill_mass_for_ranks(
    black_rank: Optional[int],
    white_rank: Optional[int],
    ideal_rank: int,
) -> float:
    """Return average skill probability mass for a game's `(black_rank, white_rank)`."""
    dist = skill_distribution(ideal_rank)
    known = [
        dist[max(MIN_RANK_VAL, min(MAX_RANK_VAL, r))]
        for r in (black_rank, white_rank)
        if r is not None and r != RANK_UNKNOWN_SENTINEL
    ]
    if not known:
        return min(dist.values()) * 0.1
    return sum(known) / len(known)


@dataclass(frozen=True)
class JosekiSortConfig:
    """User-configurable weights and targets for sorting results."""

    opening_weight: float = 0.0
    midgame_weight: float = 0.0
    endgame_weight: float = 0.0
    skill_weight: float = 1.0
    ideal_rank: int = MAX_RANK_VAL  # 9p = 18
    loss_weight: float = 0.0
    thickness_weight: float = 0.0
    thickness_target: str = "B"  # "B", "even", or "W"

    @property
    def uses_turn_specific_signals(self) -> bool:
        return (
            self.opening_weight != 0.0
            or self.midgame_weight != 0.0
            or self.endgame_weight != 0.0
            or self.loss_weight != 0.0
            or self.thickness_weight != 0.0
        )

    def score_turn(
        self,
        turn: int,
        num_turns: int,
        black_rank: Optional[int],
        white_rank: Optional[int],
        points_lost: float = 0.0,
        net_thickness: Optional[float] = None,
    ) -> float:
        """Compute log-probability product across active feature axes (`higher == better match`)."""
        log_score = 0.0

        # 1. Game-Phase Mixture Axis (`Open`, `Mid`, `End` combine additively on [0..1], then multiplicatively with other axes)
        if self.opening_weight != 0.0 or self.midgame_weight != 0.0 or self.endgame_weight != 0.0:
            m_open, m_mid, m_end = phase_masses_at_turn(turn, num_turns)
            pos_pairs = [
                (w, m)
                for w, m in (
                    (self.opening_weight, m_open),
                    (self.midgame_weight, m_mid),
                    (self.endgame_weight, m_end),
                )
                if w > 0.0
            ]
            if pos_pairs:
                w_pos = sum(w for w, _m in pos_pairs)
                p_mix = sum(w * m for w, m in pos_pairs) / w_pos
                log_score += w_pos * math.log(max(_LOG_FLOOR, p_mix))
            for w, m in (
                (self.opening_weight, m_open),
                (self.midgame_weight, m_mid),
                (self.endgame_weight, m_end),
            ):
                if w < 0.0:
                    log_score += w * math.log(max(_LOG_FLOOR, m))

        # 2. Player Skill Axis
        if self.skill_weight != 0.0:
            p_skill = skill_mass_for_ranks(black_rank, white_rank, self.ideal_rank)
            log_score += self.skill_weight * math.log(max(_LOG_FLOOR, p_skill))

        # 3. Points Lost Axis
        if self.loss_weight != 0.0:
            p_loss = loss_mass(points_lost)
            log_score += self.loss_weight * math.log(max(_LOG_FLOOR, p_loss))

        # 4. Smooth-Bubble Ray-Traced Surrounding Thickness Axis
        if self.thickness_weight != 0.0 and net_thickness is not None:
            p_thick = thickness_mass(net_thickness, self.thickness_target)
            log_score += self.thickness_weight * math.log(max(_LOG_FLOOR, p_thick))

        return log_score

    def summary_names(self) -> str:
        """What is being sorted by, without the weights (e.g. `Mid game, Skill`)."""
        parts = [
            name
            for weight, name in (
                (self.opening_weight, "Opening"),
                (self.midgame_weight, "Mid game"),
                (self.endgame_weight, "Endgame"),
                (self.skill_weight, "Skill"),
                (self.loss_weight, "Points lost"),
                (self.thickness_weight, "Thickness"),
            )
            if weight != 0.0
        ]
        return ", ".join(parts) if parts else "Default order"

    def summary_label(self) -> str:
        parts: List[str] = []
        if self.opening_weight != 0.0:
            parts.append(f"Open×{self.opening_weight:g}")
        if self.midgame_weight != 0.0:
            parts.append(f"Mid×{self.midgame_weight:g}")
        if self.endgame_weight != 0.0:
            parts.append(f"End×{self.endgame_weight:g}")
        if self.skill_weight != 0.0:
            parts.append(f"Skill({format_rank_val(self.ideal_rank)})×{self.skill_weight:g}")
        if self.loss_weight != 0.0:
            parts.append(f"Loss×{self.loss_weight:g}")
        if self.thickness_weight != 0.0:
            tlbl = {"b": "B", "w": "W", "even": "Even"}.get(self.thickness_target.lower(), "B")
            parts.append(f"Thick({tlbl})×{self.thickness_weight:g}")
        return ", ".join(parts) if parts else "Default Order"


def maybe_get_tracer(sort_cfg: JosekiSortConfig, mask_bb: int) -> Optional[SmoothBubbleRayTracer]:
    if sort_cfg.thickness_weight == 0.0 or not mask_bb:
        return None
    return get_bubble_ray_tracer(mask_bb)


def sample_span_turns(start_turn: int, end_turn: int) -> List[int]:
    """Return representative turns across `[start_turn, end_turn]` covering start, interior, and end."""
    if end_turn <= start_turn:
        return [start_turn]
    span_len = end_turn - start_turn
    if span_len == 1:
        return [start_turn, end_turn]
    if span_len <= 4:
        return sorted({start_turn, (start_turn + end_turn) // 2, end_turn})
    return sorted(
        {
            start_turn,
            start_turn + span_len // 3,
            start_turn + (2 * span_len) // 3,
            end_turn,
        }
    )


def best_turn_and_score_for_span(
    sp,
    sort_cfg: JosekiSortConfig,
    tracer: Optional[SmoothBubbleRayTracer] = None,
) -> Tuple[int, float]:
    """Evaluate `sp` across its sampled turns at each turn's OWN board state and return `(best_turn, best_score)`."""
    g = sp.game
    cand_turns = sample_span_turns(sp.start_turn, sp.end_turn)
    states_by_t = g.board_states_at_turns(cand_turns) if tracer is not None else {}

    best_t = sp.start_turn
    best_sc = -1e300
    for t in cand_turns:
        net_tau: Optional[float] = None
        if tracer is not None:
            gb, gw = states_by_t.get(t, (g.init_b, g.init_w))
            net_tau = tracer.net_thickness_game_board(
                gb,
                gw,
                sp.transform.d4_id,
                sp.transform.color_swap,
                cache_key=(g.uid, t),
            )
        sc = sort_cfg.score_turn(
            t,
            g.num_turns,
            g.black_rank,
            g.white_rank,
            net_thickness=net_tau,
        )
        if sc > best_sc:
            best_sc = sc
            best_t = t
    return best_t, best_sc


def best_turn_in_span(sp, sort_cfg: JosekiSortConfig, mask_bb: int = 0) -> int:
    """Return the specific turn inside `sp` that best matches `sort_cfg`."""
    if not sort_cfg.uses_turn_specific_signals:
        return sp.start_turn
    tracer = maybe_get_tracer(sort_cfg, mask_bb)
    best_t, _sc = best_turn_and_score_for_span(sp, sort_cfg, tracer)
    return best_t


def sort_explorer_games(games: Sequence, sort_cfg: JosekiSortConfig, mask_bb: int = 0) -> List:
    """Return sorted copy of `MatchedExplorerGame`s, ordering each game's `valid_turns` by score."""
    from katrain.joseki.explorer import MatchedExplorerGame

    tracer = maybe_get_tracer(sort_cfg, mask_bb)
    scored_games: List[Tuple[Tuple[int, float, float, int], MatchedExplorerGame]] = []

    for mg in games:
        g = mg.game
        states_by_t = g.board_states_at_turns([vt.turn for vt in mg.valid_turns]) if tracer is not None else {}
        turn_scores: Dict[int, float] = {}
        for vt in mg.valid_turns:
            net_tau: Optional[float] = None
            if tracer is not None:
                gb, gw = states_by_t.get(vt.turn, (g.init_b, g.init_w))
                net_tau = tracer.net_thickness_game_board(
                    gb,
                    gw,
                    vt.span.transform.d4_id,
                    vt.span.transform.color_swap,
                    cache_key=(g.uid, vt.turn),
                )
            turn_scores[id(vt)] = sort_cfg.score_turn(
                vt.turn,
                g.num_turns,
                g.black_rank,
                g.white_rank,
                points_lost=getattr(vt, "sort_loss", vt.line_loss),
                net_thickness=net_tau,
            )

        if sort_cfg.uses_turn_specific_signals and len(mg.valid_turns) > 1:
            ordered_turns = sorted(
                mg.valid_turns,
                key=lambda vt: (-turn_scores[id(vt)], vt.line_loss, vt.turn),
            )
        else:
            ordered_turns = sorted(mg.valid_turns, key=lambda vt: (vt.turn, vt.line_loss))

        best_score = max(turn_scores.values(), default=0.0)
        cloned = MatchedExplorerGame(game=g, valid_turns=ordered_turns)
        # The games on screen are always listed by how little the best local move loses in the moment
        # shown for each game (to the 0.1pt shown on the stones); the Sort By score breaks ties.
        shown = ordered_turns[0] if ordered_turns else None
        shown_loss = 0.0
        if shown is not None:
            best_total = getattr(shown, "best_local_loss", None)
            # Loss of the best next local move on its own (the number on the stone); until any local move
            # has been evaluated for this moment, fall back to what the line has lost so far.
            shown_loss = round(shown.line_loss if best_total is None else best_total - shown.line_loss, 1)
        key = (
            1 if g.has_bot_player else 0,
            shown_loss,
            -best_score,
            g.uid,
        )
        scored_games.append((key, cloned))

    scored_games.sort(key=lambda kv: kv[0])
    return [mg for _k, mg in scored_games]


def sort_pattern_spans(spans: Sequence, sort_cfg: JosekiSortConfig, mask_bb: int = 0) -> List:
    """Return sorted copy of Step-1 `MatchSpan`s according to `sort_cfg`."""
    tracer = maybe_get_tracer(sort_cfg, mask_bb)
    if tracer is not None and len(spans) > 3500:
        # Fast pre-sort by non-thickness signals first so ray-tracing evaluates the top 3,500 candidates in <0.3s
        pre_cfg = JosekiSortConfig(
            opening_weight=sort_cfg.opening_weight,
            midgame_weight=sort_cfg.midgame_weight,
            endgame_weight=sort_cfg.endgame_weight,
            skill_weight=sort_cfg.skill_weight,
            ideal_rank=sort_cfg.ideal_rank,
            loss_weight=sort_cfg.loss_weight,
            thickness_weight=0.0,
        )
        pre_scored = [
            (
                (
                    1 if sp.game.has_bot_player else 0,
                    -best_turn_and_score_for_span(sp, pre_cfg, None)[1],
                    sp.game.uid,
                    sp.start_turn,
                ),
                sp,
            )
            for sp in spans
        ]
        pre_scored.sort(key=lambda kv: kv[0])
        head = [sp for _k, sp in pre_scored[:3500]]
        tail = [sp for _k, sp in pre_scored[3500:]]
    else:
        head = list(spans)
        tail = []

    scored: List[Tuple[Tuple[int, float, int, int], object]] = []
    for s_idx, sp in enumerate(head):
        if (s_idx & 0x1FF) == 0 and s_idx > 0:
            import time as _time

            _time.sleep(0.0005)
        g = sp.game
        _best_t, best_score = best_turn_and_score_for_span(sp, sort_cfg, tracer)
        key = (1 if g.has_bot_player else 0, -best_score, g.uid, sp.start_turn)
        scored.append((key, sp))
    scored.sort(key=lambda kv: kv[0])
    return [sp for _k, sp in scored] + tail


def sort_ai_matches(ai_matches: Sequence, sort_cfg: JosekiSortConfig, mask_bb: int = 0) -> List:
    """Return sorted copy of `AIMatchedPosition`s according to `sort_cfg`."""
    tracer = maybe_get_tracer(sort_cfg, mask_bb)
    scored: List[Tuple[Tuple[int, float, float, int, int], object]] = []
    for m in ai_matches:
        g = m.span.game
        net_tau: Optional[float] = None
        if tracer is not None:
            net_tau = tracer.net_thickness_user_board(m.board_b, m.board_w)
        pts_lost = max(0.0, float(m.best_local_move.points_lost))
        sc = sort_cfg.score_turn(
            m.turn,
            g.num_turns,
            g.black_rank,
            g.white_rank,
            points_lost=pts_lost,
            net_thickness=net_tau,
        )
        key = (
            1 if g.has_bot_player else 0,
            -sc,
            pts_lost,
            g.uid,
            m.turn,
        )
        scored.append((key, m))
    scored.sort(key=lambda kv: kv[0])
    return [m for _k, m in scored]
