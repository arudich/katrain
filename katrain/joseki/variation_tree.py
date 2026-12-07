"""Local AI continuation extraction, rollout expansion, and aggregated joseki variation tree.

Checkpoint 3 of Deep Joseki Teacher:
Takes User-Space `AIMatchedPosition`s approved by `katrain.joseki.ai_filter`, extracts
local move sequences inside the highlighted `mask_bb` (optionally rolling out deeper
continuations step-by-step with KataGo), and aggregates all variations into a single
`JosekiVariationTree` linking every variation prefix back to the dataset games where
KataGo recommended it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from katrain.core.engine import BaseEngine
from katrain.joseki.ai_filter import (
    AIFilterParams,
    AIMatchedPosition,
    LocalMoveCandidate,
    QueryFn,
    clamp_katago_komi,
    evaluate_mcts_response,
    gtp_to_coord,
)
from katrain.joseki.dataset import FastBoard19
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    Coord,
    bb_to_coords,
    coord_to_gtp,
)

ROOT_MOVE_GTP = "ROOT"
TENUKI_MOVE_GTP = "TENUKI"

TENUKI_STOP = "stop_on_tenuki"
TENUKI_INSERT_MARKER = "insert_tenuki_marker"

TENUKI_HANDLING_MODES: Tuple[str, ...] = (
    TENUKI_STOP,
    TENUKI_INSERT_MARKER,
)


def opposite_player(player: str) -> str:
    """Return the opposing stone color ('W' for 'B', 'B' for 'W')."""
    p = player.strip().upper()
    if p == "B":
        return "W"
    if p == "W":
        return "B"
    raise ValueError(f"Invalid player color: {player!r}")


def _normalize_first_player_filter(player: Optional[str]) -> Optional[str]:
    if player is None:
        return None
    s = player.strip().upper()
    if not s or s == "ALL":
        return None
    if s in ("B", "BLACK"):
        return "B"
    if s in ("W", "WHITE"):
        return "W"
    raise ValueError(f"Invalid player filter: {player!r}")


def _is_coord_in_mask(coord: Optional[Coord], mask_bb: int) -> bool:
    if coord is None or mask_bb == 0:
        return False
    x, y = coord
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        return False
    return bool(mask_bb & BIT[y * BOARD_SIZE + x])


@dataclass
class VariationTreeParams:
    """Configuration for local candidate selection, PV extraction, and tree aggregation."""

    # Candidate filtering per AIMatchedPosition
    max_candidate_points_lost: float = 0.75
    branch_points_lost_tolerance: float = 0.5
    max_branches_per_position: int = 3
    min_candidate_visits: int = 1

    # PV sequence extraction inside mask_bb
    tenuki_handling: str = TENUKI_STOP
    max_depth: int = 8


@dataclass(frozen=True)
class LocalSequenceStep:
    """One move (or `TENUKI` marker) inside a User-Space local variation sequence."""

    player: str  # "B" or "W"
    coord: Optional[Coord]  # (x, y) in 0..18, or None when move_gtp == "TENUKI"
    move_gtp: str  # Canonical GTP (e.g. "C17") or "TENUKI"


@dataclass(frozen=True)
class ExtractedLocalSequence:
    """Extracted local sequence from a single candidate PV relative to `mask_bb`."""

    steps: Tuple[LocalSequenceStep, ...]
    ended_by_tenuki: bool = False
    tenuki_player: Optional[str] = None
    tenuki_move_gtp: Optional[str] = None
    used_tenuki_marker: bool = False


@dataclass(frozen=True)
class VariationOccurrence:
    """Links a `JosekiVariationNode` to a dataset `AIMatchedPosition` and `LocalMoveCandidate`."""

    ai_match: AIMatchedPosition
    candidate: LocalMoveCandidate
    pv_prefix: List[Tuple[str, Optional[Coord]]]
    ended_by_tenuki_here: bool = False
    tenuki_player: Optional[str] = None
    tenuki_move_gtp: Optional[str] = None


@dataclass(eq=False)
class JosekiVariationNode:
    """One node in an aggregated `JosekiVariationTree`."""

    node_id: int = 0
    parent: Optional["JosekiVariationNode"] = field(default=None, repr=False, compare=False)
    player: Optional[str] = None
    move_gtp: str = ROOT_MOVE_GTP
    coord: Optional[Coord] = None
    depth: int = 0
    children: Dict[Tuple[str, str], "JosekiVariationNode"] = field(default_factory=dict)
    occurrences: List[VariationOccurrence] = field(default_factory=list)
    tenuki_count: int = 0

    def __repr__(self) -> str:
        return (
            f"JosekiVariationNode(id={self.node_id}, depth={self.depth}, "
            f"player={self.player!r}, move_gtp={self.move_gtp!r}, "
            f"games={self.game_count}, children={len(self.children)})"
        )

    @property
    def is_root(self) -> bool:
        return self.depth == 0 or self.parent is None

    @property
    def is_tenuki(self) -> bool:
        return self.move_gtp == TENUKI_MOVE_GTP

    @property
    def game_count(self) -> int:
        return len(self.occurrences)

    @property
    def span_count(self) -> int:
        return len(
            {
                (
                    occ.ai_match.span.game.uid,
                    occ.ai_match.span.start_turn,
                    occ.ai_match.span.end_turn,
                )
                for occ in self.occurrences
            }
        )

    @property
    def unique_games_count(self) -> int:
        return len({occ.ai_match.span.game.uid for occ in self.occurrences})

    @property
    def avg_points_lost(self) -> float:
        if not self.occurrences:
            return 0.0
        return sum(occ.candidate.points_lost for occ in self.occurrences) / len(self.occurrences)

    @property
    def min_points_lost(self) -> float:
        if not self.occurrences:
            return 0.0
        return min(occ.candidate.points_lost for occ in self.occurrences)

    @property
    def avg_visits(self) -> float:
        if not self.occurrences:
            return 0.0
        return sum(occ.candidate.visits for occ in self.occurrences) / len(self.occurrences)

    @property
    def avg_score_lead_black(self) -> float:
        if not self.occurrences:
            return 0.0
        return sum(occ.candidate.score_lead_black for occ in self.occurrences) / len(self.occurrences)

    @property
    def avg_winrate_black(self) -> float:
        if not self.occurrences:
            return 0.5
        return sum(occ.candidate.winrate_black for occ in self.occurrences) / len(self.occurrences)

    @property
    def global_best_ratio(self) -> float:
        if not self.occurrences:
            return 0.0
        return sum(1 for occ in self.occurrences if occ.candidate.is_global_best) / len(self.occurrences)

    @property
    def tenuki_ratio(self) -> float:
        if not self.occurrences:
            return 0.0
        return self.tenuki_count / len(self.occurrences)

    def sequence_from_root(self) -> List[Tuple[str, Optional[Coord], str]]:
        """Return `[(player, coord, move_gtp), ...]` from depth 1 up to `self.depth`."""
        chain: List[Tuple[str, Optional[Coord], str]] = []
        cur: Optional[JosekiVariationNode] = self
        while cur is not None and cur.parent is not None:
            if cur.player is not None:
                chain.append((cur.player, cur.coord, cur.move_gtp))
            cur = cur.parent
        chain.reverse()
        return chain

    def apply_to_bitboards(
        self,
        base_b: int,
        base_w: int,
        strict: bool = False,
    ) -> Tuple[int, int]:
        """Replay `sequence_from_root()` on `(base_b, base_w)` via `FastBoard19` (handling captures)."""
        board = FastBoard19(base_b, base_w)
        for player, coord, _move_gtp in self.sequence_from_root():
            is_white = player == "W"
            if coord is None:
                board.play_idx(is_white, None, strict=strict)
            else:
                idx = coord[1] * BOARD_SIZE + coord[0]
                board.play_idx(is_white, idx, strict=strict)
        return (board.black, board.white)

    def format_sequence_str(self, separator: str = " -> ") -> str:
        seq = self.sequence_from_root()
        if not seq:
            return ROOT_MOVE_GTP
        return separator.join(f"{player} {move_gtp}" for player, _coord, move_gtp in seq)

    def format_summary_line(self) -> str:
        if self.is_root:
            return f"{ROOT_MOVE_GTP} ({self.game_count} matches, {self.unique_games_count} games)"
        loss_tag = (
            "TOP"
            if self.avg_points_lost <= 0.005 and self.global_best_ratio >= 0.999
            else (f"{self.avg_points_lost:+.2f}pt")
        )
        tenuki_tag = f", {self.tenuki_count} tenuki" if self.tenuki_count > 0 else ""
        return (
            f"{self.player} {self.move_gtp}  "
            f"({self.game_count}x / {self.unique_games_count}g, {loss_tag}, {self.avg_visits:.0f}v{tenuki_tag})"
        )


@dataclass
class JosekiVariationTree:
    """Aggregated variation tree of AI-recommended local continuations inside `mask_bb`."""

    root: JosekiVariationNode
    mask_bb: int
    params: VariationTreeParams
    nodes_by_id: Dict[int, JosekiVariationNode] = field(default_factory=dict)
    total_matches_input: int = 0
    matched_positions_used: int = 0
    total_branches_added: int = 0

    @property
    def node_count(self) -> int:
        return len(self.nodes_by_id)

    @property
    def move_node_count(self) -> int:
        return max(0, len(self.nodes_by_id) - 1)

    @property
    def max_depth_reached(self) -> int:
        if not self.nodes_by_id:
            return 0
        return max(node.depth for node in self.nodes_by_id.values())

    def get_node(self, node_id: int) -> Optional[JosekiVariationNode]:
        return self.nodes_by_id.get(node_id)

    def find_path(self, sequence: Sequence[Tuple[str, str]]) -> Optional[JosekiVariationNode]:
        """Look up a node by `[(player, move_gtp), ...]` starting from `self.root`."""
        cur = self.root
        for raw_player, raw_gtp in sequence:
            p = raw_player.strip().upper()
            coord = gtp_to_coord(raw_gtp)
            gtp = coord_to_gtp(coord) if coord is not None else raw_gtp.strip().upper()
            nxt = cur.children.get((p, gtp))
            if nxt is None:
                return None
            cur = nxt
        return cur

    def first_players_present(self) -> List[str]:
        seen: List[str] = []
        for player, _gtp in self.root.children:
            if player not in seen:
                seen.append(player)
        return seen

    def flatten_for_display(
        self,
        include_root: bool = False,
        max_depth: Optional[int] = None,
        collapsed_node_ids: Optional[Set[int]] = None,
        ascii_only: bool = False,
    ) -> List[Tuple[JosekiVariationNode, int, str]]:
        """Flatten the tree in pre-order DFS into `(node, indent_level, branch_prefix_str)` rows."""
        rows: List[Tuple[JosekiVariationNode, int, str]] = []
        collapsed = collapsed_node_ids or set()

        pipe_seg = "|  " if ascii_only else "│  "
        space_seg = "   "
        tee_seg = "+- " if ascii_only else "├─ "
        elbow_seg = "`- " if ascii_only else "└─ "

        def _walk(
            node: JosekiVariationNode,
            indent_level: int,
            ancestor_has_more: List[bool],
            is_last_sibling: bool,
        ) -> None:
            if max_depth is not None and node.depth > max_depth:
                return

            if indent_level <= 0:
                prefix = ""
            else:
                parts = [pipe_seg if has_more else space_seg for has_more in ancestor_has_more]
                parts.append(elbow_seg if is_last_sibling else tee_seg)
                prefix = "".join(parts)

            rows.append((node, indent_level, prefix))

            if node.node_id in collapsed:
                return
            if max_depth is not None and node.depth >= max_depth:
                return

            child_list = list(node.children.values())
            last_idx = len(child_list) - 1
            for idx, child in enumerate(child_list):
                child_is_last = idx == last_idx
                next_ancestors = ancestor_has_more if indent_level == 0 else [*ancestor_has_more, not is_last_sibling]
                _walk(child, indent_level + 1, next_ancestors, child_is_last)

        if include_root:
            _walk(self.root, 0, [], True)
        else:
            top_children = list(self.root.children.values())
            last_top = len(top_children) - 1
            for idx, child in enumerate(top_children):
                _walk(child, 0, [], idx == last_top)

        return rows

    def filter_by_first_player(self, player: Optional[str]) -> "JosekiVariationTree":
        """Return a new `JosekiVariationTree` keeping only top-level branches started by `player` ('B'/'W'/None)."""
        target = _normalize_first_player_filter(player)
        new_root = JosekiVariationNode(
            node_id=0,
            parent=None,
            player=None,
            move_gtp=ROOT_MOVE_GTP,
            coord=None,
            depth=0,
            occurrences=[
                occ for occ in self.root.occurrences if target is None or occ.ai_match.player_to_move.upper() == target
            ],
            tenuki_count=0,
        )

        def _clone_subtree(src: JosekiVariationNode, parent: JosekiVariationNode) -> JosekiVariationNode:
            cloned = JosekiVariationNode(
                node_id=0,
                parent=parent,
                player=src.player,
                move_gtp=src.move_gtp,
                coord=src.coord,
                depth=src.depth,
                occurrences=list(src.occurrences),
                tenuki_count=src.tenuki_count,
            )
            for key, child in src.children.items():
                cloned.children[key] = _clone_subtree(child, cloned)
            return cloned

        branches_added = 0
        for (child_player, child_gtp), child_node in self.root.children.items():
            if target is None or child_player == target:
                new_root.children[(child_player, child_gtp)] = _clone_subtree(child_node, new_root)
                branches_added += child_node.game_count

        nodes_by_id = _assign_stable_node_ids(new_root)
        return JosekiVariationTree(
            root=new_root,
            mask_bb=self.mask_bb,
            params=replace(self.params),
            nodes_by_id=nodes_by_id,
            total_matches_input=self.total_matches_input,
            matched_positions_used=len(new_root.occurrences),
            total_branches_added=branches_added,
        )


def select_position_candidates(
    ai_match: AIMatchedPosition,
    params: VariationTreeParams,
) -> List[LocalMoveCandidate]:
    """Select local move candidates from `ai_match` passing points-lost and branch caps."""
    max_branches = int(params.max_branches_per_position)
    if max_branches <= 0:
        return []

    raw_pool: List[LocalMoveCandidate] = []
    seen_gtps: Set[str] = set()

    for cand in [ai_match.best_local_move, *ai_match.local_candidates]:
        if cand is None:
            continue
        norm_gtp = coord_to_gtp(cand.coord)
        if norm_gtp in seen_gtps:
            continue
        seen_gtps.add(norm_gtp)
        raw_pool.append(cand)

    if not raw_pool:
        return []

    best_loss = raw_pool[0].points_lost
    min_visits = max(0, int(params.min_candidate_visits))
    selected: List[LocalMoveCandidate] = []

    for idx, cand in enumerate(raw_pool):
        if cand.visits < min_visits and not (idx == 0 and cand.visits == 0):
            continue
        if not cand.is_global_best and cand.points_lost > params.max_candidate_points_lost:
            continue
        if idx > 0 and (cand.points_lost - best_loss) > params.branch_points_lost_tolerance:
            continue
        selected.append(cand)
        if len(selected) >= max_branches:
            break

    return selected


def extract_local_pv_sequence(
    pv: Sequence[str],
    initial_player: str,
    mask_bb: int,
    tenuki_handling: str = TENUKI_STOP,
    max_depth: int = 8,
) -> ExtractedLocalSequence:
    """Extract the local move sequence inside `mask_bb` from a KataGo principal variation.

    - `tenuki_handling == "stop_on_tenuki"`:
      Stops the variation as soon as a PV move leaves `mask_bb` or passes, recording
      `ended_by_tenuki = True` and the tenuki move.
    - `tenuki_handling == "insert_tenuki_marker"`:
      Allows at most one `"TENUKI"` marker node if play leaves `mask_bb` and a later PV move
      returns inside `mask_bb` within `max_depth`. If play never returns to `mask_bb`, stops
      at the last local move without appending a dangling `"TENUKI"` leaf.
    """
    if tenuki_handling not in TENUKI_HANDLING_MODES:
        raise ValueError(f"Unknown tenuki_handling mode: {tenuki_handling!r}")

    start_p = initial_player.strip().upper()
    opp_p = opposite_player(start_p)
    eff_mask = int(mask_bb) & FULL_BOARD_MASK
    depth_cap = max(0, int(max_depth))

    if not pv or eff_mask == 0 or depth_cap == 0:
        return ExtractedLocalSequence(steps=())

    parsed_pv: List[Tuple[str, Optional[Coord], str, bool]] = []
    for idx, raw_mv in enumerate(pv):
        pl = start_p if (idx % 2 == 0) else opp_p
        coord = gtp_to_coord(raw_mv)
        canonical_gtp = coord_to_gtp(coord)  # "Pass" when coord is None
        in_mask = _is_coord_in_mask(coord, eff_mask)
        parsed_pv.append((pl, coord, canonical_gtp, in_mask))

    steps: List[LocalSequenceStep] = []
    used_marker = False
    i = 0
    n = len(parsed_pv)

    while i < n:
        pl, coord, canonical_gtp, in_mask = parsed_pv[i]

        if len(steps) >= depth_cap:
            if not in_mask:
                return ExtractedLocalSequence(
                    steps=tuple(steps),
                    ended_by_tenuki=True,
                    tenuki_player=pl,
                    tenuki_move_gtp=canonical_gtp,
                    used_tenuki_marker=used_marker,
                )
            return ExtractedLocalSequence(
                steps=tuple(steps),
                ended_by_tenuki=False,
                used_tenuki_marker=used_marker,
            )

        if in_mask and coord is not None:
            steps.append(LocalSequenceStep(player=pl, coord=coord, move_gtp=canonical_gtp))
            i += 1
            continue

        # Current PV move left `mask_bb` (tenuki or pass)
        if tenuki_handling == TENUKI_INSERT_MARKER and not used_marker and steps and (len(steps) + 2) <= depth_cap:
            return_idx: Optional[int] = None
            for j in range(i + 1, n):
                if parsed_pv[j][3] and parsed_pv[j][1] is not None:
                    return_idx = j
                    break
            if return_idx is not None:
                steps.append(LocalSequenceStep(player=pl, coord=None, move_gtp=TENUKI_MOVE_GTP))
                used_marker = True
                i = return_idx
                continue

        return ExtractedLocalSequence(
            steps=tuple(steps),
            ended_by_tenuki=True,
            tenuki_player=pl,
            tenuki_move_gtp=canonical_gtp,
            used_tenuki_marker=used_marker,
        )

    return ExtractedLocalSequence(
        steps=tuple(steps),
        ended_by_tenuki=False,
        used_tenuki_marker=used_marker,
    )


def _occurrence_sort_key(occ: VariationOccurrence) -> Tuple[int, bool, float, int, int, int]:
    return (
        1 if occ.ai_match.span.game.has_bot_player else 0,
        not occ.candidate.is_global_best,
        occ.candidate.points_lost,
        -occ.candidate.visits,
        occ.ai_match.span.game.uid,
        occ.ai_match.turn,
    )


def _child_sort_key(node: JosekiVariationNode) -> Tuple[int, int, float, float, str, str]:
    return (
        -node.game_count,
        -node.unique_games_count,
        node.avg_points_lost,
        -node.avg_visits,
        node.player or "",
        node.move_gtp,
    )


def _sort_tree_recursive(node: JosekiVariationNode) -> None:
    node.occurrences.sort(key=_occurrence_sort_key)
    for child in node.children.values():
        _sort_tree_recursive(child)
    if len(node.children) > 1:
        sorted_items = sorted(node.children.items(), key=lambda kv: _child_sort_key(kv[1]))
        node.children = dict(sorted_items)


def _assign_stable_node_ids(root: JosekiVariationNode) -> Dict[int, JosekiVariationNode]:
    nodes_by_id: Dict[int, JosekiVariationNode] = {}
    next_id = 0

    def _dfs(node: JosekiVariationNode) -> None:
        nonlocal next_id
        node.node_id = next_id
        nodes_by_id[next_id] = node
        next_id += 1
        for child in node.children.values():
            _dfs(child)

    _dfs(root)
    return nodes_by_id


def build_variation_tree(
    ai_matches: Sequence[AIMatchedPosition],
    mask_bb: int,
    params: Optional[VariationTreeParams] = None,
) -> JosekiVariationTree:
    """Aggregate `AIMatchedPosition`s into a sorted `JosekiVariationTree` inside `mask_bb`."""
    cfg = replace(params) if params is not None else VariationTreeParams()
    if cfg.tenuki_handling not in TENUKI_HANDLING_MODES:
        raise ValueError(f"Unknown tenuki_handling mode: {cfg.tenuki_handling!r}")

    eff_mask = int(mask_bb) & FULL_BOARD_MASK
    root = JosekiVariationNode(
        node_id=0,
        parent=None,
        player=None,
        move_gtp=ROOT_MOVE_GTP,
        coord=None,
        depth=0,
    )

    if not ai_matches or eff_mask == 0:
        nodes_by_id = _assign_stable_node_ids(root)
        return JosekiVariationTree(
            root=root,
            mask_bb=eff_mask,
            params=cfg,
            nodes_by_id=nodes_by_id,
            total_matches_input=len(ai_matches),
            matched_positions_used=0,
            total_branches_added=0,
        )

    positions_used = 0
    branches_added = 0

    for ai_match in ai_matches:
        selected_cands = select_position_candidates(ai_match, cfg)
        if not selected_cands:
            continue

        position_contributed = False
        first_used_cand: Optional[LocalMoveCandidate] = None

        for cand in selected_cands:
            raw_pv = list(cand.pv) if cand.pv else [cand.move_gtp]
            first_coord = gtp_to_coord(raw_pv[0]) if raw_pv else None
            if first_coord != cand.coord:
                raw_pv = [coord_to_gtp(cand.coord), *raw_pv]

            extracted = extract_local_pv_sequence(
                pv=raw_pv,
                initial_player=ai_match.player_to_move,
                mask_bb=eff_mask,
                tenuki_handling=cfg.tenuki_handling,
                max_depth=cfg.max_depth,
            )
            if not extracted.steps:
                continue

            if not position_contributed:
                position_contributed = True
                first_used_cand = cand

            branches_added += 1
            cur = root
            prefix_accum: List[Tuple[str, Optional[Coord]]] = []
            last_step_idx = len(extracted.steps) - 1

            for step_idx, step in enumerate(extracted.steps):
                key = (step.player, step.move_gtp)
                child = cur.children.get(key)
                if child is None:
                    child = JosekiVariationNode(
                        node_id=0,
                        parent=cur,
                        player=step.player,
                        move_gtp=step.move_gtp,
                        coord=step.coord,
                        depth=cur.depth + 1,
                    )
                    cur.children[key] = child

                prefix_accum.append((step.player, step.coord))
                is_terminal_tenuki = extracted.ended_by_tenuki and (step_idx == last_step_idx)
                child.occurrences.append(
                    VariationOccurrence(
                        ai_match=ai_match,
                        candidate=cand,
                        pv_prefix=list(prefix_accum),
                        ended_by_tenuki_here=is_terminal_tenuki,
                        tenuki_player=extracted.tenuki_player if is_terminal_tenuki else None,
                        tenuki_move_gtp=extracted.tenuki_move_gtp if is_terminal_tenuki else None,
                    )
                )
                if is_terminal_tenuki:
                    child.tenuki_count += 1
                cur = child

        if position_contributed and first_used_cand is not None:
            positions_used += 1
            root.occurrences.append(
                VariationOccurrence(
                    ai_match=ai_match,
                    candidate=first_used_cand,
                    pv_prefix=[],
                )
            )

    _sort_tree_recursive(root)
    nodes_by_id = _assign_stable_node_ids(root)
    return JosekiVariationTree(
        root=root,
        mask_bb=eff_mask,
        params=cfg,
        nodes_by_id=nodes_by_id,
        total_matches_input=len(ai_matches),
        matched_positions_used=positions_used,
        total_branches_added=branches_added,
    )


# --- Multi-Step Local Rollout Expander ---


@dataclass
class VariationExpanderTelemetry:
    """Live progress and budget counters for `VariationTreeExpander`."""

    positions_queued: int = 0
    branches_queued: int = 0
    branches_completed: int = 0
    rollout_steps_accepted: int = 0
    tenuki_stops: int = 0
    depth_cap_stops: int = 0
    queries_sent: int = 0
    queries_completed: int = 0
    queries_failed: int = 0
    in_flight: int = 0
    visits_spent: int = 0
    elapsed_sec: float = 0.0
    running: bool = False
    stopped_reason: str = ""

    def snapshot(self) -> "VariationExpanderTelemetry":
        return replace(self)


ExpanderProgressCallback = Callable[[VariationExpanderTelemetry], None]


def build_rollout_katago_query(
    base_b: int,
    base_w: int,
    initial_player: str,
    moves_played: Sequence[Tuple[str, str]],
    komi: float,
    rules: Any,
    max_visits: int,
    wide_root_noise: float = 0.02,
    max_time_per_query: float = 5.0,
    query_id: Optional[str] = None,
    priority: int = 0,
    include_policy: bool = False,
) -> Dict[str, Any]:
    """Build a User-Space KataGo analysis query at the end of `moves_played`."""
    initial_stones: List[List[str]] = []
    for coord in bb_to_coords(base_b):
        initial_stones.append(["B", coord_to_gtp(coord)])
    for coord in bb_to_coords(base_w):
        initial_stones.append(["W", coord_to_gtp(coord)])

    override_settings: Dict[str, Any] = {
        "reportAnalysisWinratesAs": "BLACK",
        "wideRootNoise": float(wide_root_noise),
    }
    if max_time_per_query > 0:
        override_settings["maxTime"] = float(max_time_per_query)

    moves_list = [[pl, gtp] for pl, gtp in moves_played]
    query: Dict[str, Any] = {
        "rules": rules,
        "priority": priority,
        "analyzeTurns": [len(moves_list)],
        "maxVisits": max(1, int(max_visits)),
        "komi": komi,
        "boardXSize": BOARD_SIZE,
        "boardYSize": BOARD_SIZE,
        "includeOwnership": False,
        "includeMovesOwnership": False,
        "includePolicy": bool(include_policy),
        "initialStones": initial_stones,
        "initialPlayer": initial_player,
        "moves": moves_list,
        "overrideSettings": override_settings,
    }
    if query_id is not None:
        query["id"] = query_id
    return query


@dataclass
class _RolloutChain:
    match_idx: int
    cand_gtp: str
    original_pv: List[str]
    base_b: int
    base_w: int
    initial_player: str
    komi: float
    rules: Any
    board: FastBoard19
    moves_played: List[Tuple[str, str]]
    next_player: str


class VariationTreeExpander:
    """Step-by-step KataGo rollout expander deepening `AIMatchedPosition` local PVs.

    Plays each recommended local move onto `FastBoard19` and queries KataGo's reply
    while KataGo still wants to continue inside `mask_bb` (within `max_points_lost`),
    stopping cleanly on tenuki, `max_rollout_depth`, `visit_budget`, `time_budget_sec`,
    or `stop()`.
    """

    _expander_seq = 0
    _expander_seq_lock = threading.Lock()

    def __init__(
        self,
        ai_matches: Sequence[AIMatchedPosition],
        mask_bb: int,
        tree_params: Optional[VariationTreeParams] = None,
        engine: Optional[Any] = None,
        query_fn: Optional[QueryFn] = None,
        rollout_visits: int = 40,
        max_rollout_depth: int = 6,
        max_positions_to_expand: int = 50,
        max_points_lost: float = 0.75,
        max_winrate_lost: float = 0.08,
        require_global_top_in_region: bool = False,
        time_budget_sec: float = 20.0,
        visit_budget: int = 10000,
        max_time_per_query: float = 5.0,
        wide_root_noise: float = 0.02,
        max_in_flight: int = 4,
        start_from_existing_pv: bool = False,
        progress_cb: Optional[ExpanderProgressCallback] = None,
    ) -> None:
        if engine is None and query_fn is None:
            raise ValueError("VariationTreeExpander requires either `engine` or `query_fn`.")

        with VariationTreeExpander._expander_seq_lock:
            VariationTreeExpander._expander_seq += 1
            self._expander_id = VariationTreeExpander._expander_seq

        self.mask_bb: int = int(mask_bb) & FULL_BOARD_MASK
        self.tree_params: VariationTreeParams = (
            replace(tree_params) if tree_params is not None else VariationTreeParams()
        )
        if self.tree_params.max_depth < max_rollout_depth:
            self.tree_params.max_depth = int(max_rollout_depth)

        self.engine = engine
        self.query_fn = query_fn
        self.rollout_visits = max(1, int(rollout_visits))
        self.max_rollout_depth = max(1, int(max_rollout_depth))
        self.max_positions_to_expand = max(0, int(max_positions_to_expand))
        self.max_points_lost = float(max_points_lost)
        self.max_winrate_lost = float(max_winrate_lost)
        self.require_global_top_in_region = bool(require_global_top_in_region)
        self.time_budget_sec = float(time_budget_sec)
        self.visit_budget = int(visit_budget)
        self.max_time_per_query = float(max_time_per_query)
        self.wide_root_noise = float(wide_root_noise)
        self.max_in_flight = max(1, int(max_in_flight))
        self.start_from_existing_pv = bool(start_from_existing_pv)
        self.progress_cb = progress_cb

        self._expanded_matches: List[AIMatchedPosition] = [
            replace(m, local_candidates=list(m.local_candidates)) for m in ai_matches
        ]
        self._built_tree: Optional[JosekiVariationTree] = None

        self._cond = threading.Condition()
        self._done_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        self._stop_requested = False
        self._query_seq = 0
        self._start_ts: Optional[float] = None

        self._in_flight_qids: Dict[str, Tuple[int, float, _RolloutChain]] = {}
        self._cancelled_qids: Set[str] = set()
        self._completed_events: Deque[Tuple[str, _RolloutChain, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = (
            deque()
        )
        self._telemetry = VariationExpanderTelemetry()

    @property
    def expanded_matches(self) -> List[AIMatchedPosition]:
        with self._cond:
            return [replace(m, local_candidates=list(m.local_candidates)) for m in self._expanded_matches]

    @property
    def telemetry(self) -> VariationExpanderTelemetry:
        with self._cond:
            if self._start_ts is not None and self._telemetry.running:
                self._telemetry.elapsed_sec = max(0.0, time.perf_counter() - self._start_ts)
            return self._telemetry.snapshot()

    @property
    def is_running(self) -> bool:
        with self._cond:
            return self._telemetry.running

    @property
    def tree(self) -> JosekiVariationTree:
        with self._cond:
            if self._built_tree is not None:
                return self._built_tree
            matches_snap = [replace(m, local_candidates=list(m.local_candidates)) for m in self._expanded_matches]
        return build_variation_tree(matches_snap, self.mask_bb, params=self.tree_params)

    def build_tree(self) -> JosekiVariationTree:
        """Build a `JosekiVariationTree` from the current (partial or complete) expanded matches."""
        return build_variation_tree(self.expanded_matches, self.mask_bb, params=self.tree_params)

    def start(self) -> "VariationTreeExpander":
        """Start the background rollout daemon thread."""
        with self._cond:
            if self._started:
                return self
            self._started = True
            self._telemetry.running = True
            self._start_ts = time.perf_counter()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"JosekiTreeExpander-{self._expander_id}",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Request immediate stop and cancel outstanding in-flight KataGo queries."""
        qids_to_cancel: List[str] = []
        with self._cond:
            if not self._started:
                self._stop_requested = True
                self._telemetry.stopped_reason = "stopped"
                self._done_event.set()
                return
            self._stop_requested = True
            qids_to_cancel = list(self._in_flight_qids.keys())
            self._cond.notify_all()
        self._cancel_queries(qids_to_cancel)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until rollout finishes or `timeout` seconds elapse."""
        if not self._started:
            return self._done_event.is_set()
        finished = self._done_event.wait(timeout=timeout)
        if finished and self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        return finished

    def run(self, timeout: Optional[float] = None) -> JosekiVariationTree:
        """Run rollout expansion to completion (or budget/timeout) and return the built `JosekiVariationTree`."""
        self.start()
        self.wait(timeout=timeout)
        return self.tree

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

    def _emit_progress(self, snap: VariationExpanderTelemetry) -> None:
        if self.progress_cb is not None:
            try:
                self.progress_cb(snap)
            except Exception:
                pass

    def _update_match_candidate_pv_unlocked(self, match_idx: int, cand_gtp: str, new_pv: List[str]) -> None:
        m = self._expanded_matches[match_idx]
        if coord_to_gtp(m.best_local_move.coord) == cand_gtp:
            m.best_local_move = replace(m.best_local_move, pv=list(new_pv))
        for i, c in enumerate(m.local_candidates):
            if coord_to_gtp(c.coord) == cand_gtp:
                m.local_candidates[i] = replace(c, pv=list(new_pv))

    def _prepare_initial_chains(self) -> Tuple[Deque[_RolloutChain], int]:
        chains: Deque[_RolloutChain] = deque()
        if self.max_rollout_depth <= 1 or self.max_positions_to_expand <= 0 or self.mask_bb == 0:
            return chains, 0

        ranked_indices = sorted(
            range(len(self._expanded_matches)),
            key=lambda idx: (
                1 if self._expanded_matches[idx].span.game.has_bot_player else 0,
                not self._expanded_matches[idx].best_local_move.is_global_best,
                self._expanded_matches[idx].best_local_move.points_lost,
                -self._expanded_matches[idx].best_local_move.visits,
                idx,
            ),
        )[: self.max_positions_to_expand]

        positions_queued = 0
        for match_idx in ranked_indices:
            ai_match = self._expanded_matches[match_idx]
            cands = select_position_candidates(ai_match, self.tree_params)
            if not cands:
                continue

            raw_komi = -ai_match.span.game.komi if ai_match.span.transform.color_swap else ai_match.span.game.komi
            komi = clamp_katago_komi(raw_komi)
            rules = BaseEngine.get_rules(ai_match.span.game.rules)
            start_player = ai_match.player_to_move.strip().upper()
            pos_added = False

            for cand in cands:
                cand_gtp = coord_to_gtp(cand.coord)
                orig_pv = list(cand.pv) if cand.pv else [cand_gtp]

                if self.start_from_existing_pv:
                    ext = extract_local_pv_sequence(
                        pv=orig_pv,
                        initial_player=start_player,
                        mask_bb=self.mask_bb,
                        tenuki_handling=TENUKI_STOP,
                        max_depth=self.max_rollout_depth,
                    )
                    if ext.ended_by_tenuki or len(ext.steps) >= self.max_rollout_depth or not ext.steps:
                        continue
                    seed_steps = [(s.player, s.coord, s.move_gtp) for s in ext.steps if s.coord is not None]
                else:
                    seed_steps = [(start_player, cand.coord, cand_gtp)]

                board = FastBoard19(ai_match.board_b, ai_match.board_w)
                moves_played: List[Tuple[str, str]] = []
                valid_seed = True
                for pl, coord, gtp in seed_steps:
                    if coord is None:
                        valid_seed = False
                        break
                    try:
                        board.play_idx(pl == "W", coord[1] * BOARD_SIZE + coord[0], strict=True)
                    except ValueError:
                        valid_seed = False
                        break
                    moves_played.append((pl, gtp))

                if not valid_seed or not moves_played:
                    continue
                if (self.mask_bb & ~(board.black | board.white)) == 0:
                    continue

                next_p = opposite_player(moves_played[-1][0])
                chains.append(
                    _RolloutChain(
                        match_idx=match_idx,
                        cand_gtp=cand_gtp,
                        original_pv=orig_pv,
                        base_b=ai_match.board_b,
                        base_w=ai_match.board_w,
                        initial_player=start_player,
                        komi=komi,
                        rules=rules,
                        board=board,
                        moves_played=moves_played,
                        next_player=next_p,
                    )
                )
                pos_added = True

            if pos_added:
                positions_queued += 1

        return chains, positions_queued

    def _dispatch_chain_step(self, chain: _RolloutChain) -> None:
        with self._cond:
            self._query_seq += 1
            qid = f"JOSEKI_ROLLOUT:{self._expander_id}:{self._query_seq}"
            self._in_flight_qids[qid] = (self.rollout_visits, time.perf_counter(), chain)
            self._telemetry.queries_sent += 1
            self._telemetry.in_flight = len(self._in_flight_qids)

        base_prio = int(getattr(self.engine, "base_priority", 0)) if self.engine is not None else 0
        query = build_rollout_katago_query(
            base_b=chain.base_b,
            base_w=chain.base_w,
            initial_player=chain.initial_player,
            moves_played=chain.moves_played,
            komi=chain.komi,
            rules=chain.rules,
            max_visits=self.rollout_visits,
            wide_root_noise=self.wide_root_noise,
            max_time_per_query=self.max_time_per_query,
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
                self._completed_events.append((qid, chain, analysis, None))
                self._cond.notify_all()

        def _on_error(error_info: Optional[Dict[str, Any]] = None) -> None:
            with self._cond:
                if qid not in self._in_flight_qids:
                    return
                self._in_flight_qids.pop(qid, None)
                self._telemetry.in_flight = len(self._in_flight_qids)
                self._completed_events.append((qid, chain, None, error_info or {"error": "query failed"}))
                self._cond.notify_all()

        try:
            if self.query_fn is not None:
                self.query_fn(query, _on_result, _on_error)
            else:
                self.engine.send_query(query, _on_result, _on_error)
        except Exception as exc:
            _on_error({"error": str(exc)})

    def _handle_completed_step(
        self,
        chain: _RolloutChain,
        analysis: Optional[Dict[str, Any]],
        error_info: Optional[Dict[str, Any]],
        active_queue: Deque[_RolloutChain],
    ) -> None:
        if error_info is not None or analysis is None:
            self._telemetry.queries_failed += 1
            self._telemetry.branches_completed += 1
            return

        self._telemetry.queries_completed += 1
        root_info = analysis.get("rootInfo") or {}
        actual_visits = int(root_info.get("visits", self.rollout_visits))
        self._telemetry.visits_spent += max(1, actual_visits)

        eval_params = AIFilterParams(
            fast_visits=self.rollout_visits,
            require_global_top_in_region=self.require_global_top_in_region,
            max_points_lost=self.max_points_lost,
            max_winrate_lost=self.max_winrate_lost,
        )
        res = evaluate_mcts_response(
            analysis=analysis,
            mask_bb=self.mask_bb,
            player_to_move=chain.next_player,
            params=eval_params,
            board_b=chain.board.black,
            board_w=chain.board.white,
        )

        if not res.passed or res.best_local_move is None:
            self._telemetry.tenuki_stops += 1
            self._telemetry.branches_completed += 1
            tenuki_coord = gtp_to_coord(res.global_best_move)
            tenuki_gtp = coord_to_gtp(tenuki_coord)  # "Pass" when tenuki_coord is None
            final_pv = [gtp for _pl, gtp in chain.moves_played]
            if not _is_coord_in_mask(tenuki_coord, self.mask_bb):
                final_pv.append(tenuki_gtp)
            self._update_match_candidate_pv_unlocked(chain.match_idx, chain.cand_gtp, final_pv)
            return

        best_mv = res.best_local_move
        try:
            chain.board.play_idx(
                chain.next_player == "W",
                best_mv.coord[1] * BOARD_SIZE + best_mv.coord[0],
                strict=True,
            )
        except ValueError:
            self._telemetry.branches_completed += 1
            return

        chain.moves_played.append((chain.next_player, best_mv.move_gtp))
        chain.next_player = opposite_player(chain.next_player)
        self._telemetry.rollout_steps_accepted += 1

        partial_pv = [gtp for _pl, gtp in chain.moves_played]
        if len(partial_pv) >= len(chain.original_pv) or partial_pv != [
            coord_to_gtp(gtp_to_coord(m)) for m in chain.original_pv[: len(partial_pv)]
        ]:
            self._update_match_candidate_pv_unlocked(chain.match_idx, chain.cand_gtp, partial_pv)

        if len(chain.moves_played) >= self.max_rollout_depth:
            self._telemetry.depth_cap_stops += 1
            self._telemetry.branches_completed += 1
            if len(best_mv.pv) >= 2:
                nxt_coord = gtp_to_coord(best_mv.pv[1])
                if not _is_coord_in_mask(nxt_coord, self.mask_bb):
                    partial_pv = [*partial_pv, coord_to_gtp(nxt_coord)]
            self._update_match_candidate_pv_unlocked(chain.match_idx, chain.cand_gtp, partial_pv)
            return

        if (self.mask_bb & ~(chain.board.black | chain.board.white)) == 0:
            self._telemetry.branches_completed += 1
            self._update_match_candidate_pv_unlocked(chain.match_idx, chain.cand_gtp, partial_pv)
            return

        active_queue.appendleft(chain)

    def _run_loop(self) -> None:
        stopped_reason = "completed"
        try:
            active_queue, pos_queued = self._prepare_initial_chains()
            with self._cond:
                self._telemetry.positions_queued = pos_queued
                self._telemetry.branches_queued = len(active_queue)
                if self._start_ts is not None:
                    self._telemetry.elapsed_sec = max(0.0, time.perf_counter() - self._start_ts)
                init_snap = self._telemetry.snapshot()
            self._emit_progress(init_snap)

            if not active_queue:
                stopped_reason = "completed"
                return

            while True:
                pending_snaps: List[VariationExpanderTelemetry] = []
                to_dispatch: List[_RolloutChain] = []

                with self._cond:
                    while self._completed_events:
                        _qid, done_chain, analysis, err = self._completed_events.popleft()
                        self._handle_completed_step(done_chain, analysis, err, active_queue)
                        if self._start_ts is not None:
                            self._telemetry.elapsed_sec = max(0.0, time.perf_counter() - self._start_ts)
                        pending_snaps.append(self._telemetry.snapshot())

                    elapsed = max(0.0, time.perf_counter() - (self._start_ts or time.perf_counter()))
                    self._telemetry.elapsed_sec = elapsed

                    if self._stop_requested:
                        stopped_reason = "stopped"
                        break
                    if self.time_budget_sec > 0.0 and elapsed >= self.time_budget_sec:
                        stopped_reason = "time_budget"
                        break
                    if self.visit_budget > 0 and self._telemetry.visits_spent >= self.visit_budget:
                        stopped_reason = "visit_budget"
                        break

                    while len(self._in_flight_qids) + len(to_dispatch) < self.max_in_flight and active_queue:
                        in_flight_visits = sum(v for v, _, _ in self._in_flight_qids.values()) + (
                            len(to_dispatch) * self.rollout_visits
                        )
                        if (
                            self.visit_budget > 0
                            and (self._telemetry.visits_spent + in_flight_visits) >= self.visit_budget
                            and (self._in_flight_qids or to_dispatch)
                        ):
                            break
                        to_dispatch.append(active_queue.popleft())

                for snap in pending_snaps:
                    self._emit_progress(snap)

                for chain in to_dispatch:
                    if self._stop_requested:
                        break
                    self._dispatch_chain_step(chain)

                with self._cond:
                    # Reap any queries silently dropped by KataGoEngine (e.g. `noResults=True`)
                    if self._in_flight_qids and self.engine is not None and hasattr(self.engine, "queries"):
                        wq = getattr(self.engine, "write_queue", None)
                        if wq is None or wq.empty():
                            now_ts = time.perf_counter()
                            eng_queries = self.engine.queries
                            for qid, (_v, sent_ts, qchain) in list(self._in_flight_qids.items()):
                                if (now_ts - sent_ts) > 0.35 and qid not in eng_queries:
                                    self._in_flight_qids.pop(qid, None)
                                    self._telemetry.in_flight = len(self._in_flight_qids)
                                    self._completed_events.append((qid, qchain, None, {"error": "noResults"}))

                    if self._completed_events:
                        continue
                    if self._stop_requested:
                        stopped_reason = "stopped"
                        break
                    elapsed = max(0.0, time.perf_counter() - (self._start_ts or time.perf_counter()))
                    self._telemetry.elapsed_sec = elapsed
                    if self.time_budget_sec > 0.0 and elapsed >= self.time_budget_sec:
                        stopped_reason = "time_budget"
                        break
                    if self.visit_budget > 0 and self._telemetry.visits_spent >= self.visit_budget:
                        stopped_reason = "visit_budget"
                        break
                    if not active_queue and not self._in_flight_qids:
                        stopped_reason = "completed"
                        break

                    wait_timeout = 0.05
                    if self.time_budget_sec > 0.0:
                        wait_timeout = min(wait_timeout, max(0.001, self.time_budget_sec - elapsed))
                    self._cond.wait(timeout=wait_timeout)

        except Exception:
            stopped_reason = "error"
        finally:
            with self._cond:
                matches_snap = [replace(m, local_candidates=list(m.local_candidates)) for m in self._expanded_matches]
            built = build_variation_tree(matches_snap, self.mask_bb, params=self.tree_params)

            with self._cond:
                self._built_tree = built
                leftover_qids = list(self._in_flight_qids.keys())
                self._in_flight_qids.clear()
                self._telemetry.in_flight = 0
                self._telemetry.running = False
                self._telemetry.stopped_reason = stopped_reason
                if self._start_ts is not None:
                    self._telemetry.elapsed_sec = max(0.0, time.perf_counter() - self._start_ts)
                final_snap = self._telemetry.snapshot()
                self._done_event.set()
                self._cond.notify_all()

            self._cancel_queries(leftover_qids)
            self._emit_progress(final_snap)


def expand_tree_with_katago(
    ai_matches: Sequence[AIMatchedPosition],
    mask_bb: int,
    tree_params: Optional[VariationTreeParams] = None,
    engine: Optional[Any] = None,
    query_fn: Optional[QueryFn] = None,
    rollout_visits: int = 40,
    max_rollout_depth: int = 6,
    max_positions_to_expand: int = 50,
    max_points_lost: float = 0.75,
    max_winrate_lost: float = 0.08,
    require_global_top_in_region: bool = False,
    time_budget_sec: float = 20.0,
    visit_budget: int = 10000,
    max_time_per_query: float = 5.0,
    wide_root_noise: float = 0.02,
    max_in_flight: int = 4,
    start_from_existing_pv: bool = False,
    progress_cb: Optional[ExpanderProgressCallback] = None,
    timeout: Optional[float] = None,
) -> JosekiVariationTree:
    """Deepen top `AIMatchedPosition` local continuations with KataGo and return a `JosekiVariationTree`."""
    expander = VariationTreeExpander(
        ai_matches=ai_matches,
        mask_bb=mask_bb,
        tree_params=tree_params,
        engine=engine,
        query_fn=query_fn,
        rollout_visits=rollout_visits,
        max_rollout_depth=max_rollout_depth,
        max_positions_to_expand=max_positions_to_expand,
        max_points_lost=max_points_lost,
        max_winrate_lost=max_winrate_lost,
        require_global_top_in_region=require_global_top_in_region,
        time_budget_sec=time_budget_sec,
        visit_budget=visit_budget,
        max_time_per_query=max_time_per_query,
        wide_root_noise=wide_root_noise,
        max_in_flight=max_in_flight,
        start_from_existing_pv=start_from_existing_pv,
        progress_cb=progress_cb,
    )
    return expander.run(timeout=timeout)
