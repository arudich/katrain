from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from pysgf import Move

from katrain.joseki.ai_filter import (
    PLAYER_MODE_BOTH,
    SAMPLING_SPAN_END_ONLY,
    AIFilterParams,
    AIFilterRunner,
    AIMatchedPosition,
    LocalMoveCandidate,
    gtp_to_coord,
)
from katrain.joseki.dataset import (
    JosekiDatasetCollection,
    MatchSpan,
    parse_sgf_mainline_fast,
    write_records_to_sqlite,
)
from katrain.joseki.symmetry import (
    RegionOp,
    bb_to_coords,
    build_region_bb,
    coord_to_gtp,
    coords_to_bb,
)
from katrain.joseki.variation_tree import (
    ROOT_MOVE_GTP,
    TENUKI_INSERT_MARKER,
    TENUKI_MOVE_GTP,
    TENUKI_STOP,
    VariationExpanderTelemetry,
    VariationTreeExpander,
    VariationTreeParams,
    build_variation_tree,
    expand_tree_with_katago,
    extract_local_pv_sequence,
)


def _make_sgf(
    gtp_moves: List[Tuple[str, str]],
    komi: float = 6.5,
    rules: str = "jp",
    br: str = "6d",
    wr: str = "6d",
) -> bytes:
    parts = [f"(;FF[4]GM[1]SZ[19]PB[HumanB]PW[HumanW]BR[{br}]WR[{wr}]KM[{komi}]RU[{rules}]"]
    for col, gtp in gtp_moves:
        mv = Move.from_gtp(gtp, player=col)
        parts.append(f";{col}[{mv.sgf((19, 19))}]")
    parts.append(")")
    return "".join(parts).encode("utf-8")


def _build_spans(
    tmp_path: Path,
    games_moves: List[Tuple[str, List[Tuple[str, str]]]],
    mask_bb: int,
    user_b: int,
    user_w: int,
    include_color_swap: bool = False,
) -> List[MatchSpan]:
    records = []
    for idx, (key, moves) in enumerate(games_moves):
        rec = parse_sgf_mainline_fast(_make_sgf(moves), source_key=f"{idx}_{key}", min_moves=2)
        assert rec is not None
        records.append(rec)
    db_path = tmp_path / "var_tree_test.db"
    write_records_to_sqlite(db_path, records, pack_label="VarTreeTest")
    col = JosekiDatasetCollection(datasets_dir=tmp_path)
    col.reload_all()
    spans, _ = col.search_pattern(mask_bb, user_b, user_w, include_color_swap=include_color_swap)
    return spans


def _cand(
    move_gtp: str,
    pv: List[str],
    points_lost: float = 0.0,
    visits: int = 30,
    is_global_best: bool = True,
    score_lead_black: float = 0.5,
    winrate_black: float = 0.52,
    policy: float = 0.25,
) -> LocalMoveCandidate:
    coord = gtp_to_coord(move_gtp)
    assert coord is not None
    return LocalMoveCandidate(
        move_gtp=coord_to_gtp(coord),
        coord=coord,
        visits=visits,
        score_lead_black=score_lead_black,
        winrate_black=winrate_black,
        points_lost=points_lost,
        winrate_lost=0.0 if is_global_best else 0.02,
        policy=policy,
        pv=pv,
        is_global_best=is_global_best,
    )


def _ai_match(
    span: MatchSpan,
    turn: int,
    player: str,
    board_b: int,
    board_w: int,
    candidates: List[LocalMoveCandidate],
) -> AIMatchedPosition:
    best = candidates[0]
    return AIMatchedPosition(
        span=span,
        turn=turn,
        player_to_move=player,
        board_b=board_b,
        board_w=board_w,
        global_best_move=best.move_gtp if best.is_global_best else "Q4",
        global_score_lead_black=best.score_lead_black,
        global_winrate_black=best.winrate_black,
        region_policy_mass=sum(c.policy for c in candidates),
        best_local_move=best,
        local_candidates=list(candidates),
        stage_reached=2,
    )


def test_variation_tree_module_has_no_gui_or_window_imports():
    vt_src = (Path(__file__).resolve().parents[1] / "katrain" / "joseki" / "variation_tree.py").read_text(
        encoding="utf-8"
    )
    assert "kivy.core.window" not in vt_src
    assert "katrain.gui" not in vt_src
    assert "import kivy" not in vt_src
    assert "from kivy" not in vt_src
    assert "kivy.core.window" not in sys.modules


def test_extract_local_pv_sequence_stop_vs_insert_tenuki_marker():
    # Top-left 6x6 corner mask: A14..F19 -> x in 0..5, y in 13..18
    mask_bb = build_region_bb([RegionOp((0, 5, 13, 18))])

    # 1. stop_on_tenuki stops immediately at Q4 (outside mask_bb)
    ext_stop = extract_local_pv_sequence(
        pv=["c17", "C16", "D16", "Q4", "C15"],
        initial_player="W",
        mask_bb=mask_bb,
        tenuki_handling=TENUKI_STOP,
        max_depth=8,
    )
    assert [(s.player, s.move_gtp) for s in ext_stop.steps] == [
        ("W", "C17"),
        ("B", "C16"),
        ("W", "D16"),
    ]
    assert ext_stop.ended_by_tenuki is True
    assert ext_stop.tenuki_player == "B"
    assert ext_stop.tenuki_move_gtp == "Q4"
    assert ext_stop.used_tenuki_marker is False

    # 2. Pass is also treated as leaving mask_bb
    ext_pass = extract_local_pv_sequence(
        pv=["C17", "pass"],
        initial_player="W",
        mask_bb=mask_bb,
        tenuki_handling=TENUKI_STOP,
    )
    assert [(s.player, s.move_gtp) for s in ext_pass.steps] == [("W", "C17")]
    assert ext_pass.ended_by_tenuki is True
    assert ext_pass.tenuki_player == "B"
    assert ext_pass.tenuki_move_gtp == "Pass"

    # 3. insert_tenuki_marker allows a single TENUKI node when play returns to mask_bb,
    #    then stops cleanly on a second tenuki (R16)
    ext_marker = extract_local_pv_sequence(
        pv=["C17", "Q4", "D16", "C16", "R16"],
        initial_player="W",
        mask_bb=mask_bb,
        tenuki_handling=TENUKI_INSERT_MARKER,
        max_depth=8,
    )
    assert [(s.player, s.coord, s.move_gtp) for s in ext_marker.steps] == [
        ("W", (2, 16), "C17"),
        ("B", None, TENUKI_MOVE_GTP),
        ("W", (3, 15), "D16"),
        ("B", (2, 15), "C16"),
    ]
    assert ext_marker.used_tenuki_marker is True
    assert ext_marker.ended_by_tenuki is True
    assert ext_marker.tenuki_player == "W"
    assert ext_marker.tenuki_move_gtp == "R16"

    # 4. insert_tenuki_marker does NOT emit a dangling TENUKI leaf if play never returns to mask_bb
    ext_no_return = extract_local_pv_sequence(
        pv=["C17", "Q4", "R6"],
        initial_player="W",
        mask_bb=mask_bb,
        tenuki_handling=TENUKI_INSERT_MARKER,
        max_depth=8,
    )
    assert [(s.player, s.move_gtp) for s in ext_no_return.steps] == [("W", "C17")]
    assert ext_no_return.used_tenuki_marker is False
    assert ext_no_return.ended_by_tenuki is True
    assert ext_no_return.tenuki_move_gtp == "Q4"

    # 5. max_depth truncation distinguishes local truncation vs immediate tenuki right after depth cap
    ext_trunc_local = extract_local_pv_sequence(
        pv=["C17", "C16", "D16"],
        initial_player="W",
        mask_bb=mask_bb,
        max_depth=2,
    )
    assert len(ext_trunc_local.steps) == 2
    assert ext_trunc_local.ended_by_tenuki is False

    ext_trunc_tenuki = extract_local_pv_sequence(
        pv=["C17", "C16", "Q4"],
        initial_player="W",
        mask_bb=mask_bb,
        max_depth=2,
    )
    assert len(ext_trunc_tenuki.steps) == 2
    assert ext_trunc_tenuki.ended_by_tenuki is True
    assert ext_trunc_tenuki.tenuki_move_gtp == "Q4"

    with pytest.raises(ValueError, match="tenuki_handling"):
        extract_local_pv_sequence(["C17"], "W", mask_bb, tenuki_handling="bad_mode")


def test_merge_multiple_ai_matches_into_sorted_branching_tree(tmp_path: Path):
    """Verify merging 3 games into one variation tree with support sorting and tenuki_count."""
    # Top-left region A14..F19; pattern: Black D17 (3, 16)
    mask_bb = build_region_bb([RegionOp((0, 5, 13, 18))])
    user_b = coords_to_bb([(3, 16)])  # D17
    user_w = 0

    spans = _build_spans(
        tmp_path,
        [
            ("g1", [("B", "D17"), ("W", "Q16"), ("B", "Q4")]),
            ("g2", [("B", "D17"), ("W", "D4"), ("B", "K10")]),
            ("g3", [("B", "D17"), ("W", "Q4"), ("B", "D4")]),
        ],
        mask_bb,
        user_b,
        user_w,
    )
    assert len(spans) == 3

    # Game 1 recommends: W C17 -> B C16
    m1 = _ai_match(
        spans[0],
        turn=1,
        player="W",
        board_b=user_b,
        board_w=0,
        candidates=[_cand("C17", ["C17", "C16"], points_lost=0.10, visits=30, is_global_best=False)],
    )
    # Game 2 recommends: W C17 -> B D16 (plus a poor blunder candidate B18 losing 1.40 pts -> filtered out!)
    m2 = _ai_match(
        spans[1],
        turn=1,
        player="W",
        board_b=user_b,
        board_w=0,
        candidates=[
            _cand("C17", ["C17", "D16"], points_lost=0.20, visits=40, is_global_best=False),
            _cand("B18", ["B18"], points_lost=1.40, visits=5, is_global_best=False),
        ],
    )
    # Game 3 recommends: W C17 -> B C16 -> W D16 -> B Q4 (tenuki outside mask_bb!)
    m3 = _ai_match(
        spans[2],
        turn=1,
        player="W",
        board_b=user_b,
        board_w=0,
        candidates=[_cand("C17", ["C17", "C16", "D16", "Q4"], points_lost=0.0, visits=50, is_global_best=True)],
    )

    tree = build_variation_tree([m1, m2, m3], mask_bb)

    assert tree.root.node_id == 0
    assert tree.root.depth == 0
    assert tree.root.move_gtp == ROOT_MOVE_GTP
    assert tree.root.player is None
    assert tree.root.coord is None
    assert tree.root.game_count == 3
    assert tree.root.unique_games_count == 3
    assert tree.matched_positions_used == 3
    assert tree.total_branches_added == 3

    # Root has single child: ("W", "C17") with 3 occurrences
    assert list(tree.root.children.keys()) == [("W", "C17")]
    n_c17 = tree.root.children[("W", "C17")]
    assert n_c17.game_count == 3
    assert n_c17.unique_games_count == 3
    assert n_c17.tenuki_count == 0
    assert n_c17.avg_points_lost == pytest.approx((0.10 + 0.20 + 0.0) / 3.0)
    assert n_c17.avg_visits == pytest.approx((30 + 40 + 50) / 3.0)

    # Children of W C17 must be sorted by descending support: B C16 (2 games) BEFORE B D16 (1 game)!
    assert list(n_c17.children.keys()) == [("B", "C16"), ("B", "D16")]
    n_c16 = n_c17.children[("B", "C16")]
    n_d16_branch = n_c17.children[("B", "D16")]
    assert n_c16.game_count == 2
    assert n_c16.unique_games_count == 2
    assert n_c16.tenuki_count == 0
    assert n_d16_branch.game_count == 1
    assert n_d16_branch.tenuki_count == 0

    # Under B C16 -> W D16 has 1 occurrence and records tenuki_count == 1 when B Q4 left mask_bb!
    assert list(n_c16.children.keys()) == [("W", "D16")]
    n_w_d16 = n_c16.children[("W", "D16")]
    assert n_w_d16.game_count == 1
    assert n_w_d16.tenuki_count == 1
    assert n_w_d16.tenuki_ratio == pytest.approx(1.0)
    assert n_w_d16.occurrences[0].ended_by_tenuki_here is True
    assert n_w_d16.occurrences[0].tenuki_player == "B"
    assert n_w_d16.occurrences[0].tenuki_move_gtp == "Q4"
    assert n_w_d16.occurrences[0].pv_prefix == [
        ("W", gtp_to_coord("C17")),
        ("B", gtp_to_coord("C16")),
        ("W", gtp_to_coord("D16")),
    ]

    # Verify sequence_from_root() and find_path()
    assert n_w_d16.sequence_from_root() == [
        ("W", (2, 16), "C17"),
        ("B", (2, 15), "C16"),
        ("W", (3, 15), "D16"),
    ]
    assert n_w_d16.format_sequence_str() == "W C17 -> B C16 -> W D16"
    assert tree.find_path([("W", "c17"), ("B", "C16"), ("W", "D16")]) is n_w_d16

    # Verify deterministic pre-order node_ids and flatten_for_display()
    rows = tree.flatten_for_display()
    assert [(node.player, node.move_gtp, indent, prefix) for node, indent, prefix in rows] == [
        ("W", "C17", 0, ""),
        ("B", "C16", 1, "├─ "),
        ("W", "D16", 2, "│  └─ "),
        ("B", "D16", 1, "└─ "),
    ]
    assert [node.node_id for node, _i, _p in rows] == [1, 2, 3, 4]
    for node, _i, _p in rows:
        assert tree.get_node(node.node_id) is node

    # Verify collapsing B C16 hides W D16
    collapsed_rows = tree.flatten_for_display(collapsed_node_ids={n_c16.node_id}, ascii_only=True)
    assert [(node.move_gtp, indent, prefix) for node, indent, prefix in collapsed_rows] == [
        ("C17", 0, ""),
        ("C16", 1, "+- "),
        ("D16", 1, "`- "),
    ]


def test_secondary_candidate_branch_tolerance_and_black_vs_white_first_branches(tmp_path: Path):
    """Verify player_mode='both' separates (B, D15) vs (W, D15) and filter_by_first_player isolates them."""
    mask_bb = build_region_bb([RegionOp((0, 5, 13, 18))])
    user_b = coords_to_bb([(3, 16)])  # D17
    user_w = coords_to_bb([(2, 14)])  # C15
    spans = _build_spans(
        tmp_path,
        [("both_g", [("B", "D17"), ("W", "C15"), ("B", "Q16")])],
        mask_bb,
        user_b,
        user_w,
    )
    assert len(spans) == 1

    # Run actual AIFilterRunner with player_mode="both" to produce real B and W AIMatchedPositions!
    def both_players_mock(query: Dict[str, Any], cb: Callable, _err: Optional[Callable]) -> None:
        pl = query["initialPlayer"]
        if pl == "W":
            # White has best local D15 (0.0 lost) + close alternative E16 (0.35 lost <= 0.50 tolerance)
            # + weak alternative B17 (0.65 lost > 0.50 tolerance -> excluded by tree builder!)
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 30, "scoreLead": -1.0, "winrate": 0.45},
                    "moveInfos": [
                        {
                            "move": "D15",
                            "order": 0,
                            "visits": 18,
                            "scoreLead": -1.0,
                            "winrate": 0.45,
                            "pv": ["D15", "E15"],
                        },
                        {
                            "move": "E16",
                            "order": 1,
                            "visits": 8,
                            "scoreLead": -0.65,
                            "winrate": 0.47,
                            "pv": ["E16", "D16"],
                        },
                        {
                            "move": "B17",
                            "order": 2,
                            "visits": 4,
                            "scoreLead": -0.35,
                            "winrate": 0.49,
                            "pv": ["B17"],
                        },
                    ],
                },
                False,
            )
        else:
            # Black ALSO plays D15 locally!
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 30, "scoreLead": 1.2, "winrate": 0.56},
                    "moveInfos": [
                        {
                            "move": "D15",
                            "order": 0,
                            "visits": 24,
                            "scoreLead": 1.2,
                            "winrate": 0.56,
                            "pv": ["D15", "C16"],
                        }
                    ],
                },
                False,
            )

    ai_matches = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_END_ONLY,
            player_mode=PLAYER_MODE_BOTH,
            use_policy_gate=False,
            max_points_lost=0.75,
        ),
        query_fn=both_players_mock,
    ).run(timeout=5.0)
    assert len(ai_matches) == 2

    tree = build_variation_tree(
        ai_matches,
        mask_bb,
        params=VariationTreeParams(
            max_candidate_points_lost=0.75,
            branch_points_lost_tolerance=0.5,
            max_branches_per_position=3,
        ),
    )

    # Top-level branches keep ("B", "D15"), ("W", "D15"), and ("W", "E16"), while excluding ("W", "B17")!
    assert set(tree.root.children.keys()) == {("B", "D15"), ("W", "D15"), ("W", "E16")}
    assert ("W", "B17") not in tree.root.children
    assert set(tree.first_players_present()) == {"B", "W"}

    # Verify filter_by_first_player("B"), ("W"), and (None)
    b_tree = tree.filter_by_first_player("B")
    assert list(b_tree.root.children.keys()) == [("B", "D15")]
    assert b_tree.matched_positions_used == 1
    assert b_tree.find_path([("B", "D15"), ("W", "C16")]) is not None

    w_tree = tree.filter_by_first_player("W")
    assert list(w_tree.root.children.keys()) == [("W", "D15"), ("W", "E16")]
    assert w_tree.matched_positions_used == 1
    e16_leaf = w_tree.find_path([("W", "E16"), ("B", "D16")])
    assert e16_leaf is not None
    assert e16_leaf.parent is w_tree.root.children[("W", "E16")]
    assert e16_leaf.parent.parent is w_tree.root

    all_tree = tree.filter_by_first_player(None)
    assert set(all_tree.root.children.keys()) == {("B", "D15"), ("W", "D15"), ("W", "E16")}


def test_apply_to_bitboards_handles_local_corner_capture_and_tenuki_marker(tmp_path: Path):
    """Verify `apply_to_bitboards` accurately removes captured stones inside `mask_bb`."""
    # Top-left corner mask A16..E19 (x in 0..4, y in 15..18)
    mask_bb = build_region_bb([RegionOp((0, 4, 15, 18))])

    # Setup in Top-Left corner:
    # White stone at A19 (0, 18) with Black already at B19 (1, 18); only liberty of W A19 is A18 (0, 17).
    # Also Black has stone at C18 (2, 17).
    base_b = coords_to_bb([(1, 18), (2, 17)])  # B19, C18
    base_w = coords_to_bb([(0, 18)])  # A19

    spans = _build_spans(
        tmp_path,
        [("cap_g", [("B", "B19"), ("W", "A19"), ("B", "C18"), ("W", "Q4")])],
        mask_bb,
        base_b,
        base_w,
    )
    assert len(spans) == 1

    # AI variation with a tenuki interlude:
    # 1. B A18 -> captures W A19!
    # 2. W Q16 -> outside mask_bb (TENUKI marker when tenuki_handling=TENUKI_INSERT_MARKER)
    # 3. B A19 -> plays onto the recaptured corner point A19 (which is ONLY legal because W A19 was captured!)
    m_cap = _ai_match(
        spans[0],
        turn=4,
        player="B",
        board_b=base_b,
        board_w=base_w,
        candidates=[_cand("A18", ["A18", "Q16", "A19"], points_lost=0.0, visits=60, is_global_best=True)],
    )
    tree = build_variation_tree(
        [m_cap],
        mask_bb,
        params=VariationTreeParams(tenuki_handling=TENUKI_INSERT_MARKER, max_depth=6),
    )

    n_a18 = tree.find_path([("B", "A18")])
    n_tenuki = tree.find_path([("B", "A18"), ("W", TENUKI_MOVE_GTP)])
    n_a19 = tree.find_path([("B", "A18"), ("W", TENUKI_MOVE_GTP), ("B", "A19")])
    assert n_a18 is not None and n_tenuki is not None and n_a19 is not None

    # After 1. B A18: W A19 (0, 18) must be captured and gone from white bitboard!
    b1, w1 = n_a18.apply_to_bitboards(base_b, base_w, strict=True)
    assert set(bb_to_coords(w1)) == set()
    assert set(bb_to_coords(b1)) == {(1, 18), (2, 17), (0, 17)}

    # After 2. W TENUKI: local bitboards unchanged
    b2, w2 = n_tenuki.apply_to_bitboards(base_b, base_w, strict=True)
    assert (b2, w2) == (b1, w1)

    # After 3. B A19: Black occupies (0, 18) cleanly with strict=True (confirming A19 was vacated by capture!)
    b3, w3 = n_a19.apply_to_bitboards(base_b, base_w, strict=True)
    assert set(bb_to_coords(w3)) == set()
    assert set(bb_to_coords(b3)) == {(1, 18), (2, 17), (0, 17), (0, 18)}


def test_variation_tree_expander_deepens_1ply_to_4ply_and_stops_on_tenuki_or_budgets(tmp_path: Path):
    """Verify `VariationTreeExpander` & `expand_tree_with_katago` on 4-ply exchange + tenuki + budget caps."""
    mask_bb = build_region_bb([RegionOp((0, 5, 13, 18))])  # Top-left A14..F19
    user_b = coords_to_bb([(3, 16)])  # D17
    spans = _build_spans(
        tmp_path,
        [
            ("roll1", [("B", "D17"), ("W", "Q16"), ("B", "Q4")]),
            ("roll2", [("B", "D17"), ("W", "D4"), ("B", "K10")]),
        ],
        mask_bb,
        user_b,
        0,
    )
    assert len(spans) == 2

    # 1-ply candidate from Checkpoint 2: only ["C17"]!
    m1 = _ai_match(
        spans[0],
        turn=1,
        player="W",
        board_b=user_b,
        board_w=0,
        candidates=[_cand("C17", ["C17"], points_lost=0.0, visits=25, is_global_best=True)],
    )
    m2 = _ai_match(
        spans[1],
        turn=1,
        player="W",
        board_b=user_b,
        board_w=0,
        candidates=[_cand("C17", ["C17"], points_lost=0.05, visits=25, is_global_best=False)],
    )

    # Deterministic mock KataGo responder keyed by the rollout move prefix played so far:
    # Ply 1 (seed): W C17
    # Ply 2 (B to move): recommends B C16 (global best)
    # Ply 3 (W to move): recommends W D16 (loses 0.20 pts vs D4, within max_points_lost=0.75)
    # Ply 4 (B to move): recommends B C15 (global best)
    # Ply 5 (W to move): global best is Q4 (-1.50), best local B16 is -0.20 -> loses 1.30 pts for White -> TENUKI!
    seen_rollout_moves: List[List[Tuple[str, str]]] = []

    def joseki_4ply_mock(query: Dict[str, Any], cb: Callable, _err: Optional[Callable]) -> None:
        played = [(m[0], m[1]) for m in query["moves"]]
        seen_rollout_moves.append(played)
        assert query["analyzeTurns"] == [len(played)]
        assert query["maxVisits"] == 40
        gtp_seq = [gtp for _p, gtp in played]

        if gtp_seq == ["C17"]:
            # Ply 2: Black plays C16
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 40, "scoreLead": 0.6, "winrate": 0.53},
                    "moveInfos": [
                        {"move": "C16", "order": 0, "visits": 32, "scoreLead": 0.6, "winrate": 0.53, "pv": ["C16"]}
                    ],
                },
                False,
            )
        elif gtp_seq == ["C17", "C16"]:
            # Ply 3: White plays D16 (global D4 is -0.80, local D16 is -0.60 -> White loses 0.20 pts <= 0.75)
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 40, "scoreLead": -0.80, "winrate": 0.46},
                    "moveInfos": [
                        {"move": "D4", "order": 0, "visits": 22, "scoreLead": -0.80, "winrate": 0.46, "pv": ["D4"]},
                        {"move": "D16", "order": 1, "visits": 18, "scoreLead": -0.60, "winrate": 0.47, "pv": ["D16"]},
                    ],
                },
                False,
            )
        elif gtp_seq == ["C17", "C16", "D16"]:
            # Ply 4: Black plays C15
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 40, "scoreLead": 0.5, "winrate": 0.52},
                    "moveInfos": [
                        {"move": "C15", "order": 0, "visits": 35, "scoreLead": 0.5, "winrate": 0.52, "pv": ["C15"]}
                    ],
                },
                False,
            )
        else:
            # Ply 5: White tenukis to Q4 (-1.50 vs local B16 at -0.20 -> White loses 1.30 pts > 0.75!)
            assert gtp_seq == ["C17", "C16", "D16", "C15"]
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 40, "scoreLead": -1.50, "winrate": 0.42},
                    "moveInfos": [
                        {"move": "Q4", "order": 0, "visits": 30, "scoreLead": -1.50, "winrate": 0.42, "pv": ["Q4"]},
                        {"move": "B16", "order": 1, "visits": 10, "scoreLead": -0.20, "winrate": 0.49, "pv": ["B16"]},
                    ],
                },
                False,
            )

    # Case 1: Full rollout of m1 deepens 1-ply ["C17"] -> 4-ply ["C17", "C16", "D16", "C15"] + tenuki at Q4!
    progress_snapshots: List[VariationExpanderTelemetry] = []
    tree = expand_tree_with_katago(
        [m1],
        mask_bb,
        query_fn=joseki_4ply_mock,
        rollout_visits=40,
        max_rollout_depth=6,
        max_points_lost=0.75,
        progress_cb=lambda snap: progress_snapshots.append(snap),
        timeout=5.0,
    )
    assert len(seen_rollout_moves) == 4  # Plies 2, 3, 4 accepted; Ply 5 chose tenuki!
    assert progress_snapshots[-1].stopped_reason == "completed"
    assert progress_snapshots[-1].rollout_steps_accepted == 3
    assert progress_snapshots[-1].tenuki_stops == 1
    assert progress_snapshots[-1].visits_spent == 160
    # Original m1 candidate must NOT have been mutated in place
    assert m1.best_local_move.pv == ["C17"]

    leaf = tree.find_path([("W", "C17"), ("B", "C16"), ("W", "D16"), ("B", "C15")])
    assert leaf is not None
    assert leaf.depth == 4
    assert leaf.game_count == 1
    assert leaf.tenuki_count == 1
    assert leaf.occurrences[0].tenuki_move_gtp == "Q4"

    # Case 2: Visit budget cap (`visit_budget=80` with `rollout_visits=40` -> stops after 2 queries at depth 3!)
    expander_vbudget = VariationTreeExpander(
        [m1, m2],
        mask_bb,
        query_fn=joseki_4ply_mock,
        rollout_visits=40,
        max_rollout_depth=6,
        visit_budget=80,
        max_in_flight=1,
    )
    tree_vbudget = expander_vbudget.run(timeout=5.0)
    assert expander_vbudget.telemetry.stopped_reason == "visit_budget"
    assert expander_vbudget.telemetry.visits_spent == 80
    assert expander_vbudget.telemetry.queries_completed == 2
    # m1 was deepened to 3 plies (W C17 -> B C16 -> W D16), while m2 still kept its 1-ply W C17!
    assert tree_vbudget.find_path([("W", "C17"), ("B", "C16"), ("W", "D16")]) is not None
    assert tree_vbudget.root.children[("W", "C17")].game_count == 2

    # Case 3: Manual `stop()` with live-style `engine.send_query` + `engine.terminate_query`
    incoming: "queue.Queue[Tuple[Dict[str, Any], Callable, Optional[Callable]]]" = queue.Queue()
    terminated: List[str] = []
    term_lock = threading.Lock()

    class _MockEngine:
        base_priority = 2

        def send_query(self, query: Dict[str, Any], cb: Callable, err_cb: Optional[Callable] = None) -> None:
            incoming.put((query, cb, err_cb))

        def terminate_query(self, qid: str) -> None:
            with term_lock:
                terminated.append(qid)

    exp_stop = VariationTreeExpander([m1], mask_bb, engine=_MockEngine(), rollout_visits=40, max_in_flight=1)
    exp_stop.start()
    q_sent, _cb, _err = incoming.get(timeout=2.0)
    assert q_sent["priority"] == 2
    exp_stop.stop()
    assert exp_stop.wait(timeout=2.0) is True
    assert exp_stop.telemetry.stopped_reason == "stopped"
    assert terminated == [q_sent["id"]]

    # Case 4: `max_rollout_depth=3` stops cleanly at depth 3 without falsely recording tenuki
    exp_dcap = VariationTreeExpander(
        [m1],
        mask_bb,
        query_fn=joseki_4ply_mock,
        rollout_visits=40,
        max_rollout_depth=3,
    )
    tree_dcap = exp_dcap.run(timeout=5.0)
    assert exp_dcap.telemetry.depth_cap_stops == 1
    assert exp_dcap.telemetry.tenuki_stops == 0
    d3_node = tree_dcap.find_path([("W", "C17"), ("B", "C16"), ("W", "D16")])
    assert d3_node is not None
    assert d3_node.tenuki_count == 0
    assert d3_node.children == {}

    # Case 5: `time_budget_sec` cap stops cleanly when query exceeds budget
    exp_tbudget = VariationTreeExpander(
        [m1],
        mask_bb,
        query_fn=lambda _q, _cb, _err: None,
        time_budget_sec=0.04,
    )
    exp_tbudget.run(timeout=5.0)
    assert exp_tbudget.telemetry.stopped_reason == "time_budget"
    assert exp_tbudget.is_running is False

    # Case 6: Empty inputs & include_root display formatting
    empty_tree = build_variation_tree([], mask_bb)
    assert empty_tree.node_count == 1
    assert empty_tree.move_node_count == 0
    assert empty_tree.max_depth_reached == 0
    assert empty_tree.flatten_for_display() == []
    root_rows = empty_tree.flatten_for_display(include_root=True)
    assert len(root_rows) == 1 and root_rows[0][0] is empty_tree.root
    assert ROOT_MOVE_GTP in empty_tree.root.format_summary_line()
    assert "C15" in leaf.format_summary_line()
