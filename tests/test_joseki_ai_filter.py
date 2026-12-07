from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from pysgf import Move

from katrain.core.utils import var_to_grid
from katrain.joseki.ai_filter import (
    PLAYER_MODE_ACTUAL,
    PLAYER_MODE_BLACK,
    PLAYER_MODE_BOTH,
    PLAYER_MODE_WHITE,
    SAMPLING_ALL_TURNS,
    SAMPLING_ENDPOINTS_AND_STRIDE,
    SAMPLING_SPAN_END_ONLY,
    SAMPLING_SPAN_START_AND_END,
    AIFilterParams,
    AIFilterRunner,
    AIFilterTelemetry,
    AIMatchedPosition,
    build_katago_query,
    coord_to_policy_index,
    evaluate_policy_gate,
    generate_candidate_positions,
    gtp_to_coord,
    sample_span_turns,
)
from katrain.joseki.dataset import (
    JosekiDatasetCollection,
    MatchSpan,
    parse_sgf_mainline_fast,
    write_records_to_sqlite,
)
from katrain.joseki.symmetry import (
    BOARD_SIZE,
    NUM_POINTS,
    RegionOp,
    SymmetryTransform,
    build_region_bb,
    coord_to_gtp,
    coords_to_bb,
)


def _make_sgf(
    gtp_moves: List[Tuple[str, str]],
    komi: float = 6.5,
    rules: str = "jp",
    br: str = "5d",
    wr: str = "5d",
) -> bytes:
    parts = [f"(;FF[4]GM[1]SZ[19]PB[BlackP]PW[WhiteP]BR[{br}]WR[{wr}]KM[{komi}]RU[{rules}]"]
    for col, gtp in gtp_moves:
        mv = Move.from_gtp(gtp, player=col)
        parts.append(f";{col}[{mv.sgf((19, 19))}]")
    parts.append(")")
    return "".join(parts).encode("utf-8")


def _build_collection_and_spans(
    tmp_path: Path,
    games_moves: List[Tuple[str, List[Tuple[str, str]], float, str]],
    mask_bb: int,
    user_b: int,
    user_w: int,
    include_color_swap: bool = True,
) -> List[MatchSpan]:
    records = []
    for idx, (key, moves, komi, rules) in enumerate(games_moves):
        rec = parse_sgf_mainline_fast(
            _make_sgf(moves, komi=komi, rules=rules),
            source_key=f"{idx}_{key}",
            min_moves=2,
        )
        assert rec is not None
        records.append(rec)
    db_path = tmp_path / "ai_filter_test.db"
    write_records_to_sqlite(db_path, records, pack_label="Test")
    col = JosekiDatasetCollection(datasets_dir=tmp_path)
    col.reload_all()
    spans, _stats = col.search_pattern(mask_bb, user_b, user_w, include_color_swap=include_color_swap)
    return spans


def _blank_policy(bg: float = 0.0) -> List[float]:
    return [bg] * (NUM_POINTS + 1)


def _set_policy_at_gtp(policy: List[float], gtp: str, val: float) -> None:
    coord = gtp_to_coord(gtp)
    assert coord is not None
    policy[coord_to_policy_index(coord[0], coord[1])] = val


def test_ai_filter_module_has_no_gui_or_window_imports():
    ai_src = (Path(__file__).resolve().parents[1] / "katrain" / "joseki" / "ai_filter.py").read_text(encoding="utf-8")
    assert "kivy.core.window" not in ai_src
    assert "katrain.gui" not in ai_src
    assert "kivy.core.window" not in sys.modules


def test_gtp_and_policy_index_conventions_match_katrain_var_to_grid():
    assert gtp_to_coord("pass") is None
    assert gtp_to_coord("Pass") is None
    assert gtp_to_coord("") is None

    policy = [float(i) for i in range(NUM_POINTS + 1)]
    grid = var_to_grid(policy, size=(BOARD_SIZE, BOARD_SIZE))

    for x in range(BOARD_SIZE):
        for y in range(BOARD_SIZE):
            gtp = coord_to_gtp((x, y))
            assert gtp_to_coord(gtp) == (x, y)
            assert gtp_to_coord(gtp.lower()) == (x, y)
            assert policy[coord_to_policy_index(x, y)] == grid[y][x]

    # Verify defaults on AIFilterParams
    p = AIFilterParams()
    assert p.span_sampling_mode == "endpoints_and_stride"
    assert p.turn_stride == 4
    assert p.max_candidate_positions == 300
    assert p.deduplicate_board_states is True
    assert p.player_mode == "both"
    assert p.use_policy_gate is True
    assert p.min_region_policy_mass == pytest.approx(0.03)
    assert p.min_best_region_policy == pytest.approx(0.015)
    assert p.max_policy_rank_in_region == 12
    assert p.fast_visits == 25
    assert p.require_global_top_in_region is False
    assert p.max_points_lost == pytest.approx(0.75)
    assert p.max_winrate_lost == pytest.approx(0.08)
    assert p.probe_region_if_unseen is False
    assert p.enable_deep_confirm is False
    assert p.deep_visits == 150
    assert p.time_budget_sec == pytest.approx(30.0)
    assert p.visit_budget == 15000
    assert p.max_time_per_query == pytest.approx(5.0)
    assert p.wide_root_noise == pytest.approx(0.0)
    assert p.max_in_flight == 8


def test_span_sampling_modes_and_board_deduplication(tmp_path: Path):
    # Top-right mask [13..18, 13..18], user pattern: Black Q16 (15, 15), White O17 (13, 16)
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])  # Q16
    user_w = coords_to_bb([(13, 16)])  # O17

    # Game A holds the pattern across turns [2..11] via center tenukis, then plays R14 inside mask at turn 12
    moves_a = [
        ("B", "Q16"),  # T1
        ("W", "O17"),  # T2 -> span starts at 2
        ("B", "K10"),  # T3
        ("W", "K9"),  # T4
        ("B", "J10"),  # T5
        ("W", "J9"),  # T6
        ("B", "L10"),  # T7
        ("W", "L9"),  # T8
        ("B", "K8"),  # T9
        ("W", "K11"),  # T10
        ("B", "H10"),  # T11 -> span ends at 11
        ("W", "R14"),  # T12 -> inside mask_bb, closes span [2, 11]
    ]
    # Game B has the EXACT SAME first 4 moves (so T2..T4 are identical board states to Game A!),
    # then diverges at T5.
    moves_b = [
        ("B", "Q16"),  # T1
        ("W", "O17"),  # T2 (duplicate of Game A T2)
        ("B", "K10"),  # T3 (duplicate of Game A T3)
        ("W", "K9"),  # T4 (duplicate of Game A T4)
        ("B", "C10"),  # T5 (unique!)
        ("W", "R14"),  # T6 -> closes Game B's span [2, 5]
    ]

    spans = _build_collection_and_spans(
        tmp_path,
        [("gameA", moves_a, 6.5, "jp"), ("gameB", moves_b, 6.5, "jp")],
        mask_bb,
        user_b,
        user_w,
        include_color_swap=False,
    )
    assert len(spans) == 2
    span_a, span_b = spans[0], spans[1]
    assert (span_a.start_turn, span_a.end_turn) == (2, 11)
    assert (span_b.start_turn, span_b.end_turn) == (2, 5)

    # Verify all 4 sampling modes on span [2, 11] with stride=4
    assert sample_span_turns(span_a, SAMPLING_ENDPOINTS_AND_STRIDE, turn_stride=4) == [2, 6, 10, 11]
    assert sample_span_turns(span_a, SAMPLING_SPAN_START_AND_END, turn_stride=4) == [2, 11]
    assert sample_span_turns(span_a, SAMPLING_SPAN_END_ONLY, turn_stride=4) == [11]
    assert sample_span_turns(span_a, SAMPLING_ALL_TURNS, turn_stride=4) == list(range(2, 12))

    # Deduplication ON vs OFF across Game A [2..11] and Game B [2..5] under all_turns + black-only:
    # Game A has 10 turns (T2..T11); Game B has 4 turns (T2..T5), of which T2, T3, T4 duplicate Game A!
    cands_dedup, skipped_on = generate_candidate_positions(
        spans,
        AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            player_mode=PLAYER_MODE_BLACK,
            deduplicate_board_states=True,
        ),
    )
    assert len(cands_dedup) == 11  # 10 from Game A + 1 unique (T5) from Game B
    assert skipped_on == 3

    cands_no_dedup, skipped_off = generate_candidate_positions(
        spans,
        AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            player_mode=PLAYER_MODE_BLACK,
            deduplicate_board_states=False,
        ),
    )
    assert len(cands_no_dedup) == 14
    assert skipped_off == 0

    # Verify max_candidate_positions cap
    cands_capped, _ = generate_candidate_positions(
        spans,
        AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            player_mode=PLAYER_MODE_BOTH,
            max_candidate_positions=5,
        ),
    )
    assert len(cands_capped) == 5


def test_user_space_query_construction_with_color_swap_and_komi_clamp(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])  # Q16
    user_w = coords_to_bb([(13, 16)])  # O17

    # Construct Game in Bottom-Left rotated 180 deg + color-swapped:
    # User B Q16 (15, 15) -> Game W D4 (3, 3)
    # User W O17 (13, 16) -> Game B F3 (5, 2)
    moves = [
        ("B", "Q4"),  # T1 -> under rot180+swap, maps to W D16
        ("W", "D4"),  # T2 -> maps to B Q16
        ("B", "F3"),  # T3 -> maps to W O17 (span starts at T3; next game player at T4 is W -> mapped B!)
        ("W", "K10"),  # T4
    ]
    spans = _build_collection_and_spans(
        tmp_path,
        [("swapped", moves, 500.0, "cn")],  # Komi 500 -> negated to -500 -> clamped to -150.0
        mask_bb,
        user_b,
        user_w,
        include_color_swap=True,
    )
    assert len(spans) == 1
    sp = spans[0]
    assert sp.transform == SymmetryTransform(d4_id=2, color_swap=True)

    cands, _ = generate_candidate_positions(
        spans,
        AIFilterParams(span_sampling_mode=SAMPLING_SPAN_START_AND_END, player_mode=PLAYER_MODE_ACTUAL),
    )
    # End-turn (T4) is prioritized first per span in round-robin, followed by start-turn (T3):
    assert [(c.turn, c.player_to_move) for c in cands] == [(4, "W"), (3, "B")]

    q = build_katago_query(cands[1], AIFilterParams(wide_root_noise=0.05, max_time_per_query=3.5), max_visits=25)
    assert q["komi"] == pytest.approx(-150.0)
    assert q["rules"] == "chinese"
    assert q["initialPlayer"] == "B"
    assert q["moves"] == []
    assert q["analyzeTurns"] == [0]
    assert q["includeOwnership"] is False
    assert q["overrideSettings"]["reportAnalysisWinratesAs"] == "BLACK"
    assert q["overrideSettings"]["wideRootNoise"] == pytest.approx(0.05)
    assert q["overrideSettings"]["maxTime"] == pytest.approx(3.5)

    stones_set = {(col, gtp) for col, gtp in q["initialStones"]}
    assert stones_set == {("W", "D16"), ("B", "Q16"), ("W", "O17")}


def test_player_modes_and_black_perspective_sign_for_black_and_white(tmp_path: Path):
    """Verify `points_lost` and `winrate_lost` signs for BOTH Black and White under BLACK-perspective KataGo."""
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])  # Q16
    user_w = coords_to_bb([(13, 16)])  # O17

    moves = [
        ("B", "Q16"),  # T1
        ("W", "O17"),  # T2 -> span [2, 2], next actual player at T3 is Black
        ("B", "R14"),  # T3 -> inside mask_bb, ends span at T2
    ]
    spans = _build_collection_and_spans(
        tmp_path,
        [("sign_game", moves, 6.5, "jp")],
        mask_bb,
        user_b,
        user_w,
        include_color_swap=False,
    )
    assert len(spans) == 1

    # Verify player_mode="actual", "black", "white", "both"
    for mode, expected_players in (
        (PLAYER_MODE_ACTUAL, ["B"]),
        (PLAYER_MODE_BLACK, ["B"]),
        (PLAYER_MODE_WHITE, ["W"]),
        (PLAYER_MODE_BOTH, ["B", "W"]),
    ):
        cands, _ = generate_candidate_positions(spans, AIFilterParams(player_mode=mode))
        assert [c.player_to_move for c in cands] == expected_players

    # Case 1: Both Black and White lose 0.50 pts and 0.04 winrate when playing locally at R14 vs global D4.
    # Remember KataGo reports scoreLead & winrate from BLACK's perspective:
    # - For Black ('B'): global D4 has scoreLead=+2.00, winrate=0.60; local R14 has +1.50, 0.56 (LOWER = worse for B -> +0.50 lost).
    # - For White ('W'): global D4 has scoreLead=-2.00, winrate=0.35; local R14 has -1.50, 0.39 (HIGHER = better for B = worse for W -> +0.50 lost!).
    def query_both_pass(query: Dict[str, Any], cb: Callable, _err_cb: Optional[Callable]) -> None:
        player = query["initialPlayer"]
        if player == "B":
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": 2.00, "winrate": 0.60},
                    "moveInfos": [
                        {"move": "D4", "order": 0, "visits": 15, "scoreLead": 2.00, "winrate": 0.60, "pv": ["D4"]},
                        {
                            "move": "R14",
                            "order": 1,
                            "visits": 10,
                            "scoreLead": 1.50,
                            "winrate": 0.56,
                            "prior": 0.12,
                            "pv": ["R14", "Q14"],
                        },
                    ],
                },
                False,
            )
        else:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": -2.00, "winrate": 0.35},
                    "moveInfos": [
                        {"move": "D4", "order": 0, "visits": 15, "scoreLead": -2.00, "winrate": 0.35, "pv": ["D4"]},
                        {
                            "move": "R14",
                            "order": 1,
                            "visits": 10,
                            "scoreLead": -1.50,
                            "winrate": 0.39,
                            "prior": 0.14,
                            "pv": ["R14", "R15"],
                        },
                    ],
                },
                False,
            )

    params_accept = AIFilterParams(
        player_mode=PLAYER_MODE_BOTH,
        use_policy_gate=False,
        max_points_lost=0.75,
        max_winrate_lost=0.08,
    )
    matches = AIFilterRunner(spans, mask_bb, params=params_accept, query_fn=query_both_pass).run(timeout=5.0)
    assert len(matches) == 2
    by_player = {m.player_to_move: m for m in matches}

    b_match = by_player["B"]
    assert b_match.best_local_move.move_gtp == "R14"
    assert b_match.best_local_move.is_global_best is False
    assert b_match.best_local_move.points_lost == pytest.approx(0.50)
    assert b_match.best_local_move.winrate_lost == pytest.approx(0.04)
    assert b_match.best_local_move.pv == ["R14", "Q14"]

    w_match = by_player["W"]
    assert w_match.best_local_move.move_gtp == "R14"
    assert w_match.best_local_move.is_global_best is False
    assert w_match.best_local_move.points_lost == pytest.approx(0.50)
    assert w_match.best_local_move.winrate_lost == pytest.approx(0.04)
    assert w_match.best_local_move.pv == ["R14", "R15"]

    # Case 2: Both Black and White lose 1.20 pts locally -> BOTH must be REJECTED!
    # (If White's sign were inverted, -2.00 vs -0.80 would look like -1.20 <= 0.75 and falsely pass!)
    def query_both_blunder(query: Dict[str, Any], cb: Callable, _err_cb: Optional[Callable]) -> None:
        player = query["initialPlayer"]
        if player == "B":
            # Black drops from +2.00 down to +0.80 -> loses +1.20 pts
            g_sc, l_sc, g_wr, l_wr = 2.00, 0.80, 0.60, 0.54
        else:
            # White allows Black's scoreLead to rise from -2.00 up to -0.80 -> White loses +1.20 pts!
            g_sc, l_sc, g_wr, l_wr = -2.00, -0.80, 0.35, 0.41
        cb(
            {
                "id": query["id"],
                "rootInfo": {"visits": 25, "scoreLead": g_sc, "winrate": g_wr},
                "moveInfos": [
                    {"move": "D4", "order": 0, "visits": 18, "scoreLead": g_sc, "winrate": g_wr, "pv": ["D4"]},
                    {"move": "R14", "order": 1, "visits": 7, "scoreLead": l_sc, "winrate": l_wr, "pv": ["R14"]},
                ],
            },
            False,
        )

    rejected = AIFilterRunner(spans, mask_bb, params=params_accept, query_fn=query_both_blunder).run(timeout=5.0)
    assert rejected == []


def test_stage1_policy_gate_three_pass_criteria_and_rejection(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((15, 18, 15, 18))])  # 4x4 corner: Q16..T19
    board_b = coords_to_bb([(15, 15)])  # Q16 occupied by Black
    board_w = 0
    params = AIFilterParams(
        min_region_policy_mass=0.03,
        min_best_region_policy=0.015,
        max_policy_rank_in_region=12,
    )

    # Put 15 stronger moves outside mask_bb (A1..P1) with probs 0.05..0.036 so rank > 12 unless configured
    outside_gtps = [f"{col}1" for col in "ABCDEFGHJKLMNOP"]
    assert len(outside_gtps) == 15

    # 1. Pass ONLY by min_best_region_policy (best=0.018 >= 0.015, mass=0.018 < 0.03, rank=16 > 12)
    pol_best = _blank_policy(0.0)
    for i, gtp in enumerate(outside_gtps):
        _set_policy_at_gtp(pol_best, gtp, 0.05 - i * 0.001)
    _set_policy_at_gtp(pol_best, "R16", 0.018)
    _set_policy_at_gtp(pol_best, "Q16", 0.99)  # Q16 is OCCUPIED by Black -> must be ignored!
    res1 = evaluate_policy_gate(pol_best, mask_bb, board_b, board_w, params)
    assert res1.passed is True
    assert res1.best_region_policy == pytest.approx(0.018)
    assert res1.region_policy_mass == pytest.approx(0.018)
    assert res1.best_region_rank == 16

    # 2. Pass ONLY by min_region_policy_mass (4 points x 0.009 = 0.036 >= 0.03, best=0.009 < 0.015, rank=16 > 12)
    pol_mass = _blank_policy(0.0)
    for i, gtp in enumerate(outside_gtps):
        _set_policy_at_gtp(pol_mass, gtp, 0.05 - i * 0.001)
    for gtp in ("R16", "R17", "S16", "S17"):
        _set_policy_at_gtp(pol_mass, gtp, 0.009)
    res2 = evaluate_policy_gate(pol_mass, mask_bb, board_b, board_w, params)
    assert res2.passed is True
    assert res2.best_region_policy == pytest.approx(0.009)
    assert res2.region_policy_mass == pytest.approx(0.036)
    assert res2.best_region_rank == 16

    # 3. Pass ONLY by max_policy_rank_in_region (only 9 outside moves > 0.010 -> rank=10 <= 12, best=0.010, mass=0.010)
    pol_rank = _blank_policy(0.0)
    for i, gtp in enumerate(outside_gtps[:9]):
        _set_policy_at_gtp(pol_rank, gtp, 0.09 - i * 0.005)
    _set_policy_at_gtp(pol_rank, "R16", 0.010)
    res3 = evaluate_policy_gate(pol_rank, mask_bb, board_b, board_w, params)
    assert res3.passed is True
    assert res3.best_region_policy == pytest.approx(0.010)
    assert res3.region_policy_mass == pytest.approx(0.010)
    assert res3.best_region_rank == 10

    # 4. Reject low-policy position (15 outside moves > 0.005 -> rank=16 > 12, best=0.005 < 0.015, mass=0.008 < 0.03)
    pol_low = _blank_policy(0.0)
    for i, gtp in enumerate(outside_gtps):
        _set_policy_at_gtp(pol_low, gtp, 0.05 - i * 0.001)
    _set_policy_at_gtp(pol_low, "R16", 0.005)
    _set_policy_at_gtp(pol_low, "S16", 0.003)
    res4 = evaluate_policy_gate(pol_low, mask_bb, board_b, board_w, params)
    assert res4.passed is False
    assert res4.best_region_rank == 16

    # Also verify uniform low background (15 * 0.001 = 0.015 < 0.03) does NOT spuriously pass rank <= 12
    pol_uniform = _blank_policy(0.001)
    res_uniform = evaluate_policy_gate(pol_uniform, mask_bb, board_b, board_w, params)
    assert res_uniform.best_region_rank == 346
    assert res_uniform.passed is False

    # End-to-end runner check: B passes Stage 1, W fails Stage 1 -> Stage 2 runs ONLY once (for B)!
    moves = [("B", "Q16"), ("W", "D4"), ("B", "R16")]
    spans = _build_collection_and_spans(tmp_path, [("g", moves, 6.5, "jp")], mask_bb, board_b, 0, False)

    def stage12_mock(query: Dict[str, Any], cb: Callable, _err: Optional[Callable]) -> None:
        if query["maxVisits"] == 1:
            pol = pol_best if query["initialPlayer"] == "B" else pol_low
            cb({"id": query["id"], "rootInfo": {"visits": 1, "scoreLead": 0.0, "winrate": 0.5}, "policy": pol}, False)
        else:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": 0.4, "winrate": 0.52},
                    "moveInfos": [
                        {"move": "R16", "order": 0, "visits": 20, "scoreLead": 0.4, "winrate": 0.52, "pv": ["R16"]},
                    ],
                },
                False,
            )

    runner = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(span_sampling_mode=SAMPLING_SPAN_END_ONLY, player_mode=PLAYER_MODE_BOTH),
        query_fn=stage12_mock,
    )
    matches = runner.run(timeout=5.0)
    tel = runner.telemetry
    assert tel.policy_screened == 2
    assert tel.policy_passed == 1
    assert tel.fast_mcts_evaluated == 1
    assert len(matches) == 1
    assert matches[0].player_to_move == "B"
    assert matches[0].best_local_move.is_global_best is True


def test_stage2_require_global_top_and_probe_region_if_unseen(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])  # Q16
    user_w = coords_to_bb([(13, 16)])  # O17
    moves = [("B", "Q16"), ("W", "O17"), ("B", "D4")]
    spans = _build_collection_and_spans(tmp_path, [("probe_g", moves, 6.5, "jp")], mask_bb, user_b, user_w, False)

    # Scenario A: Global top is D4 (outside mask_bb), local R14 is unseen in initial Stage 2 moveInfos!
    # When `probe_region_if_unseen=True`, runner issues follow-up query with `avoidMoves` avoiding all points
    # outside `mask_bb` for `player_to_move` `untilDepth: 1`, discovering R14 loses only 0.35 pts -> ACCEPTED!
    seen_queries: List[Dict[str, Any]] = []

    def unseen_then_probe_mock(query: Dict[str, Any], cb: Callable, _err: Optional[Callable]) -> None:
        seen_queries.append(query)
        if "avoidMoves" not in query:
            # Unconstrained Stage 2 returns only tenuki moves outside mask_bb
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": 1.20, "winrate": 0.55},
                    "moveInfos": [
                        {"move": "D16", "order": 0, "visits": 15, "scoreLead": 1.20, "winrate": 0.55, "pv": ["D16"]},
                        {"move": "Q4", "order": 1, "visits": 10, "scoreLead": 1.10, "winrate": 0.54, "pv": ["Q4"]},
                    ],
                },
                False,
            )
        else:
            # Probed local response: R14 has scoreLead=0.85 -> loses 1.20 - 0.85 = 0.35 pts for Black!
            avoid_spec = query["avoidMoves"][0]
            assert avoid_spec["player"] == "B"
            assert avoid_spec["untilDepth"] == 1
            assert "D16" in avoid_spec["moves"]
            assert "R14" not in avoid_spec["moves"]
            assert len(avoid_spec["moves"]) == NUM_POINTS - mask_bb.bit_count()
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": 0.85, "winrate": 0.53},
                    "moveInfos": [
                        {
                            "move": "R14",
                            "order": 0,
                            "visits": 22,
                            "scoreLead": 0.85,
                            "winrate": 0.53,
                            "prior": 0.02,
                            "pv": ["R14", "O16"],
                        },
                    ],
                },
                False,
            )

    # Without probe_region_if_unseen -> 0 matches, 1 query
    res_no_probe = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_END_ONLY,
            player_mode=PLAYER_MODE_BLACK,
            use_policy_gate=False,
            probe_region_if_unseen=False,
        ),
        query_fn=unseen_then_probe_mock,
    ).run(timeout=5.0)
    assert res_no_probe == []
    assert len(seen_queries) == 1

    # With probe_region_if_unseen=True -> 1 match, 2 queries (initial + avoidMoves probe)
    seen_queries.clear()
    runner_probe = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_END_ONLY,
            player_mode=PLAYER_MODE_BLACK,
            use_policy_gate=False,
            probe_region_if_unseen=True,
            max_points_lost=0.50,
        ),
        query_fn=unseen_then_probe_mock,
    )
    res_probe = runner_probe.run(timeout=5.0)
    assert len(seen_queries) == 2
    assert runner_probe.telemetry.region_probes_sent == 1
    assert len(res_probe) == 1
    m = res_probe[0]
    assert m.global_best_move == "D16"
    assert m.global_score_lead_black == pytest.approx(1.20)
    assert m.best_local_move.move_gtp == "R14"
    assert m.best_local_move.is_global_best is False
    assert m.best_local_move.points_lost == pytest.approx(0.35)
    assert m.best_local_move.winrate_lost == pytest.approx(0.02)

    # With require_global_top_in_region=True -> probe is skipped and non-global-top is rejected
    seen_queries.clear()
    res_top_only = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_END_ONLY,
            player_mode=PLAYER_MODE_BLACK,
            use_policy_gate=False,
            require_global_top_in_region=True,
            probe_region_if_unseen=True,
        ),
        query_fn=unseen_then_probe_mock,
    ).run(timeout=5.0)
    assert res_top_only == []
    assert len(seen_queries) == 1


def test_stage3_deep_confirmation_and_visit_time_budgets(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])
    user_w = coords_to_bb([(13, 16)])

    # Span covers turns [2, 5] -> 4 distinct turns
    moves = [
        ("B", "Q16"),  # T1
        ("W", "O17"),  # T2
        ("B", "D4"),  # T3
        ("W", "Q4"),  # T4
        ("B", "D16"),  # T5
        ("W", "R14"),  # T6 -> closes span [2, 5]
    ]
    spans = _build_collection_and_spans(tmp_path, [("deep_g", moves, 6.5, "jp")], mask_bb, user_b, user_w, False)

    # Stage 3 Deep Confirmation test on [T2, T5] (`span_start_and_end`, Black only -> 2 candidates):
    # Both T2 (3 stones) and T5 (5 stones) pass Stage 2 (25v), but at Stage 3 (150v) ONLY T5 holds up!
    def stage23_mock(query: Dict[str, Any], cb: Callable, _err: Optional[Callable]) -> None:
        num_stones = len(query["initialStones"])
        visits = query["maxVisits"]
        if visits == 25:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 25, "scoreLead": 1.0, "winrate": 0.55},
                    "moveInfos": [
                        {"move": "C6", "order": 0, "visits": 14, "scoreLead": 1.0, "winrate": 0.55, "pv": ["C6"]},
                        {"move": "R14", "order": 1, "visits": 11, "scoreLead": 0.6, "winrate": 0.53, "pv": ["R14"]},
                    ],
                },
                False,
            )
        else:
            assert visits == 150
            # T2 has 2 initial stones; T5 has 5 initial stones
            local_score = 0.75 if num_stones == 5 else -0.40  # T5 loses 0.25 (pass), T2 loses 1.40 (reject!)
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"visits": 150, "scoreLead": 1.0, "winrate": 0.55},
                    "moveInfos": [
                        {"move": "C6", "order": 0, "visits": 90, "scoreLead": 1.0, "winrate": 0.55, "pv": ["C6"]},
                        {
                            "move": "R14",
                            "order": 1,
                            "visits": 60,
                            "scoreLead": local_score,
                            "winrate": 0.54,
                            "pv": ["R14", "Q14"],
                        },
                    ],
                },
                False,
            )

    runner_deep = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_START_AND_END,
            player_mode=PLAYER_MODE_BLACK,
            use_policy_gate=False,
            fast_visits=25,
            enable_deep_confirm=True,
            deep_visits=150,
            max_points_lost=0.75,
        ),
        query_fn=stage23_mock,
    )
    deep_matches = runner_deep.run(timeout=5.0)
    tel_deep = runner_deep.telemetry
    assert tel_deep.fast_mcts_evaluated == 2
    assert tel_deep.fast_mcts_passed == 2
    assert tel_deep.deep_mcts_evaluated == 2
    assert tel_deep.visits_spent == 2 * 25 + 2 * 150
    assert len(deep_matches) == 1
    assert deep_matches[0].turn == 5
    assert deep_matches[0].stage_reached == 3
    assert deep_matches[0].best_local_move.visits == 60

    # Visit budget early stop: 8 candidates (4 turns x 2 players), fast_visits=25, visit_budget=50 -> stops after 2!
    runner_vbudget = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            player_mode=PLAYER_MODE_BOTH,
            use_policy_gate=False,
            fast_visits=25,
            visit_budget=50,
            max_in_flight=2,
        ),
        query_fn=lambda q, cb, _e: cb(
            {
                "id": q["id"],
                "rootInfo": {"visits": 25, "scoreLead": 0.5, "winrate": 0.52},
                "moveInfos": [
                    {"move": "R14", "order": 0, "visits": 25, "scoreLead": 0.5, "winrate": 0.52, "pv": ["R14"]}
                ],
            },
            False,
        ),
    )
    runner_vbudget.run(timeout=5.0)
    assert runner_vbudget.telemetry.stopped_reason == "visit_budget"
    assert runner_vbudget.telemetry.visits_spent == 50
    assert runner_vbudget.telemetry.queries_completed == 2

    # Time budget early stop: slow async query exceeds tiny time_budget_sec=0.04s
    def slow_query(_q: Dict[str, Any], _cb: Callable, _err: Optional[Callable]) -> None:
        # Intentionally never responds before time_budget_sec expires
        pass

    runner_tbudget = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            use_policy_gate=False,
            time_budget_sec=0.04,
            max_in_flight=2,
        ),
        query_fn=slow_query,
    )
    runner_tbudget.run(timeout=5.0)
    assert runner_tbudget.telemetry.stopped_reason == "time_budget"
    assert runner_tbudget.telemetry.running is False


class _ControlledMockEngine:
    """Thread-safe mock of `KataGoEngine` supporting controlled query release and `terminate_query`."""

    def __init__(self) -> None:
        self.base_priority = 3
        self.lock = threading.Lock()
        self.incoming: "queue.Queue[Tuple[Dict[str, Any], Callable, Optional[Callable]]]" = queue.Queue()
        self.terminated_qids: List[str] = []

    def send_query(
        self,
        query: Dict[str, Any],
        callback: Callable,
        error_callback: Optional[Callable] = None,
    ) -> None:
        self.incoming.put((query, callback, error_callback))

    def terminate_query(self, query_id: str) -> None:
        with self.lock:
            self.terminated_qids.append(query_id)


def test_pause_resume_stop_and_engine_terminate_query(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])
    user_w = coords_to_bb([(13, 16)])
    moves = [
        ("B", "Q16"),
        ("W", "O17"),
        ("B", "D4"),
        ("W", "Q4"),
        ("B", "D16"),
        ("W", "C6"),
        ("B", "R14"),
    ]
    spans = _build_collection_and_spans(tmp_path, [("ctrl_g", moves, 6.5, "jp")], mask_bb, user_b, user_w, False)

    mock_engine = _ControlledMockEngine()
    progress_events: List[Tuple[AIFilterTelemetry, Optional[AIMatchedPosition]]] = []

    runner = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_ALL_TURNS,
            player_mode=PLAYER_MODE_BOTH,
            use_policy_gate=False,
            fast_visits=25,
            max_in_flight=2,
            time_budget_sec=30.0,
        ),
        engine=mock_engine,
        progress_cb=lambda tel, match: progress_events.append((tel, match)),
    )
    runner.start()

    # With max_in_flight=2, exactly 2 queries must be dispatched initially
    q1, cb1, _ = mock_engine.incoming.get(timeout=2.0)
    q2, cb2, _ = mock_engine.incoming.get(timeout=2.0)
    assert q1["priority"] == 3
    assert mock_engine.incoming.empty()

    # Pause the runner -> completing q1 must NOT dispatch a 3rd query while paused!
    runner.pause()
    assert runner.is_paused is True
    cb1(
        {
            "id": q1["id"],
            "rootInfo": {"visits": 25, "scoreLead": 0.8, "winrate": 0.54},
            "moveInfos": [{"move": "R14", "order": 0, "visits": 25, "scoreLead": 0.8, "winrate": 0.54, "pv": ["R14"]}],
        },
        False,
    )
    time.sleep(0.08)
    assert mock_engine.incoming.empty()
    assert len(runner.matches) == 1

    # Resume the runner -> a new query (q3) is immediately dispatched to refill max_in_flight=2!
    runner.resume()
    assert runner.is_paused is False
    q3, _cb3, _ = mock_engine.incoming.get(timeout=2.0)

    # Now q2 and q3 are both in-flight. Call stop() -> runner stops and terminates BOTH q2 and q3!
    runner.stop()
    assert runner.wait(timeout=2.0) is True
    assert runner.is_running is False
    assert runner.telemetry.stopped_reason == "stopped"
    assert set(mock_engine.terminated_qids) == {q2["id"], q3["id"]}
    # Each in-flight query ID is terminated once (no duplicate terminate calls)
    assert len(mock_engine.terminated_qids) == 2
    assert any(m is not None for _t, m in progress_events)


def test_winrate_loss_rejection_partial_updates_errors_and_empty_inputs(tmp_path: Path):
    mask_bb = build_region_bb([RegionOp((13, 18, 13, 18))])
    user_b = coords_to_bb([(15, 15)])
    user_w = coords_to_bb([(13, 16)])
    moves = [("B", "Q16"), ("W", "O17"), ("B", "D4")]
    spans = _build_collection_and_spans(tmp_path, [("edge_g", moves, 6.5, "jp")], mask_bb, user_b, user_w, False)

    # Empty spans or empty mask finish immediately as "completed"
    empty_runner = AIFilterRunner([], mask_bb, query_fn=lambda *_a: None)
    assert empty_runner.run(timeout=2.0) == []
    assert empty_runner.telemetry.stopped_reason == "completed"

    zero_mask_runner = AIFilterRunner(spans, 0, query_fn=lambda *_a: None)
    assert zero_mask_runner.run(timeout=2.0) == []
    assert zero_mask_runner.telemetry.stopped_reason == "completed"

    # Partial search updates (`partial_result=True`) are ignored; White fails `max_winrate_lost` despite passing `max_points_lost`,
    # while Black experiences an engine error on Stage 1 (or Stage 2) and is counted in `queries_failed`.
    def mixed_mock(query: Dict[str, Any], cb: Callable, err_cb: Optional[Callable]) -> None:
        if query["initialPlayer"] == "B":
            assert err_cb is not None
            err_cb({"id": query["id"], "error": "simulated engine error"})
            return
        # Emit a partial result first (must be ignored), then final result where White loses only 0.30 pts
        # (-0.50 vs -0.20) but loses 0.11 winrate (0.48 vs 0.59 -> 0.11 > max_winrate_lost=0.08)!
        cb(
            {
                "id": query["id"],
                "isDuringSearch": True,
                "rootInfo": {"visits": 5, "scoreLead": -0.50, "winrate": 0.48},
                "moveInfos": [
                    {"move": "R14", "order": 0, "visits": 5, "scoreLead": -0.50, "winrate": 0.48, "pv": ["R14"]}
                ],
            },
            True,
        )
        cb(
            {
                "id": query["id"],
                "rootInfo": {"visits": 25, "scoreLead": -0.50, "winrate": 0.48},
                "moveInfos": [
                    {"move": "D16", "order": 0, "visits": 15, "scoreLead": -0.50, "winrate": 0.48, "pv": ["D16"]},
                    {"move": "R14", "order": 1, "visits": 10, "scoreLead": -0.20, "winrate": 0.59, "pv": ["R14"]},
                ],
            },
            False,
        )

    runner = AIFilterRunner(
        spans,
        mask_bb,
        params=AIFilterParams(
            span_sampling_mode=SAMPLING_SPAN_END_ONLY,
            player_mode=PLAYER_MODE_BOTH,
            use_policy_gate=False,
            max_points_lost=0.75,
            max_winrate_lost=0.08,
        ),
        query_fn=mixed_mock,
    )
    assert runner.run(timeout=5.0) == []
    assert runner.telemetry.queries_failed == 1
    assert runner.telemetry.queries_completed == 1
    assert runner.telemetry.queries_per_sec >= 0.0
