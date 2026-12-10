import math

import pytest

from katrain.joseki.dataset import MatchSpan
from katrain.joseki.explorer import (
    ExplorerParams,
    JosekiEvalCache,
    JosekiExplorerSession,
    compute_minimax_path_loss,
)
from katrain.joseki.symmetry import RegionOp, SymmetryTransform, build_region_bb
from tests.test_joseki_explorer import _make_indexed_game


def test_minimax_path_loss_catches_horizon_delayed_mid_sequence_blunders():
    # Exact failure scenario:
    # Base score = 0.0.
    # Ply 1 (W): score = +0.2 (W loses 0.2pt).
    # Ply 2 (B): B plays a terrible blunder, but shallow search misses W's tesuji refutation -> score still +0.2!
    # Ply 3 (W): W plays the refutation on the board -> score crashes from +0.2 to -9.5!
    # Ply 4 (B): B plays a 0.1pt follow-up -> score = -9.6.
    # Naive step-by-step loss gave 0.2 + 0.0 + 0.0 + 0.1 = 0.3pt (FALSE PASS!).
    # Backward minimax path loss propagates -9.5 back to Ply 2 -> charges 9.7pt loss to Black!
    scores = [0.0, 0.2, 0.2, -9.5, -9.6]
    players = ["W", "B", "W", "B"]
    cum_loss, last_step = compute_minimax_path_loss(scores, players)
    assert cum_loss == pytest.approx(10.0)
    assert last_step == pytest.approx(0.1)

    # Mutual blunders (+6.0 by W, then -6.0 by B) do NOT cancel out:
    cum_mutual, _ = compute_minimax_path_loss([0.0, 6.0, 0.0], ["W", "B"])
    assert cum_mutual == pytest.approx(12.0)

    # Deeper search discovering Move 1 is BETTER for W than S_0 estimated is NEVER falsely penalized:
    cum_better, step_better = compute_minimax_path_loss([0.0, -1.5], ["W"])
    assert cum_better == pytest.approx(0.0)
    assert step_better == pytest.approx(0.0)


def test_current_game_viability_distinguishes_viable_elsewhere_from_displayed_game():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)

    g1 = _make_indexed_game(0, "GameFailC17", "PlayerW1")
    g2 = _make_indexed_game(1, "GamePassC17", "PlayerW2")
    g1.komi = 5.5
    g2.komi = 7.5

    spans = [MatchSpan(g1, tf, 3, 5, None), MatchSpan(g2, tf, 3, 5, None)]

    # C17 (2, 16) loses 4.5pt in g1 (> 2.0pt -> RED ring on g1!), while losing 0.1pt in g2 (GREEN ring on g2!).
    # D16 (3, 15) loses 0.3pt in BOTH g1 and g2 (GREEN ring on both!).
    def mock_query_fn(query, cb, _err_cb):
        is_g1 = query["komi"] == 5.5
        moves = query["moves"]
        c17_sc = 4.5 if is_g1 else 0.1
        if not moves:
            pv_c17 = ["C17", "C16", "D16"] if not is_g1 else ["C17", "D16"]
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 24},
                    "moveInfos": [
                        {"move": "D16", "visits": 10, "scoreLead": 0.3, "order": 0, "pv": ["D16", "E16", "C16"]},
                        {"move": "C17", "visits": 8, "scoreLead": c17_sc, "order": 1, "pv": pv_c17},
                    ],
                },
                False,
            )
            return
        if moves == [["W", "C17"]]:
            cb({"id": query["id"], "rootInfo": {"scoreLead": c17_sc, "visits": 24}, "moveInfos": []}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.3, "visits": 24}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_line_points_lost=2.0, eval_visits=24, child_seed_min_visits=4),
        eval_cache=JosekiEvalCache(),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    snap = sess.snapshot()

    # Tree-wide game counts: D16 -> 2 games, C17 -> 1 game!
    by_gtp = {c.move_gtp: c for c in snap.candidates}
    assert by_gtp["D16"].surviving_games == 2
    assert by_gtp["C17"].surviving_games == 1

    # On g1: C17 has cum_loss = 4.5 > 2.0 (non-viable in g1!), while D16 has step_loss = 0.3 <= 0.5 (viable in g1!)
    g1_mg = next(mg for mg in snap.matched_games if mg.game.uid == 0)
    vt1 = g1_mg.valid_turns[0]
    losses_g1 = sess.candidate_losses_for_game_turn(vt1.span, vt1.turn, [], [(2, 16), (3, 15)])
    assert losses_g1[(2, 16)] is not None and losses_g1[(2, 16)][1] == pytest.approx(4.5)
    assert losses_g1[(3, 15)] is not None and losses_g1[(3, 15)][0] == pytest.approx(0.3)

    # On g2: BOTH C17 (0.1pt) and D16 (0.3pt) are viable, AND per-game hover PV branches match g2's specific PV!
    g2_mg = next(mg for mg in snap.matched_games if mg.game.uid == 1)
    vt2 = g2_mg.valid_turns[0]
    losses_g2 = sess.candidate_losses_for_game_turn(vt2.span, vt2.turn, [], [(2, 16), (3, 15)])
    assert losses_g2[(2, 16)] is not None and losses_g2[(2, 16)][1] == pytest.approx(0.1)
    assert not math.isinf(losses_g2[(2, 16)][1])

    details_g2 = sess.candidate_details_for_game_turn(vt2.span, vt2.turn, [], [(2, 16), (3, 15)])
    assert details_g2[(2, 16)] is not None
    assert details_g2[(2, 16)].pv_coords == ((2, 16), (2, 15), (3, 15))
    assert details_g2[(3, 15)] is not None
    assert details_g2[(3, 15)].pv_coords == ((3, 15), (4, 15), (2, 15))

    sess.close()


def test_intermediate_seeded_nodes_always_expand_full_root_search_on_active_line():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    g = _make_indexed_game(0, "A", "B")
    spans = [MatchSpan(g, tf, 3, 5, None)]

    # At root `()`, W C17 (2, 16) gets 4 visits with optimistic leaf scoreLead = 0.1.
    # When W C17 is actually searched as a root node (`moves == [["W", "C17"]]`), 24-visit search discovers
    # it actually loses 6.0 points (scoreLead = +6.0)!
    # Even if the user immediately clicks two moves `W C17 -> B C16` so `W C17` is an INTERMEDIATE node (`not is_tip`),
    # `require_root_on_line=True` MUST expand `[["W", "C17"]]` as a root search and reject the line!
    def mock_query_fn(query, cb, _err_cb):
        moves = query["moves"]
        if not moves:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 24},
                    "moveInfos": [{"move": "C17", "visits": 4, "scoreLead": 0.1, "order": 0}],
                },
                False,
            )
            return
        if moves == [["W", "C17"]]:
            cb({"id": query["id"], "rootInfo": {"scoreLead": 6.0, "visits": 24}, "moveInfos": []}, False)
            return
        if moves == [["W", "C17"], ["B", "C16"]]:
            cb({"id": query["id"], "rootInfo": {"scoreLead": 6.0, "visits": 24}, "moveInfos": []}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 24}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_line_points_lost=2.0, eval_visits=24, child_seed_min_visits=4),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)

    # Rapidly play BOTH moves `W C17` then `B C16` so `W C17` is an intermediate prefix!
    sess.play_move((2, 16))
    sess.play_move((2, 15))
    assert sess.wait_idle(timeout=5.0)
    assert len(sess.snapshot().matched_games) == 0

    sess.close()


def test_hover_pv_extends_to_ten_moves_across_full_board():
    mask = build_region_bb([RegionOp((0, 4, 14, 18))])
    tf = SymmetryTransform(0, False)
    g = _make_indexed_game(0, "HoverB", "HoverW")
    sp = MatchSpan(g, tf, 3, 5, None)

    # Initial root query only has a 3-move PV `["C17", "C16", "D16"]`.
    # When `request_hover_pv` is triggered with `target_len = 10`, two chained rollouts extend the PV
    # all the way to 10 moves, including moves outside `mask` (`F17`, `G17`, `Q10`, ...)!
    def mock_query_fn(query, cb, _err_cb):
        moves = query["moves"]
        if not moves:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 24},
                    "moveInfos": [
                        {"move": "C17", "visits": 10, "scoreLead": 0.1, "order": 0, "pv": ["C17", "C16", "D16"]},
                    ],
                },
                False,
            )
            return
        if len(moves) == 3:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.1, "visits": 24},
                    "moveInfos": [
                        {"move": "E17", "visits": 12, "scoreLead": 0.1, "order": 0, "pv": ["E17", "E16", "F17", "F16"]},
                    ],
                },
                False,
            )
            return
        if len(moves) == 7:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.1, "visits": 24},
                    "moveInfos": [
                        {"move": "G17", "visits": 12, "scoreLead": 0.1, "order": 0, "pv": ["G17", "G16", "H17", "H16"]},
                    ],
                },
                False,
            )
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 24}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=[sp],
        params=ExplorerParams(max_line_points_lost=2.0, eval_visits=24, child_seed_min_visits=6),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    vt = sess.snapshot().matched_games[0].valid_turns[0]

    # Initially 3 moves in PV
    det0 = sess.candidate_details_for_game_turn(vt.span, vt.turn, [], [(2, 16)])[(2, 16)]
    assert det0 is not None and len(det0.pv_coords) == 3

    # Request hover extension to 10 moves -> extends cleanly across `mask` boundary (`F17`, `G17`, `H17`)!
    sess.request_hover_pv(vt.span, vt.turn, [], (2, 16), target_len=10)
    det10 = sess.candidate_details_for_game_turn(vt.span, vt.turn, [], [(2, 16)])[(2, 16)]
    assert det10 is not None and len(det10.pv_coords) == 10
    # Verify outside-box moves F17=(5,16), G17=(6,16), H17=(7,16) are included!
    assert (5, 16) in det10.pv_coords and (6, 16) in det10.pv_coords and (7, 16) in det10.pv_coords

    sess.close()


def test_depth1_breadth_first_prefetch_orders_by_viability_and_stops_at_depth1():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)

    games = [_make_indexed_game(i, f"PB{i}", f"PW{i}") for i in range(3)]
    for i, g in enumerate(games):
        g.komi = 5.5 + i  # distinct BoardKeys for g0, g1, g2
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]

    dispatched: list[tuple[int, tuple[tuple[str, str], ...], int]] = []

    # At root `()`:
    # - C17 passes in ALL 3 games (most viable: 3 games!)
    # - D15 passes in 2 games (g0, g1: 2 games!)
    # - B17 passes in 1 game (g0: 1 game!)
    # - A19 fails in ALL 3 games (0 games -> MUST NOT be prefetched!)
    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] - 5.5))
        moves = tuple((m[0], m[1]) for m in query["moves"])
        vis_req = int(query["maxVisits"])
        dispatched.append((g_idx, moves, vis_req))

        if not moves:
            c17_sc = 0.2
            d15_sc = 0.4 if g_idx < 2 else 5.0
            b17_sc = 0.6 if g_idx == 0 else 5.0
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 24},
                    "moveInfos": [
                        {"move": "C17", "visits": 10, "scoreLead": c17_sc, "order": 0},
                        {"move": "D15", "visits": 8, "scoreLead": d15_sc, "order": 1},
                        {"move": "B17", "visits": 6, "scoreLead": b17_sc, "order": 2},
                        {"move": "A19", "visits": 6, "scoreLead": 6.0, "order": 3},
                    ],
                },
                False,
            )
            return

        if moves == (("W", "C17"),):
            # Nominates B C16 with visits=3 (< seed=6 so Wave 2 queues speculative cand_eval_visits=12 for B C16!)
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.2, "visits": vis_req},
                    "moveInfos": [{"move": "C16", "visits": 3, "scoreLead": 0.1, "order": 0}],
                },
                False,
            )
            return

        if moves == (("W", "D15"),):
            sc = 0.4 if g_idx < 2 else 5.0
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": sc, "visits": vis_req},
                    "moveInfos": [{"move": "C15", "visits": 3, "scoreLead": sc, "order": 0}],
                },
                False,
            )
            return

        if moves == (("W", "B17"),):
            sc = 0.6 if g_idx == 0 else 5.0
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": sc, "visits": vis_req},
                    "moveInfos": [{"move": "B16", "visits": 3, "scoreLead": sc, "order": 0}],
                },
                False,
            )
            return

        # Depth-1 reply candidate evaluation (e.g. (("W", "C17"), ("B", "C16"))) also nominates deeper moves,
        # which MUST NOT be expanded because prefetch stops strictly at Depth 1!
        cb(
            {
                "id": query["id"],
                "rootInfo": {"scoreLead": 0.2, "visits": vis_req},
                "moveInfos": [{"move": "D16", "visits": 2, "scoreLead": 0.2, "order": 0}],
            },
            False,
        )

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            max_line_points_lost=2.0,
            fast_eval_visits=10,
            eval_visits=24,
            cand_eval_visits=6,
            child_seed_min_visits=6,
            enable_depth1_prefetch=True,
            enable_background_stabilize=False,
            max_turns_per_game=1,
            max_in_flight=1,  # serial dispatch so exact breadth-first order is deterministic!
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_prefetch_idle(timeout=5.0)

    # 1. Loading bar is 100% complete (`busy == False`, `progress_frac == 1.0`)
    snap0 = sess.snapshot()
    assert snap0.busy is False and snap0.progress_frac == pytest.approx(1.0)

    # 2. Check exact breadth-first viability order of Wave-1 Depth-1 root expansions (`vis_req == 10` fast_eval_visits,
    #    because 0.2pt, 0.4pt, 0.6pt are all safely below `2.0 - 0.85 = 1.15pt`!):
    wave1_moves = [m[0][1] for _g, m, v in dispatched if len(m) == 1 and v == 10]
    # All 3 C17 games (most viable) BEFORE the 2 D15 games BEFORE the 1 B17 game, and ZERO A19!
    assert wave1_moves == ["C17", "C17", "C17", "D15", "D15", "B17"]

    # 3. Check Wave-2 candidate reply evaluations (`len(m) == 2`, `vis_req == 6`) came AFTER Wave-1
    #    and ALSO followed C17's replies -> D15's replies -> B17's replies!
    wave2_parents = [m[0][1] for _g, m, v in dispatched if len(m) == 2 and v == 6]
    assert wave2_parents == ["C17", "C17", "C17", "D15", "D15", "B17"]

    # 4. Hard stop at Depth 1: ZERO queries with `len(moves) > 2`, and ZERO root expansions at `len(moves) == 2`!
    assert all(len(m) <= 2 for _g, m, _v in dispatched)
    assert not any(len(m) == 2 and v >= 10 for _g, m, v in dispatched)

    # 5. Now when the user clicks C17 (2, 16), the entire next layer is ALREADY cached -> 0 foreground queries needed!
    count_before_click = len(dispatched)
    assert sess.play_move((2, 16))
    snap_after_click = sess.snapshot()
    assert snap_after_click.busy is False
    assert snap_after_click.progress_frac == pytest.approx(1.0)
    assert len(snap_after_click.matched_games) == 3
    assert any(c.move_gtp == "C16" and c.surviving_games == 3 for c in snap_after_click.candidates)
    fg_queries_after_click = [
        x
        for x in dispatched[count_before_click:]
        if len(x[1]) <= 1 or (len(x[1]) == 2 and x[1][1] == ("B", "C16") and x[2] == 6)
    ]
    assert fg_queries_after_click == []

    sess.close()


def test_uncertainty_band_skips_confirm_for_safe_or_busted_lines_and_confirms_borderline():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    games = [_make_indexed_game(i, f"UB{i}", f"UW{i}") for i in range(3)]
    for i, g in enumerate(games):
        g.komi = 5.5 + i
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]

    calls_by_game: dict[int, list[int]] = {0: [], 1: [], 2: []}

    # g0: loses 0.7pt (<= 2.0 - 0.85 = 1.15pt -> SAFE, 10v only, NO 24v confirmation!)
    # g1: loses 1.7pt at 10v (inside [1.15, 2.85] -> BORDERLINE, triggers 24v confirmation -> 2.3pt > 2.0 -> rejected!)
    # g2: loses 4.2pt (>= 2.0 + 0.85 = 2.85pt -> BUSTED, 10v only, NO 24v confirmation!)
    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] - 5.5))
        moves = query["moves"]
        vis = int(query["maxVisits"])
        if moves == [["W", "C17"]]:
            calls_by_game[g_idx].append(vis)
            if g_idx == 0:
                sc = 0.7
            elif g_idx == 1:
                sc = 1.7 if vis < 24 else 2.3
            else:
                sc = 4.2
            cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": vis}, "moveInfos": []}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": vis}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            max_line_points_lost=2.0,
            fast_eval_visits=10,
            eval_visits=24,
            cand_eval_visits=6,
            uncertainty_margin=0.85,
            enable_depth1_prefetch=False,
            max_turns_per_game=1,
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    assert sess.play_move((2, 16))
    assert sess.wait_idle(timeout=5.0)

    # g0 (0.7pt) and g2 (4.2pt) ONLY ran 10v; ONLY g1 (1.7pt borderline) ran [10, 24] and got caught at 2.3pt!
    assert calls_by_game[0] == [10]
    assert calls_by_game[2] == [10]
    assert calls_by_game[1] == [10, 24]
    assert [mg.game.uid for mg in sess.snapshot().matched_games] == [0]

    sess.close()


def test_depth0_evicts_all_red_games_and_backfills_viable_games():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    # g0 & g1 have urgent fights elsewhere so EVERY local move loses > 2.0pt (-3.1pt, -8.7pt)!
    # g2 & g3 further down the sorted list have viable local moves (0.3pt loss)!
    games = [_make_indexed_game(i, f"MB{i}", f"MW{i}") for i in range(4)]
    for i, g in enumerate(games):
        g.komi = 5.5 + i
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]

    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] - 5.5))
        moves = query["moves"]
        vis = int(query["maxVisits"])
        local_sc = 6.5 if g_idx in (0, 1) else 0.3
        if not moves:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": vis},
                    "moveInfos": [
                        {"move": "C17", "visits": 5, "scoreLead": local_sc, "order": 0},
                        {"move": "D15", "visits": 4, "scoreLead": local_sc + 0.5, "order": 1},
                    ],
                },
                False,
            )
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": local_sc, "visits": vis}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            max_line_points_lost=2.0,
            max_games=2,
            enable_depth1_prefetch=False,
            max_turns_per_game=1,
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    snap = sess.snapshot()
    # g0 & g1 (where all local moves lost > 2.0pt) are EVICTED at Depth 0 and replaced by g2 & g3!
    assert [mg.game.uid for mg in snap.matched_games] == [2, 3]
    sess.close()


def test_games_rejected_at_depth0_never_reenter_after_playing_a_move():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    # g0 & g1 sort first but are rejected at the Joseki Head (their nominated local moves lose 6.5pt).
    # B16 is not nominated there, yet would lose only 0.5pt in g0 & g1 if evaluated on its own.
    games = [_make_indexed_game(i, f"RB{i}", f"RW{i}") for i in range(4)]
    for i, g in enumerate(games):
        g.komi = 5.5 + i
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]

    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] - 5.5))
        moves = query["moves"]
        vis = int(query["maxVisits"])
        local_sc = 6.5 if g_idx in (0, 1) else 0.3
        if not moves:
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": vis},
                    "moveInfos": [
                        {"move": "C17", "visits": 5, "scoreLead": local_sc, "order": 0},
                        {"move": "D15", "visits": 4, "scoreLead": local_sc + 0.5, "order": 1},
                    ],
                },
                False,
            )
            return
        sc = 0.5 if moves[0][1] == "B16" else local_sc
        cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": vis}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            max_line_points_lost=2.0,
            max_games=2,
            enable_depth1_prefetch=False,
            max_turns_per_game=1,
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    assert [mg.game.uid for mg in sess.snapshot().matched_games] == [2, 3]

    assert sess.play_move((1, 15))  # W B16
    assert sess.wait_idle(timeout=5.0)
    # The displayed games stay; g0 & g1 must not displace them just because B16 alone is cheap there.
    assert [mg.game.uid for mg in sess.snapshot().matched_games] == [2, 3]
    sess.close()


def test_dataset_pack_toggle_and_exclusive_selection(tmp_path):
    from katrain.joseki.dataset import JosekiDatasetCollection, parse_sgf_mainline_fast, write_records_to_sqlite

    sgf_a = b"(;FF[4]GM[1]SZ[19]PB[A1]PW[A2]BR[5k]WR[5k]" + b";B[dd];W[pp]" * 20 + b")"
    sgf_b = b"(;FF[4]GM[1]SZ[19]PB[B1]PW[B2]BR[4d]WR[4d]" + b";B[pd];W[dp]" * 20 + b")"
    rec_a = parse_sgf_mainline_fast(sgf_a, source_key="a:1")
    rec_b = parse_sgf_mainline_fast(sgf_b, source_key="b:1")
    assert rec_a is not None and rec_b is not None

    write_records_to_sqlite(tmp_path / "pack_alpha.db", [rec_a], pack_label="Alpha Pack")
    write_records_to_sqlite(tmp_path / "pack_beta.db", [rec_b], pack_label="Beta Pack")

    ds = JosekiDatasetCollection(datasets_dir=tmp_path)
    assert ds.reload_all() == 2

    # Exclusive 'Only' selection on pack_beta -> only 1 game loaded!
    assert ds.enable_only_pack("pack_beta") == 1
    assert [g.black_name for g in ds.games] == ["B1"]

    # Toggle pack_beta OFF -> 0 games loaded
    assert ds.set_pack_enabled("pack_beta", False) == 0

    # Enable all -> both packs active again, and persisted across reload!
    assert ds.enable_all_packs() == 2
    ds2 = JosekiDatasetCollection(datasets_dir=tmp_path)
    assert ds2.reload_all() == 2


def test_explorer_pause_resume_preserves_line_and_navigation():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    g0 = _make_indexed_game(0, "Alice", "Bob")
    spans = [MatchSpan(g0, tf, 3, 5, None)]

    def mock_query_fn(query, cb, _err_cb):
        vis = int(query["maxVisits"])
        cb(
            {
                "id": query["id"],
                "rootInfo": {"scoreLead": 0.0, "visits": vis},
                "moveInfos": [
                    {"move": "C16", "visits": 5, "scoreLead": 0.0, "order": 0},
                    {"move": "D15", "visits": 5, "scoreLead": 0.0, "order": 1},
                    {"move": "C15", "visits": 5, "scoreLead": 0.0, "order": 2},
                ],
            },
            False,
        )

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_line_points_lost=2.0, enable_depth1_prefetch=False, max_turns_per_game=1),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    assert sess.play_move((2, 15))  # 1: W C16
    assert sess.play_move((3, 14))  # 2: B D15
    assert sess.wait_idle(timeout=5.0)
    assert sess.snapshot().active_seq == [("W", (2, 15)), ("B", (3, 14))]

    # Simulate leaving to Analysis mode and returning to Joseki mode
    sess.pause()
    sess.resume()
    assert sess.wait_idle(timeout=5.0)

    # Arrow-key step_left / step_right and playing the next move continue from move #2!
    assert sess.step_left()
    assert sess.snapshot().active_seq == [("W", (2, 15))]
    assert sess.step_right()
    assert sess.snapshot().active_seq == [("W", (2, 15)), ("B", (3, 14))]
    assert sess.play_move((2, 14))  # 3: W C15 continues the line (never resets!)
    assert sess.wait_idle(timeout=5.0)
    assert sess.snapshot().active_seq == [("W", (2, 15)), ("B", (3, 14)), ("W", (2, 14))]
    sess.close()


def test_phase_weighted_sort_still_finds_every_key_moment_of_listed_games():
    from katrain.joseki.sorting import JosekiSortConfig

    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    games = [_make_indexed_game(i, f"KB{i}", f"KW{i}") for i in range(4)]
    spans = [MatchSpan(g, tf, 4, 16, None) for g in games]

    def mock_query_fn(query, cb, _err_cb):
        vis = int(query["maxVisits"])
        cb(
            {
                "id": query["id"],
                "rootInfo": {"scoreLead": 0.0, "visits": vis},
                "moveInfos": [{"move": "C17", "visits": 5, "scoreLead": 0.1, "order": 0}],
            },
            False,
        )

    # With an opening weight, each game's first turn outranks every game's later turns, so the walk
    # fills the list from first turns alone; the later turns must still be attached as key moments.
    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_games=2, enable_depth1_prefetch=False, max_turns_per_game=4),
        sort_config=JosekiSortConfig(opening_weight=1.0, skill_weight=0.0),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    snap = sess.snapshot()
    assert len(snap.matched_games) == 2
    assert all(len(mg.valid_turns) > 1 for mg in snap.matched_games), [
        [vt.turn for vt in mg.valid_turns] for mg in snap.matched_games
    ]
    sess.close()


def test_listed_games_are_always_ordered_by_their_best_local_move():
    from katrain.joseki.sorting import JosekiSortConfig, sort_explorer_games

    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    games = [_make_indexed_game(i, f"LB{i}", f"LW{i}") for i in range(3)]
    for i, g in enumerate(games):
        g.komi = 5.5 + i
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]
    best_local = {0: 0.4, 1: 0.0, 2: 0.2}  # points the best corner move loses in each game

    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] - 5.5))
        vis = int(query["maxVisits"])
        loss = best_local[g_idx]
        if not query["moves"]:
            infos = [
                {"move": "C17", "visits": 5, "scoreLead": loss, "order": 0},
                {"move": "D15", "visits": 4, "scoreLead": loss + 0.9, "order": 1},
            ]
            cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": vis}, "moveInfos": infos}, False)
            return
        sc = loss if query["moves"][0][1] == "C17" else loss + 0.9
        cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": vis}, "moveInfos": []}, False)

    cfg = JosekiSortConfig(skill_weight=1.0)  # no loss weight: ordering by loss is built in
    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(enable_depth1_prefetch=False, max_turns_per_game=1),
        sort_config=cfg,
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    snap = sess.snapshot()
    # No move has been played yet, so every game's line loss is 0: the sort must look at the best local move.
    assert {mg.game.uid: round(mg.valid_turns[0].sort_loss, 2) for mg in snap.matched_games} == best_local
    ordered = sort_explorer_games(snap.matched_games, cfg, mask_bb=mask)
    assert [mg.game.uid for mg in ordered] == [1, 2, 0]
    sess.close()
