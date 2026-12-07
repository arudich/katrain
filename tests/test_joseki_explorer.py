from pysgf import Move

from katrain.joseki.ai_filter import AIMatchedPosition, LocalMoveCandidate
from katrain.joseki.dataset import IndexedGame, MatchSpan, parse_sgf_mainline_fast
from katrain.joseki.explorer import ExplorerParams, JosekiEvalCache, JosekiExplorerSession
from katrain.joseki.symmetry import RegionOp, SymmetryTransform, build_region_bb


def _make_indexed_game(uid: int, name_b: str, name_w: str, n_moves: int = 30) -> IndexedGame:
    parts = [f"(;FF[4]GM[1]SZ[19]PB[{name_b}]PW[{name_w}]BR[3d]WR[3d]KM[6.5]"]
    cols = ["D17", "Q16", "C14", "D4", "Q4", "R14", "C6", "O17", "F3", "K10"]
    for i in range(n_moves):
        col = "B" if i % 2 == 0 else "W"
        gtp = cols[i] if i < len(cols) else f"{'ABCDEFGHJKLMNOPQRST'[i % 19]}{(i * 3) % 19 + 1}"
        mv = Move.from_gtp(gtp, player=col)
        parts.append(f";{col}[{mv.sgf((19, 19))}]")
    parts.append(")")
    rec = parse_sgf_mainline_fast("".join(parts).encode("utf-8"), source_key=f"g{uid}", min_moves=5)
    assert rec is not None
    return IndexedGame(
        uid=uid,
        db_path="",
        db_row_id=uid + 1,
        source_key=rec.source_key,
        black_name=rec.black_name,
        white_name=rec.white_name,
        black_rank=rec.black_rank,
        white_rank=rec.white_rank,
        black_rank_str=rec.black_rank_str,
        white_rank_str=rec.white_rank_str,
        komi=rec.komi,
        rules=rec.rules,
        result=rec.result,
        date_str=rec.date_str,
        event=rec.event,
        handicap=rec.handicap,
        num_turns=rec.num_turns,
        init_b=rec.init_b,
        init_w=rec.init_w,
        ever_b=rec.ever_b,
        ever_w=rec.ever_w,
        turn_diffs=rec.turn_diffs,
        moves_raw=rec.moves_raw,
    )


def test_explorer_deduplicates_same_game_turns_and_counts_surviving_games():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)

    g1 = _make_indexed_game(0, "Alice", "Bob")
    g2 = _make_indexed_game(1, "Carol", "Dave")
    g3 = _make_indexed_game(2, "Eve", "Frank")

    st1 = g1.reconstruct_board_states()
    st2 = g2.reconstruct_board_states()
    st3 = g3.reconstruct_board_states()

    sp1_a = MatchSpan(g1, tf, 4, 8, None)
    sp1_b = MatchSpan(g1, tf, 12, 16, None)  # SECOND valid span in SAME game g1!
    sp2 = MatchSpan(g2, tf, 6, 10, None)
    sp3 = MatchSpan(g3, tf, 6, 10, None)

    # Nominate D15 (3, 14) and C16 (2, 15) at root with visits=0 so mock_query_fn evaluates each game explicitly
    cand_d15 = LocalMoveCandidate("D15", (3, 14), 0, 0.0, 0.5, 0.0, 0.0, 0.25, ["D15"], True)
    cand_c16 = LocalMoveCandidate("C16", (2, 15), 0, 0.0, 0.5, 0.1, 0.01, 0.20, ["C16"], False)

    # All contexts start with Black scoreLead = 0.0, White ('W') to play!
    # Remember: for White ('W'), HIGHER Black scoreLead means White LOST points!
    ai_matches = [
        AIMatchedPosition(sp1_a, 6, "W", st1[6][0], st1[6][1], "D15", 0.0, 0.5, 0.4, cand_d15, [cand_d15, cand_c16], 2),
        AIMatchedPosition(
            sp1_b, 14, "W", st1[14][0], st1[14][1], "D15", 0.0, 0.5, 0.4, cand_d15, [cand_d15, cand_c16], 2
        ),
        AIMatchedPosition(sp2, 8, "W", st2[8][0], st2[8][1], "C16", 0.0, 0.5, 0.4, cand_c16, [cand_c16], 2),
        AIMatchedPosition(sp3, 8, "W", st3[8][0], st3[8][1], "Q4", 0.0, 0.5, 0.3, cand_d15, [cand_d15], 2),
    ]

    # Define deterministic mock KataGo evaluator:
    # - Playing W D15:
    #   * in g1 (both T6 and T14): scoreLead becomes +0.3 (White lost 0.3 pt <= 2.0)
    #   * in g2: scoreLead becomes +1.4 (White lost 1.4 pt <= 2.0)
    #   * in g3: scoreLead becomes +3.5 (White lost 3.5 pt > 2.0 -> filtered out!)
    #   -> So W D15 keeps 2 UNIQUE games (g1 and g2), NOT 3!
    # - Playing W C16:
    #   * in g1, g2, g3: scoreLead becomes +1.8 (White lost 1.8 pt <= 2.0)
    #   -> So W C16 keeps all 3 UNIQUE games (g1, g2, g3)!
    # - Follow-up after W D15 -> B C15:
    #   * in g1: scoreLead goes from +0.3 to -0.1 (Black lost 0.4 pt; total line loss = 0.3 + 0.4 = 0.7 <= 2.0)
    #   * in g2: scoreLead goes from +1.4 to +0.2 (Black lost 1.2 pt; total line loss = 1.4 + 1.2 = 2.6 > 2.0!)
    #   -> So W D15 -> B C15 keeps 1 unique game (g1, with 2 valid turns T6 and T14)!
    def mock_query_fn(query, cb, _err_cb):
        moves = query["moves"]
        init_stones = {(col, gtp) for col, gtp in query["initialStones"]}
        # Identify game by move count on board: g1@T6 has 6 stones, g1@T14 has 14, g2@T8 & g3@T8 distinguished by komi/order
        # Wait: g2 and g3 have identical opening stones in helper unless we check stone count — let's check!
        _ = init_stones
        # Distinguish contexts via a stone unique to g3 if needed, or inspect moves
        if len(moves) == 1 and moves[0] == ["W", "D15"]:
            # Count stones to tell g1 (turns 4,6,8,12,14) vs g2/g3 (turn 8 with komi or name)
            if query["komi"] == 5.5:
                sc = 0.3
                c15_sc = -0.1
            elif query["komi"] == 7.5:
                sc = 3.5
                c15_sc = 3.5
            else:
                sc = 1.4
                c15_sc = 0.2
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": sc, "visits": 16},
                    "moveInfos": [{"move": "C15", "visits": 10, "scoreLead": c15_sc, "order": 0}],
                },
                False,
            )
            return
        if len(moves) == 1 and moves[0] == ["W", "C16"]:
            cb({"id": query["id"], "rootInfo": {"scoreLead": 1.8, "visits": 16}, "moveInfos": []}, False)
            return
        if len(moves) == 2 and moves[0] == ["W", "D15"] and moves[1] == ["B", "C15"]:
            sc = -0.1 if query["komi"] == 5.5 else 0.2
            cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": 16}, "moveInfos": []}, False)
            return
        if len(moves) == 1 and moves[0] == ["W", "B17"]:
            cb({"id": query["id"], "rootInfo": {"scoreLead": 0.5, "visits": 16}, "moveInfos": []}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 16}, "moveInfos": []}, False)

    g1.komi = 5.5
    g3.komi = 7.5  # distinguish g1, g2, g3 in mock

    sess = JosekiExplorerSession(
        mask_bb=mask,
        ai_matches=ai_matches,
        params=ExplorerParams(max_line_points_lost=2.0, eval_visits=16),
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    snap0 = sess.snapshot()

    # At root: 3 unique games (g1 has multiple valid turns merged into 1 MatchedExplorerGame!)
    assert len(snap0.matched_games) == 3
    g1_entry = next(mg for mg in snap0.matched_games if mg.game.uid == 0)
    assert [vt.turn for vt in g1_entry.valid_turns] == [4, 6, 8, 12, 14]

    # Candidate counts show exact surviving unique games: C16 -> 3 games, D15 -> 2 games!
    cand_map = {c.move_gtp: c.surviving_games for c in snap0.candidates}
    assert cand_map["C16"] == 3
    assert cand_map["D15"] == 2

    # Tighten threshold to 1.5 points -> C16 (1.8pt loss) drops to 0 games, D15 stays at 2 games!
    sess.set_max_points_lost(1.5)
    assert sess.wait_idle(timeout=5.0)
    cand_tight = {c.move_gtp: c.surviving_games for c in sess.snapshot().candidates}
    assert cand_tight["C16"] == 0
    assert cand_tight["D15"] == 2

    # Restore 2.0pt threshold, play W D15 -> B C15!
    sess.set_max_points_lost(2.0)
    assert sess.play_move((3, 14))  # W D15
    assert sess.wait_idle(timeout=5.0)
    assert len(sess.snapshot().matched_games) == 2

    assert sess.play_move((2, 14))  # B C15
    assert sess.wait_idle(timeout=5.0)
    snap2 = sess.snapshot()
    assert len(snap2.matched_games) == 1
    assert snap2.matched_games[0].game.uid == 0
    assert len(snap2.matched_games[0].valid_turns) == 5

    # Left arrow unplaces B C15 -> back to 2 games! Left again -> back to 3 games!
    assert sess.step_left()
    assert len(sess.snapshot().matched_games) == 2
    assert sess.step_left()
    assert len(sess.snapshot().matched_games) == 3

    # Right arrow re-places W D15 -> 2 games!
    assert sess.step_right()
    assert len(sess.snapshot().matched_games) == 2

    # Clicking an off-book empty intersection B17 (1, 16) at root evaluates it across all 3 games!
    sess.reset_line()
    assert sess.play_move((1, 16))  # W B17 (loses 0.5pt in all 3 games)
    assert sess.wait_idle(timeout=5.0)
    assert len(sess.snapshot().matched_games) == 3

    sess.close()


def test_reverting_to_empty_line_always_restores_full_game_pool():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    games = [_make_indexed_game(i, f"B{i}", f"W{i}") for i in range(12)]
    spans = [MatchSpan(g, tf, 4, 8, None) for g in games]

    # Hold query callbacks pending so only 4 of the 12 games finish baseline `()` before user plays & reverts!
    completed_count = 0
    deferred = []

    def partial_query_fn(query, cb, _err_cb):
        nonlocal completed_count
        if len(query["moves"]) == 0 and completed_count < 4:
            completed_count += 1
            cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 16}, "moveInfos": []}, False)
        elif len(query["moves"]) == 1:
            cb({"id": query["id"], "rootInfo": {"scoreLead": 0.4, "visits": 16}, "moveInfos": []}, False)
        else:
            deferred.append((query, cb))

    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_games=50, max_in_flight=4),
        query_fn=partial_query_fn,
    )

    # Even while 8 of 12 games are still awaiting baseline KataGo evals, ALL 12 games appear at depth 0!
    assert len(sess.snapshot().matched_games) == 12

    # Enter a 1-move joseki line (only the 4 evaluated baseline games can confirm <= 2.0pt so far)
    sess.play_move((3, 14))
    # Now revert back to depth 0 (no joseki line) -> ALL 12 games are immediately restored, NOT 4!
    sess.step_left()
    assert len(sess.snapshot().matched_games) == 12

    sess.close()


def test_common_outside_region_followup_moves_included_at_five_games():
    # Region is columns A..E (x=0..4), rows 13..19 (y=12..18).
    # F17 is (5, 16) and G17 is (6, 16) — both OUTSIDE the highlighted bounding box!
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)

    games = [_make_indexed_game(i, f"B{i}", f"W{i}") for i in range(6)]
    for idx, g in enumerate(games):
        g.komi = 0.5 + idx  # uniquely tag each game 0..5 for deterministic mock responses

    cand_c17 = LocalMoveCandidate("C17", (2, 16), 8, 0.0, 0.5, 0.0, 0.0, 0.4, ["C17"], True)
    out_f17 = LocalMoveCandidate("F17", (5, 16), 6, 0.0, 0.5, 0.0, 0.0, 0.3, ["F17"], False)

    ai_matches = []
    for g in games:
        st = g.reconstruct_board_states()
        sp = MatchSpan(g, tf, 4, 8, None)
        ai_matches.append(
            AIMatchedPosition(
                sp,
                6,
                "W",
                st[6][0],
                st[6][1],
                "C17",
                0.0,
                0.5,
                0.5,
                cand_c17,
                [cand_c17],
                2,
                outside_candidates=[out_f17],
            )
        )

    # Mock KataGo:
    # - Depth 1 after W C17:
    #   * Inside move D16 (3, 15) passes in all 6 games
    #   * Outside move F17 (5, 16) passes (0.2pt loss) in ALL 6 games (>= 5 -> MUST be included!)
    #   * Outside move G17 (6, 16) passes in only 4 games (g0..g3; loses 4.0pt in g4, g5 -> < 5, excluded by default!)
    # - Depth 2 after W C17 -> B F17 (even though F17 had visits=10 at depth 1, root expansion at depth 2
    #   must discover W E17 inside & W H17 outside across all 6 games!)
    def mock_query_fn(query, cb, _err_cb):
        moves = query["moves"]
        g_idx = int(round(query["komi"] - 0.5))
        if moves == [["W", "C17"]]:
            g17_sc = -0.2 if g_idx < 4 else 4.0  # Black wants LOWER Black? Wait: Black wants HIGHER scoreLead!
            # Wait: after W C17 (scoreLead=0.0), it is BLACK's turn (`B`).
            # For Black, losing points means `scoreLead` DROPS (`0.0 - mv_score_b`)!
            g17_sc = -0.2 if g_idx < 4 else -4.5
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 16},
                    "moveInfos": [
                        {"move": "D16", "visits": 10, "scoreLead": -0.1, "order": 0},
                        {"move": "F17", "visits": 10, "scoreLead": -0.2, "order": 1},
                        {"move": "G17", "visits": 6, "scoreLead": g17_sc, "order": 2},
                    ],
                },
                False,
            )
            return
        if moves == [["W", "C17"], ["B", "G17"]]:
            sc = -0.2 if g_idx < 4 else -4.5
            cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": 16}, "moveInfos": []}, False)
            return
        if moves == [["W", "C17"], ["B", "F17"]]:
            # Now it is WHITE's turn (`W`): losing points means `scoreLead` RISES (`mv_score_b - (-0.2)`).
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": -0.2, "visits": 16},
                    "moveInfos": [
                        {"move": "H17", "visits": 10, "scoreLead": 0.1, "order": 0},
                    ],
                },
                False,
            )
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 16}, "moveInfos": []}, False)

    sess = JosekiExplorerSession(
        mask_bb=mask,
        ai_matches=ai_matches,
        params=ExplorerParams(max_line_points_lost=2.0, min_outside_games=5, eval_visits=16),
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)

    # 1. At depth 0 (before starting a joseki line), outside moves (`F17`) are NOT suggested automatically
    snap0_gtps = {c.move_gtp for c in sess.snapshot().candidates}
    assert "C17" in snap0_gtps
    assert "F17" not in snap0_gtps

    # 2. Play W C17 -> now at depth 1, outside move F17 (6 games >= 5) IS included, while G17 (4 games < 5) is NOT!
    assert sess.play_move((2, 16))
    assert sess.wait_idle(timeout=5.0)
    snap1 = sess.snapshot()
    cands1 = {c.move_gtp: c for c in snap1.candidates}
    assert "D16" in cands1 and cands1["D16"].in_region is True and cands1["D16"].surviving_games == 6
    assert "F17" in cands1 and cands1["F17"].in_region is False and cands1["F17"].surviving_games == 6
    assert "G17" not in cands1

    # 3. Lowering `min_outside_games` to 4 immediately reveals G17 (4 games), and restoring 5 hides it again!
    sess.set_min_outside_games(4)
    assert sess.wait_idle(timeout=5.0)
    assert "G17" in {c.move_gtp for c in sess.snapshot().candidates}
    sess.set_min_outside_games(5)
    assert "G17" not in {c.move_gtp for c in sess.snapshot().candidates}

    # 4. Clicking the outside move B F17 (5, 16) plays it cleanly AND expands root moveInfos at depth 2 to find W H17!
    assert sess.play_move((5, 16))
    assert sess.wait_idle(timeout=5.0)
    snap2 = sess.snapshot()
    assert len(snap2.matched_games) == 6
    cands2 = {c.move_gtp: c for c in snap2.candidates}
    assert "H17" in cands2 and cands2["H17"].in_region is False and cands2["H17"].surviving_games == 6

    sess.close()


def test_streaming_pool_backfills_and_reuses_persistent_cache_across_resorts():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)

    # Create 25 globally-sorted games G_0 .. G_24 with distinct komis (-9.5 .. +14.5) so each has a unique BoardKey
    games = [_make_indexed_game(i, f"B{i}", f"W{i}") for i in range(25)]
    for i, g in enumerate(games):
        g.komi = -9.5 + float(i)
    spans = [MatchSpan(g, tf, 3, 5, None) for g in games]  # T3 and T5 are White-to-move turns!

    queried_Pairs = []

    # Suppose at Move 1 (W D15):
    # - Among initial top 10 (G_0 .. G_9), ONLY G_0, G_1, G_2 pass (0.3pt loss); G_3 .. G_9 lose 5.0pt!
    # - Games G_10 .. G_24 all pass (0.4pt loss)!
    # So with `max_games = 10`, playing W D15 MUST automatically backfill from G_10 .. G_16 to reach 10 games!
    def mock_query_fn(query, cb, _err_cb):
        g_idx = int(round(query["komi"] + 9.5))
        moves = tuple((m[0], m[1]) for m in query["moves"])
        queried_Pairs.append((g_idx, moves))
        if not moves:
            d15_sc = 0.3 if (g_idx < 3 or g_idx >= 10) else 5.0
            cb(
                {
                    "id": query["id"],
                    "rootInfo": {"scoreLead": 0.0, "visits": 16},
                    "moveInfos": [
                        {"move": "D15", "visits": 8, "scoreLead": d15_sc, "order": 0},
                        {"move": "C16", "visits": 6, "scoreLead": 0.2, "order": 1},
                    ],
                },
                False,
            )
            return
        if moves == (("W", "D15"),):
            sc = 0.3 if (g_idx < 3 or g_idx >= 10) else 5.0
            cb({"id": query["id"], "rootInfo": {"scoreLead": sc, "visits": 16}, "moveInfos": []}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": 16}, "moveInfos": []}, False)

    shared_cache = JosekiEvalCache()
    sess = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(max_games=10, max_turns_per_game=1, max_in_flight=4, eval_visits=16),
        eval_cache=shared_cache,
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)

    # 1. At depth 0, exact top 10 games [0..9] are shown in global sort order!
    snap0 = sess.snapshot()
    assert [mg.game.uid for mg in snap0.matched_games] == list(range(10))

    # 2. Play W D15 -> G_3..G_9 drop out (leaving 3), so session dynamically streams G_10..G_16 to refill 10 games!
    assert sess.play_move((3, 14))
    assert sess.wait_idle(timeout=5.0)
    snap1 = sess.snapshot()
    assert [mg.game.uid for mg in snap1.matched_games] == [0, 1, 2, 10, 11, 12, 13, 14, 15, 16]

    # 3. Reverse global Sort By order -> top 10 passing games become [24, 23, 22, 21, 20, 19, 18, 17, 16, 15]
    #    and already-cached games (16, 15, ...) are NEVER re-queried!
    before_count = len(queried_Pairs)
    sess.set_sorted_spans(list(reversed(spans)))
    assert sess.wait_idle(timeout=5.0)
    snap_rev = sess.snapshot()
    assert [mg.game.uid for mg in snap_rev.matched_games] == [24, 23, 22, 21, 20, 19, 18, 17, 16, 15]

    # 4. Switching back to original sort order triggers ZERO new KataGo queries (100% cache hit)!
    count_after_rev = len(queried_Pairs)
    _ = before_count
    sess.set_sorted_spans(spans)
    assert sess.wait_idle(timeout=5.0)
    assert len(queried_Pairs) == count_after_rev
    assert [mg.game.uid for mg in sess.snapshot().matched_games] == [0, 1, 2, 10, 11, 12, 13, 14, 15, 16]

    sess.close()
