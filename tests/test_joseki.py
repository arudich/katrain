from pathlib import Path

from pysgf import Move

from katrain.core.base_katrain import KaTrainBase
from katrain.core.game import Game, KaTrainSGF
from katrain.core.lang import i18n
from katrain.joseki.dataset import (
    JosekiDatasetCollection,
    import_sgf_source_to_db,
    parse_sgf_mainline_fast,
    write_records_to_sqlite,
)
from katrain.joseki.ranks import (
    RANK_PRESETS,
    RankFilter,
    format_rank_val,
    ogs_ranking_to_rank_val,
    parse_flexible_rank_input,
    parse_rank_string,
)
from katrain.joseki.symmetry import (
    ALL_SYMMETRIES,
    QUADRANT_BOTTOM_LEFT,
    QUADRANT_TOP_RIGHT,
    RegionOp,
    SymmetryTransform,
    bb_to_coords,
    build_region_bb,
    compile_pattern_queries,
    compute_mask_boundary_segments,
    coords_to_bb,
    detect_primary_quadrant,
    transform_bb,
)


class _DummyEngine:
    def request_analysis(self, *args, **kwargs):
        pass


def test_deep_joseki_i18n_strings():
    i18n.switch_lang("en")
    assert i18n._("menu:deepjoseki") == "Deep Joseki Teacher"
    assert i18n._("deepjoseki:back") == "Back to Game"


def test_hamburger_menu_places_deep_joseki_between_load_and_timer():
    gui_kv = (Path(__file__).resolve().parents[1] / "katrain" / "gui.kv").read_text(encoding="utf-8")
    load_idx = gui_kv.index("i18n._('menu:load')")
    joseki_idx = gui_kv.index("i18n._('menu:deepjoseki')")
    timer_idx = gui_kv.index("i18n._('menu:clocksettings')")
    assert load_idx < joseki_idx < timer_idx
    assert "DeepJosekiScreen:" in gui_kv
    assert "name: 'deep_joseki'" in gui_kv
    assert "i18n._('btn:Joseki')" in gui_kv


def test_deep_joseki_view_kv_references_expected_host_hooks():
    view_src = (Path(__file__).resolve().parents[1] / "katrain" / "joseki" / "view.py").read_text(encoding="utf-8")
    assert "class DeepJosekiScreen(Screen):" in view_src
    assert "self.katrain.nav_drawer.set_state" in view_src
    assert "self.katrain.close_deep_joseki_view(" in view_src


def test_multi_rectangle_union_subtract_and_boundary():
    # Build an L-shape in the top-right quadrant:
    # 4x4 corner [15..18, 15..18] (16 pts) union extension [12..14, 16..17] (6 pts) = 22 pts,
    # then subtract 1 corner point (18, 18) -> 21 pts.
    ops = [
        RegionOp((15, 18, 15, 18), subtract=False),
        RegionOp((12, 14, 16, 17), subtract=False),
        RegionOp((18, 18, 18, 18), subtract=True),
    ]
    mask = build_region_bb(ops)
    assert mask.bit_count() == 21
    assert (18, 18) not in bb_to_coords(mask)
    assert (12, 16) in bb_to_coords(mask)
    assert detect_primary_quadrant(mask) == QUADRANT_TOP_RIGHT

    bl_mask = build_region_bb([RegionOp((0, 5, 0, 5), subtract=False)])
    assert detect_primary_quadrant(bl_mask) == QUADRANT_BOTTOM_LEFT

    # A 2x1 horizontal domino has perimeter 6 unit segments (internal shared edge is suppressed)
    domino = build_region_bb([RegionOp((0, 0, 0, 0)), RegionOp((1, 1, 0, 0))])
    segs = compute_mask_boundary_segments(domino)
    assert len(segs) == 6


def test_all_16_symmetries_invert_cleanly():
    # Asymmetric pattern in top-right
    user_b = coords_to_bb([(15, 15), (16, 13)])  # Q16, R14
    user_w = coords_to_bb([(13, 16)])  # O17
    mask = build_region_bb([RegionOp((12, 18, 12, 18))])

    queries = compile_pattern_queries(mask, user_b, user_w, include_color_swap=True)
    # Asymmetric pattern produces all 16 distinct D4 x Z2 queries
    assert len(queries) == 16

    for sym in ALL_SYMMETRIES:
        # Construct a game board by applying forward `sym` to user's stones + an extra outside stone
        extra_user_b = coords_to_bb([(2, 9)])
        full_user_b = user_b | extra_user_b
        full_user_w = user_w
        game_b = transform_bb(full_user_w if sym.color_swap else full_user_b, sym.d4_id)
        game_w = transform_bb(full_user_b if sym.color_swap else full_user_w, sym.d4_id)

        mapped_b, mapped_w = sym.map_game_bitboards_to_user(game_b, game_w)
        assert mapped_b == full_user_b
        assert mapped_w == full_user_w

    # Symmetric single 4-4 stone in symmetric 6x6 corner box deduplicates diagonal reflection
    sym_mask = build_region_bb([RegionOp((13, 18, 13, 18))])
    sym_b = coords_to_bb([(15, 15)])
    dedup_queries = compile_pattern_queries(sym_mask, sym_b, 0, include_color_swap=True)
    assert len(dedup_queries) == 8  # 4 corners x 2 colors


def test_rank_parsing_and_filtering():
    assert parse_rank_string("25k") == -24
    assert parse_rank_string("10k?") == -9
    assert parse_rank_string("1k") == 0
    assert parse_rank_string("1d") == 1
    assert parse_rank_string("6d") == 6
    assert parse_rank_string("9p, Judan") == 18
    assert parse_rank_string("Meijin") == 18
    assert parse_rank_string("5d", default_pro=True) == 14
    assert parse_rank_string("?") is None

    assert format_rank_val(-14) == "15k"
    assert format_rank_val(0) == "1k"
    assert format_rank_val(4) == "4d"
    assert format_rank_val(18) == "9p"
    assert ogs_ranking_to_rank_val(20.0) == -9  # 10k
    assert ogs_ranking_to_rank_val(30.0) == 1  # 1d

    sdk_lo, sdk_hi = RANK_PRESETS["sdk"]
    rf_either = RankFilter(min_rank=sdk_lo, max_rank=sdk_hi, require_both_players=False, include_unranked=False)
    rf_both = RankFilter(min_rank=sdk_lo, max_rank=sdk_hi, require_both_players=True, include_unranked=False)

    assert rf_either.matches(-4, 2)  # 5k vs 2d -> 5k is SDK
    assert not rf_both.matches(-4, 2)  # 2d is outside SDK
    assert rf_both.matches(-7, 0)  # 8k vs 1k -> both SDK
    assert not rf_either.matches(None, None)

    assert parse_flexible_rank_input("25K", "dan") == (25, "kyu", -24)
    assert parse_flexible_rank_input("18 kyu", "pro") == (18, "kyu", -17)
    assert parse_flexible_rank_input("99k", "kyu") == (30, "kyu", -29)
    assert parse_flexible_rank_input("0k", "kyu") == (1, "kyu", 0)
    assert parse_flexible_rank_input("4d", "kyu") == (4, "dan", 4)
    assert parse_flexible_rank_input("15 dan", "kyu") == (9, "dan", 9)
    assert parse_flexible_rank_input("9P", "kyu") == (9, "pro", 18)
    assert parse_flexible_rank_input("3 professional", "kyu") == (3, "pro", 12)
    assert parse_flexible_rank_input("7", "dan") == (7, "dan", 7)


def test_fast_sgf_reconstruct_matches_katrain_game_board():
    data_dir = Path(__file__).resolve().parent / "data"
    kt_base = KaTrainBase(force_package_config=True)
    engine = _DummyEngine()

    checked = 0
    for sgf_name in ("LS vs AG - G4 - English.sgf", "ogs.sgf", "panda1.sgf"):
        sgf_path = data_dir / sgf_name
        raw = sgf_path.read_bytes()
        rec = parse_sgf_mainline_fast(raw, source_key=sgf_name, min_moves=5)
        assert rec is not None

        idx_game_col = JosekiDatasetCollection(datasets_dir=Path("/nonexistent"))
        # Verify reconstructed states turn-by-turn against KaTrain's Game
        tree = KaTrainSGF.parse_file(str(sgf_path))
        kt_game = Game(kt_base, engine, move_tree=tree, analyze_fast=False)

        # Walk main branch in KaTrain Game and compare stones at every node
        from katrain.joseki.dataset import IndexedGame

        ig = IndexedGame(
            uid=0,
            db_path="",
            db_row_id=1,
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
        _ = idx_game_col
        fast_states = ig.reconstruct_board_states()

        turn = 0
        while True:
            kt_b = coords_to_bb(s.coords for s in kt_game.stones if s.player == "B")
            kt_w = coords_to_bb(s.coords for s in kt_game.stones if s.player == "W")
            assert fast_states[turn] == (kt_b, kt_w), f"Mismatch in {sgf_name} at turn {turn}"
            if not kt_game.current_node.children:
                break
            kt_game.redo(1)
            cn = kt_game.current_node
            if cn.moves or cn.placements or cn.clear_placements:
                turn += 1
        assert turn == rec.num_turns
        checked += 1

    assert checked == 3


def _make_sgf(br: str, wr: str, gtp_moves: list[tuple[str, str]]) -> bytes:
    parts = [f"(;FF[4]GM[1]SZ[19]PB[BlackP]PW[WhiteP]BR[{br}]WR[{wr}]KM[6.5]"]
    for col, gtp in gtp_moves:
        mv = Move.from_gtp(gtp, player=col)
        parts.append(f";{col}[{mv.sgf((19, 19))}]")
    parts.append(")")
    return "".join(parts).encode("utf-8")


def test_symmetry_color_swap_span_search_and_mapping_back(tmp_path: Path):
    # User sets up a pattern in Top-Right:
    # Black at Q16 (15, 15), White knight's approach at O17 (13, 16)
    # inside an L-shaped composite mask: [13..18, 14..18] union [15..18, 12..13]
    mask_bb = build_region_bb(
        [
            RegionOp((13, 18, 14, 18)),
            RegionOp((15, 18, 12, 13)),
        ]
    )
    user_b = coords_to_bb([(15, 15)])  # Q16
    user_w = coords_to_bb([(13, 16)])  # O17

    # Game 1 (SDK: 6k vs 5k): Plays the exact pattern ROTATED 180 deg AND COLOR-SWAPPED
    # in Bottom-Left!
    # Under rot180 (d4_id=2) + color_swap=True:
    #   User B Q16 (15, 15) -> Game W (3, 3) = D4
    #   User W O17 (13, 16) -> Game B (5, 2) = F3
    # Move 1: B Q4, Move 2: W D4, Move 3: B F3 (pattern now matches at Turn 3!),
    # Move 4..9: tenuki elsewhere (pattern STILL matches through Turn 9!),
    # Move 10: W C6 (2, 5) -> maps via rot180 to (16, 13) = R14, which IS inside our L-extension [15..18, 12..13]!
    # So Game 1 must match on span [3, 9], with next_local_move = ('B', (16, 13)) [since Game W -> User B]!
    g1_moves = [
        ("B", "Q4"),  # T1
        ("W", "D4"),  # T2
        ("B", "F3"),  # T3 -> match starts!
        ("W", "D16"),  # T4
        ("B", "Q16"),  # T5 (that's Top-Right in Game 1, not Bottom-Left)
        ("W", "C14"),  # T6
        ("B", "R6"),  # T7
        ("W", "K10"),  # T8
        ("B", "D10"),  # T9 -> match still active!
        ("W", "C6"),  # T10 -> enters L-extension in Bottom-Left, ending span at T9!
        ("B", "C5"),  # T11
    ]
    rec1 = parse_sgf_mainline_fast(_make_sgf("6k", "5k", g1_moves), source_key="g1_sdk", min_moves=5)
    assert rec1 is not None

    # Game 2 (Pro: 9p vs 9p): Plays in Top-Left with flip_x (d4_id=4), same colors:
    #   User B (15, 15) -> Game B (3, 15) = D16
    #   User W (13, 16) -> Game W (5, 16) = F17
    g2_moves = [
        ("B", "D16"),  # T1
        ("W", "F17"),  # T2 -> match starts at T2!
        ("B", "Q4"),  # T3
        ("W", "D4"),  # T4
        ("B", "Q16"),  # T5
        ("W", "O17"),  # T6 -> ALSO creates a 2nd match in Top-Right (identity) starting at T6..T10!
        ("B", "K10"),  # T7
        ("W", "K4"),  # T8
        ("B", "K16"),  # T9
        ("W", "C14"),  # T10 -> (2, 13) maps via flip_x to (16, 13) inside L-mask -> ends Top-Left span at T9!
    ]
    rec2 = parse_sgf_mainline_fast(_make_sgf("9p", "9p", g2_moves), source_key="g2_pro", min_moves=5)
    assert rec2 is not None

    db_path = tmp_path / "test_pack.db"
    assert write_records_to_sqlite(db_path, [rec1, rec2], pack_label="Test") == 2

    col = JosekiDatasetCollection(datasets_dir=tmp_path)
    assert col.reload_all() == 2

    # 1. Filter for SDK only -> must return ONLY Game 1's span [3, 9]!
    sdk_filter = RankFilter(*RANK_PRESETS["sdk"], require_both_players=True, include_unranked=False)
    spans_sdk, stats_sdk = col.search_pattern(mask_bb, user_b, user_w, rank_filter=sdk_filter)
    assert stats_sdk.matched_games == 1
    assert len(spans_sdk) == 1
    sp1 = spans_sdk[0]
    assert sp1.start_turn == 3
    assert sp1.end_turn == 9
    assert sp1.transform == SymmetryTransform(d4_id=2, color_swap=True)
    assert sp1.next_local_move == ("B", (16, 13))

    # Verify mapped preview puts stones in USER'S Top-Right corner with USER'S colors across [3..9]!
    preview = col.build_mapped_preview(sp1)
    for t in range(3, 10):
        mb, mw = preview.board_states_user[t]
        assert (mb & mask_bb) == user_b
        assert (mw & mask_bb) == user_w

    # Verify exported mapped SGF parses cleanly in KaTrainSGF
    mapped_sgf = preview.to_sgf_string()
    parsed_tree = KaTrainSGF.parse_sgf(mapped_sgf)
    assert len(parsed_tree.nodes_in_tree) - 1 == len(g1_moves)

    # 2. All ranks -> finds Game 1 (1 span) + Game 2 (2 spans: Top-Left [2,9] and Top-Right [6,10]) = 3 spans!
    spans_all, stats_all = col.search_pattern(mask_bb, user_b, user_w, rank_filter=RankFilter())
    assert stats_all.matched_games == 2
    assert len(spans_all) == 3

    # Also test directory import helper
    sgf_dir = tmp_path / "raw_sgfs"
    sgf_dir.mkdir()
    (sgf_dir / "one.sgf").write_bytes(_make_sgf("12k", "11k", g1_moves))
    parsed_cnt, ins_cnt = import_sgf_source_to_db(sgf_dir, tmp_path / "imported.db")
    assert (parsed_cnt, ins_cnt) == (1, 1)


def test_handicap_excluded_by_default_and_human_games_sorted_before_bots(tmp_path: Path):
    # Free-handicap / setup game (AB[...] at root without HA tag, like KGS free handicap)
    handicap_sgf = (
        b"(;FF[4]GM[1]SZ[19]PB[shikata]PW[HiraBot41]BR[1d]WR[5d]AB[dd][cf][cp][pp];W[pd];B[qf];W[nc];B[rd];W[qc];B[rc])"
    )
    bot_even_sgf = b"(;FF[4]GM[1]SZ[19]PB[shikata]PW[HiraBot41]BR[1d]WR[5d];B[dd];W[pp];B[cf];W[dp];B[pd];W[qf])"
    human_even_sgf = b"(;FF[4]GM[1]SZ[19]PB[Alice]PW[Bob]BR[2d]WR[2d];B[dd];W[pp];B[cf];W[dp];B[pd];W[qf])"

    recs = [
        parse_sgf_mainline_fast(handicap_sgf, source_key="hcap", min_moves=5),
        parse_sgf_mainline_fast(bot_even_sgf, source_key="bot_even", min_moves=5),
        parse_sgf_mainline_fast(human_even_sgf, source_key="human_even", min_moves=5),
    ]
    assert all(r is not None for r in recs)
    write_records_to_sqlite(tmp_path / "hb.db", recs)  # type: ignore[arg-type]

    col = JosekiDatasetCollection(datasets_dir=tmp_path)
    assert col.reload_all() == 3

    # Pattern: Black at D16 (3, 15) and C14 (2, 13) inside Top-Left box [0..5, 12..18]
    mask = build_region_bb([RegionOp((0, 5, 12, 18))])
    pat_b = coords_to_bb([(3, 15), (2, 13)])

    # Default search (`exclude_handicap=True`) drops the AB[...] setup game AND puts Alice vs Bob BEFORE HiraBot41!
    spans_default, _ = col.search_pattern(mask, pat_b, 0)
    assert len(spans_default) == 2
    assert spans_default[0].game.source_key == "human_even"
    assert spans_default[1].game.source_key == "bot_even"

    # Opt-in `exclude_handicap=False` includes the handicap game too
    spans_with_hcap, _ = col.search_pattern(mask, pat_b, 0, exclude_handicap=False)
    assert len(spans_with_hcap) == 3
