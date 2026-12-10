import pytest

from katrain.joseki.dataset import IndexedGame, MatchSpan
from katrain.joseki.explorer import MatchedExplorerGame, ValidGameTurn
from katrain.joseki.sorting import (
    ENDGAME_PHASE_DIST,
    LOSS_ZERO_DIST,
    MIDGAME_PHASE_DIST,
    OPENING_PHASE_DIST,
    THICK_B_DIST,
    THICK_EVEN_DIST,
    THICK_W_DIST,
    JosekiSortConfig,
    loss_mass,
    phase_masses_at_turn,
    skill_distribution,
    sort_explorer_games,
)
from katrain.joseki.symmetry import RegionOp, SymmetryTransform, build_region_bb, coords_to_bb, transform_bb
from katrain.joseki.thickness import SmoothBubbleRayTracer


def _stub_game(uid: int, b_rank: int, w_rank: int, num_turns: int = 200) -> IndexedGame:
    return IndexedGame(
        uid=uid,
        db_path="",
        db_row_id=uid + 1,
        source_key=f"g{uid}",
        black_name=f"B{uid}",
        white_name=f"W{uid}",
        black_rank=b_rank,
        white_rank=w_rank,
        black_rank_str="",
        white_rank_str="",
        komi=6.5,
        rules="japanese",
        result="",
        date_str="",
        event="",
        handicap=0,
        num_turns=num_turns,
        init_b=0,
        init_w=0,
        ever_b=0,
        ever_w=0,
        turn_diffs=b"",
        moves_raw=b"",
    )


def test_bell_distributions_sum_to_one_and_peak_at_expected_targets():
    assert sum(OPENING_PHASE_DIST) == pytest.approx(1.0)
    assert sum(MIDGAME_PHASE_DIST) == pytest.approx(1.0)
    assert sum(ENDGAME_PHASE_DIST) == pytest.approx(1.0)

    # Opening half-bell peaks at turn 0 and strictly decreases
    o0, m0, e0 = phase_masses_at_turn(0, 200)
    o_mid, m_mid, e_mid = phase_masses_at_turn(100, 200)
    o_end, m_end, e_end = phase_masses_at_turn(200, 200)

    assert o0 > o_mid > o_end
    assert m_mid > m0 and m_mid > m_end
    assert e_end > e_mid > e0

    for ideal in (-24, -4, 5, 18):
        sdist = skill_distribution(ideal)
        assert sum(sdist.values()) == pytest.approx(1.0)
        assert max(sdist, key=lambda r: sdist[r]) == ideal


def test_default_and_custom_weighted_sorting():
    tf = SymmetryTransform(0, False)
    g_pro = _stub_game(1, 18, 18, num_turns=200)  # 9p
    g_dan = _stub_game(2, 4, 4, num_turns=200)  # 4d
    g_sdk = _stub_game(3, -4, -4, num_turns=200)  # 5k
    g_ddk = _stub_game(4, -14, -14, num_turns=200)  # 15k

    mg_pro = MatchedExplorerGame(g_pro, [ValidGameTurn(MatchSpan(g_pro, tf, 180, 190, None), 185, 0.2, 0)])
    mg_dan = MatchedExplorerGame(g_dan, [ValidGameTurn(MatchSpan(g_dan, tf, 95, 105, None), 100, 0.2, 1)])
    mg_sdk = MatchedExplorerGame(g_sdk, [ValidGameTurn(MatchSpan(g_sdk, tf, 10, 20, None), 12, 0.2, 2)])
    mg_ddk = MatchedExplorerGame(g_ddk, [ValidGameTurn(MatchSpan(g_ddk, tf, 15, 25, None), 18, 0.2, 3)])
    pool = [mg_ddk, mg_sdk, mg_dan, mg_pro]

    # 1. Default config (Skill @ 9p, weight 1.0; phase weights 0) -> 9p > 4d > 5k > 15k
    default_sorted = sort_explorer_games(pool, JosekiSortConfig())
    assert [m.game.uid for m in default_sorted] == [1, 2, 3, 4]

    # 2. Target ideal skill = 5k (-4) -> 5k first!
    sdk_sorted = sort_explorer_games(pool, JosekiSortConfig(skill_weight=1.0, ideal_rank=-4))
    assert sdk_sorted[0].game.uid == 3

    # 3. Pure Opening weight = 2.0, Midgame = 0.5, Skill = 0.0:
    #    mg_sdk (T12/200) & mg_ddk (T18/200) > mg_dan (T100/200, midgame) > mg_pro (T185/200, endgame)!
    phase_sorted = sort_explorer_games(
        pool,
        JosekiSortConfig(opening_weight=2.0, midgame_weight=0.5, endgame_weight=0.0, skill_weight=0.0),
    )
    assert [m.game.uid for m in phase_sorted] == [3, 4, 2, 1]

    # 4. Multi-turn game orders its internal `valid_turns` by phase preference when phase weights are set!
    mg_multi = MatchedExplorerGame(
        g_dan,
        [
            ValidGameTurn(MatchSpan(g_dan, tf, 10, 15, None), 12, 0.2, 10),
            ValidGameTurn(MatchSpan(g_dan, tf, 185, 195, None), 190, 0.2, 11),
        ],
    )
    end_sorted = sort_explorer_games([mg_multi], JosekiSortConfig(endgame_weight=1.0, skill_weight=0.0))
    assert [vt.turn for vt in end_sorted[0].valid_turns] == [190, 12]


def test_points_lost_and_smooth_bubble_ray_traced_thickness():
    assert sum(LOSS_ZERO_DIST) == pytest.approx(1.0)
    assert sum(THICK_B_DIST) == pytest.approx(1.0)
    assert sum(THICK_EVEN_DIST) == pytest.approx(1.0)
    assert sum(THICK_W_DIST) == pytest.approx(1.0)
    assert loss_mass(0.0) > loss_mass(0.8) > loss_mass(2.5)

    mask = build_region_bb([RegionOp((0, 4, 14, 18))])  # A15..E19
    tracer = SmoothBubbleRayTracer(mask)
    assert tracer.num_rays > 200

    # 1. Occlusion vs shooting through gaps!
    # Solid Black wall along column F (x=5, rows y=13..18) + bottom row 14 (x=0..5, y=13)
    solid_black_wall = coords_to_bb([(5, y) for y in range(13, 19)] + [(x, 13) for x in range(0, 6)])
    white_behind_wall = coords_to_bb([(7, 15), (7, 16), (7, 17)])

    b_solid, w_occluded = tracer.radiance_user_board(solid_black_wall, white_behind_wall)
    assert b_solid > 0.70
    assert w_occluded < 0.05  # White stones behind the solid Black wall are shadowed!

    # Punch a 2-stone gap in the Black wall at (5, 16) and (5, 15) -> rays shoot through the gap and hit White!
    gapped_black_wall = solid_black_wall & ~coords_to_bb([(5, 15), (5, 16)])
    _b_gap, w_through_gap = tracer.radiance_user_board(gapped_black_wall, white_behind_wall)
    assert w_through_gap > w_occluded + 0.05

    # 2. Exact 16-way (8 D4 x 2 color_swap) invariance between Game Space and User Space!
    user_b = coords_to_bb([(5, 17), (5, 15), (2, 12)])
    user_w = coords_to_bb([(7, 16), (3, 11)])
    expected_net = tracer.net_thickness_user_board(user_b, user_w)
    for d4_id in range(8):
        gb = transform_bb(user_b, d4_id)
        gw = transform_bb(user_w, d4_id)
        assert tracer.net_thickness_game_board(gb, gw, d4_id, False) == pytest.approx(expected_net, abs=1e-12)
        assert tracer.net_thickness_game_board(gw, gb, d4_id, True) == pytest.approx(expected_net, abs=1e-12)

    # 3. Sort games by Points Lost (`loss_weight`) and Surrounding Thickness (`B`, `even`, `W`)!
    tf = SymmetryTransform(0, False)
    g_bthick = _stub_game(10, 2, 2)
    g_bthick.init_b = solid_black_wall
    g_even = _stub_game(11, 2, 2)
    g_wthick = _stub_game(12, 2, 2)
    g_wthick.init_w = solid_black_wall

    mg_b = MatchedExplorerGame(g_bthick, [ValidGameTurn(MatchSpan(g_bthick, tf, 0, 0, None), 0, 0.5, 0)])
    mg_e = MatchedExplorerGame(g_even, [ValidGameTurn(MatchSpan(g_even, tf, 0, 0, None), 0, 0.5, 1)])
    mg_w = MatchedExplorerGame(g_wthick, [ValidGameTurn(MatchSpan(g_wthick, tf, 0, 0, None), 0, 0.5, 2)])
    pool = [mg_e, mg_w, mg_b]

    # Listed games are always ordered by lowest points lost first, whatever the Sort By weights are.
    mixed = [
        MatchedExplorerGame(mg.game, [ValidGameTurn(mg.valid_turns[0].span, 0, loss, i)])
        for i, (mg, loss) in enumerate(((mg_b, 1.6), (mg_e, 0.9), (mg_w, 0.1)))
    ]
    by_loss = sort_explorer_games(mixed, JosekiSortConfig(skill_weight=1.0), mask_bb=mask)
    assert [m.game.uid for m in by_loss] == [12, 11, 10]

    # Sort by Black Thickness -> 10 > 11 > 12
    by_b = sort_explorer_games(
        pool,
        JosekiSortConfig(skill_weight=0.0, thickness_weight=2.0, thickness_target="B"),
        mask_bb=mask,
    )
    assert [m.game.uid for m in by_b] == [10, 11, 12]

    # Sort by White Thickness -> 12 > 11 > 10
    by_w = sort_explorer_games(
        pool,
        JosekiSortConfig(skill_weight=0.0, thickness_weight=2.0, thickness_target="W"),
        mask_bb=mask,
    )
    assert [m.game.uid for m in by_w] == [12, 11, 10]

    # Sort by Even Thickness -> 11 first!
    by_even = sort_explorer_games(
        pool,
        JosekiSortConfig(skill_weight=0.0, thickness_weight=2.0, thickness_target="even"),
        mask_bb=mask,
    )
    assert by_even[0].game.uid == 11


def test_endgame_and_thickness_never_shadowed_by_default_pro_skill_or_early_resigns():
    tf = SymmetryTransform(0, False)
    g_pro_opening = _stub_game(1, 18, 18, num_turns=220)  # 9p at Turn 4 (opening!)
    g_early_resign = _stub_game(2, 18, 18, num_turns=24)  # 9p quick disconnect at Turn 23/24 (still opening!)
    g_dan_endgame = _stub_game(3, 3, 3, num_turns=210)  # 4d at Turn 198/210 (true endgame!)
    g_kyu_endgame = _stub_game(4, -5, -5, num_turns=200)  # 6k at Turn 192/200 (true endgame!)

    pool = [
        MatchedExplorerGame(g_pro_opening, [ValidGameTurn(MatchSpan(g_pro_opening, tf, 4, 4, None), 4, 0.1, 0)]),
        MatchedExplorerGame(g_early_resign, [ValidGameTurn(MatchSpan(g_early_resign, tf, 23, 23, None), 23, 0.1, 1)]),
        MatchedExplorerGame(g_dan_endgame, [ValidGameTurn(MatchSpan(g_dan_endgame, tf, 198, 198, None), 198, 0.1, 2)]),
        MatchedExplorerGame(g_kyu_endgame, [ValidGameTurn(MatchSpan(g_kyu_endgame, tf, 192, 192, None), 192, 0.1, 3)]),
    ]

    # With default Skill(9p)×1 STILL ON + Endgame×1, genuine endgame games (4d, 6k) beat 9p opening & 23/24 resign!
    sorted_end = sort_explorer_games(pool, JosekiSortConfig(endgame_weight=1.0, skill_weight=1.0, ideal_rank=18))
    assert [m.game.uid for m in sorted_end[:2]] == [3, 4]
    assert sorted_end[-1].game.uid == 1
