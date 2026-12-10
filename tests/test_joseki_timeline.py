"""The game timeline in the Joseki Tree: which turns are scanned and marked, and how the keys move."""

import sys
import time

from katrain.joseki.dataset import MatchSpan
from katrain.joseki.explorer import ExplorerParams, JosekiExplorerSession
from katrain.joseki.symmetry import RegionOp, SymmetryTransform, build_region_bb
from katrain.joseki.timeline import (
    NAV_HOLD_DELAY_SEC,
    NAV_KEYS,
    NAV_REPEAT_SEC,
    NavHold,
    nav_action,
    next_viable_turn,
    snap_to_joseki_turn,
    viable_turns,
)
from tests.test_joseki_explorer import _make_indexed_game

MASK = build_region_bb([RegionOp((0, 4, 12, 18))])
TF = SymmetryTransform(0, False)


def _query_fn(good_up_to_stones: int, log=None):
    """Fake engine: the local moves are fine while the board holds few stones, and lose 6.5 points later.

    In the test games one stone is added per turn, so the stone count stands in for the turn number.
    """

    def query_fn(query, cb, _err_cb):
        stones = len(query["initialStones"])
        moves = query["moves"]
        vis = int(query["maxVisits"])
        local = 0.3 if stones <= good_up_to_stones else 6.5
        if log is not None:
            log.append((stones, tuple(m[1] for m in moves)))
        if not moves:
            infos = [
                {"move": "C17", "visits": 5, "scoreLead": local, "order": 0},
                {"move": "D15", "visits": 4, "scoreLead": local + 0.2, "order": 1},
            ]
            cb({"id": query["id"], "rootInfo": {"scoreLead": 0.0, "visits": vis}, "moveInfos": infos}, False)
            return
        cb({"id": query["id"], "rootInfo": {"scoreLead": local, "visits": vis}, "moveInfos": []}, False)

    return query_fn


def _session(spans, query_fn, **params):
    return JosekiExplorerSession(
        mask_bb=MASK,
        pattern_spans=spans,
        params=ExplorerParams(max_line_points_lost=2.0, max_games=2, enable_depth1_prefetch=False, **params),
        first_player="W",
        query_fn=query_fn,
    )


def _wait_scanned(sess, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        sess.wait_idle(timeout=0.5, include_prefetch=True)
        status = sess.span_status()
        if status and "pending" not in status.values():
            return status
        time.sleep(0.02)
    raise AssertionError(f"timeline scan did not finish: {sess.span_status()}")


# --- engine side: scanning the selected game ---


def test_timeline_scans_every_eligible_turn_and_marks_where_the_line_works():
    game = _make_indexed_game(0, "TB", "TW")
    span = MatchSpan(game, TF, 3, 15, None)
    sess = _session([span], _query_fn(good_up_to_stones=9), max_turns_per_game=1)
    assert sess.wait_idle(timeout=5.0)

    # White moves first in the line and plays the odd turns of this game: those are the eligible ones,
    # far more than the single sampled position the game list is built from.
    turns = sess.set_span_focus(sess.spans_for_game(game.uid), focus_turn=3)
    assert turns == [3, 5, 7, 9, 11, 13, 15]
    assert set(sess.span_status()) == set(turns)

    status = _wait_scanned(sess)
    assert viable_turns(status) == [3, 5, 7, 9]
    assert sorted(t for t, v in status.items() if v == "fail") == [11, 13, 15]
    assert sess.span_for_scan_turn(7) is span
    assert sess.span_for_scan_turn(8) is None  # Black's turn: the line cannot start there
    sess.close()


def test_timeline_is_rechecked_for_the_new_line_after_a_move_is_played():
    game = _make_indexed_game(0, "TB", "TW")
    log = []
    sess = _session([MatchSpan(game, TF, 3, 15, None)], _query_fn(good_up_to_stones=9, log=log), max_turns_per_game=1)
    assert sess.wait_idle(timeout=5.0)
    sess.set_span_focus(sess.spans_for_game(game.uid), focus_turn=3)
    assert viable_turns(_wait_scanned(sess)) == [3, 5, 7, 9]

    del log[:]
    assert sess.play_move((2, 16))  # W C17
    assert sess.wait_idle(timeout=5.0)
    status = _wait_scanned(sess)
    # The whole stretch has a verdict for the longer line, not just the turn on screen...
    assert set(status) == {3, 5, 7, 9, 11, 13, 15}
    assert viable_turns(status) == [3, 5, 7, 9]
    assert sorted(t for t, v in status.items() if v == "fail") == [11, 13, 15]
    # ...and turns already ruled out at the starting position cost no further searches.
    assert not any(stones > 9 for stones, _moves in log)

    # Taking the move back shows the earlier verdicts again without waiting.
    assert sess.step_left()
    assert viable_turns(sess.span_status()) == [3, 5, 7, 9]
    sess.close()


def test_timeline_checks_the_turn_under_the_slider_first_then_spreads_out():
    game = _make_indexed_game(0, "TB", "TW")  # 30 turns, one new stone each
    log = []
    sess = _session([MatchSpan(game, TF, 3, 29, None)], _query_fn(99, log=log), max_turns_per_game=1, max_in_flight=1)
    assert sess.wait_idle(timeout=5.0)
    del log[:]
    turns = sess.set_span_focus(sess.spans_for_game(game.uid), focus_turn=15)
    assert turns == list(range(3, 30, 2))
    _wait_scanned(sess)
    order = [stones for stones, moves in log if not moves]  # starting-position searches, in the order sent
    assert order[0] == 15  # the turn being looked at
    # Next comes a spread over the whole stretch (its far end and points on both sides of the slider),
    # so highlighted stretches show up everywhere early instead of creeping along from one end.
    early = order[1:5]
    assert 29 in early and min(early) < 15 < max(early), order
    # Turn 3 was already evaluated for the game list, so it is not searched again.
    assert sorted(order) == [t for t in turns if t != 3]
    sess.close()


def test_timeline_evaluates_the_candidate_moves_at_the_turn_under_the_slider():
    game = _make_indexed_game(0, "TB", "TW")
    span = MatchSpan(game, TF, 3, 15, None)
    sess = _session([span], _query_fn(good_up_to_stones=99), max_turns_per_game=1)
    assert sess.wait_idle(timeout=5.0)
    coords = [c.coord for c in sess.snapshot().candidates if c.in_region]
    assert coords

    sess.set_span_focus(sess.spans_for_game(game.uid), focus_turn=9)  # never one of the sampled positions
    _wait_scanned(sess)
    assert sess.wait_idle(timeout=5.0, include_prefetch=True)
    details = sess.candidate_details_for_game_turn(span=span, turn=9, seq=[], candidate_coords=coords)
    assert all(details.get(c) is not None for c in coords), details
    sess.close()


def test_timeline_thins_very_long_stretches_and_clears_when_no_game_is_given():
    game = _make_indexed_game(0, "TB", "TW", n_moves=420)
    sess = _session([MatchSpan(game, TF, 3, 419, None)], _query_fn(99), max_turns_per_game=1)
    assert sess.wait_idle(timeout=5.0)
    turns = sess.set_span_focus(sess.spans_for_game(game.uid))
    assert len(turns) == sess.MAX_SPAN_SCAN_TURNS
    assert turns == sorted(set(turns)) and all(t % 2 == 1 for t in turns)

    assert sess.set_span_focus([]) == []
    assert sess.span_status() == {}
    sess.close()


def test_game_list_rows_no_longer_show_a_sampled_position_counter():
    games = [_make_indexed_game(i, f"KB{i}", f"KW{i}") for i in range(2)]
    sess = _session([MatchSpan(g, TF, 4, 16, None) for g in games], _query_fn(99), max_turns_per_game=4)
    assert sess.wait_idle(timeout=5.0)
    listed = sess.snapshot().matched_games
    assert listed and any(len(mg.valid_turns) > 1 for mg in listed)
    for mg in listed:
        for idx in range(len(mg.valid_turns)):
            line = mg.format_summary_line(idx)
            assert f"T{mg.valid_turns[idx].turn}  |" in line
            assert "/" not in line, line  # no "(1/4)"
    sess.close()


# --- slider and keys ---


def test_slider_snaps_to_joseki_turns_inside_the_stretch_only():
    eligible = [5, 7, 9, 11]
    # The other colour's turns inside the stretch snap to a neighbouring joseki turn (earlier one on a tie).
    assert [snap_to_joseki_turn(t, eligible) for t in range(4, 13)] == [5, 5, 5, 7, 7, 9, 9, 11, 11]
    # Outside the stretch every turn is shown as it is.
    assert [snap_to_joseki_turn(t, eligible) for t in (0, 3, 13, 40)] == [0, 3, 13, 40]
    assert snap_to_joseki_turn(8, []) == 8
    # A gap in the eligible turns (two separate stretches) is not bridged.
    assert snap_to_joseki_turn(20, [5, 7, 31, 33]) == 20


def test_a_and_d_step_through_viable_turns_and_wrap_around():
    status = {5: "ok", 7: "fail", 9: "ok", 11: "pending", 13: "ok"}
    oks = viable_turns(status)
    assert oks == [5, 9, 13]
    assert [next_viable_turn(oks, t, +1) for t in (5, 9, 13, 0, 8, 200)] == [9, 13, 5, 5, 9, 5]
    assert [next_viable_turn(oks, t, -1) for t in (13, 9, 5, 200, 8, 0)] == [9, 5, 13, 13, 5, 13]
    assert next_viable_turn([], 5, +1) is None  # nothing checked yet: the key does nothing
    assert next_viable_turn([7], 7, +1) == 7


def test_key_meanings_w_forward_s_back_a_previous_d_next():
    assert NAV_KEYS == ("w", "s", "a", "d")
    assert nav_action("w") == ("game", 1)
    assert nav_action("s") == ("game", -1)
    assert nav_action("w", shift=True) == ("game", 10)
    assert nav_action("s", shift=True) == ("game", -10)
    assert nav_action("a") == ("viable", -1)
    assert nav_action("d") == ("viable", 1)
    assert nav_action("left") is None and nav_action("space") is None


def test_held_key_steps_once_then_repeats_until_released():
    assert 0 < NAV_REPEAT_SEC < NAV_HOLD_DELAY_SEC == 0.25
    hold = NavHold()
    assert hold.key_down("d", 10.0) is True  # the press itself: one step
    # The keyboard's own repeated key-down events are not extra steps.
    assert [hold.key_down("d", 10.0 + 0.03 * i) for i in range(1, 6)] == [False] * 5
    assert hold.should_repeat(10.3)
    assert hold.key_up("w") is False and hold.should_repeat(10.31)  # another key's release changes nothing
    assert hold.key_up("d") is True
    assert not hold.should_repeat(10.32)
    assert hold.key_down("d", 11.0) is True  # pressing again is a new step


def test_changing_key_while_holding_switches_to_the_new_key():
    hold = NavHold()
    assert hold.key_down("w", 1.0) is True
    assert hold.key_down("s", 1.2) is True
    assert hold.key == "s"
    assert hold.key_up("w") is False and hold.key == "s"


def test_missed_key_up_stops_repeating_once_key_events_stop_arriving():
    hold = NavHold()
    hold.key_down("s", 0.0)
    hold.key_down("s", 0.4)  # last sign of life from the keyboard
    assert hold.should_repeat(1.0)  # early on, repeating continues regardless
    assert not hold.should_repeat(2.0)  # held "for" 2 s with no key events for 1.6 s: the key-up was missed
    assert hold.key is None
    # A key that really is held keeps repeating for as long as its events keep coming.
    hold.key_down("s", 5.0)
    for i in range(1, 200):
        hold.key_down("s", 5.0 + 0.03 * i)
        assert hold.should_repeat(5.0 + 0.03 * i)


def test_timeline_rules_do_not_need_the_gui():
    src = open(sys.modules["katrain.joseki.timeline"].__file__).read()
    assert "kivy" not in src
