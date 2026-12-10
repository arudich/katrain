"""Tests for continuous Joseki Save States (`.jstate`) and configurable multi-depth BFS precompute."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from katrain.joseki.dataset import (
    JosekiDatasetCollection,
    MatchSpan,
    parse_sgf_mainline_fast,
    write_records_to_sqlite,
)
from katrain.joseki.explorer import (
    ExplorerParams,
    JosekiEvalCache,
    JosekiExplorerSession,
    NodeEvalCacheEntry,
    SeqKey,
    make_board_key,
)
from katrain.joseki.ranks import RankFilter
from katrain.joseki.save_state import (
    JosekiSaveStore,
    PatternSpec,
    SaveFormatError,
    decode_eval_entry,
    encode_eval_entry,
    list_save_states,
)
from katrain.joseki.sorting import JosekiSortConfig, sort_pattern_spans
from katrain.joseki.symmetry import BIT, BOARD_SIZE, NUM_POINTS, RegionOp, SymmetryTransform, build_region_bb


def _make_sample_sgf(pb: str, pw: str, br: str, wr: str, third_move: bytes = b"pq") -> bytes:
    # D17 corresponds to SGF [dc] (x=3, y=2 from top -> y_board=16)
    body = b";B[dc];W[pp];B[" + third_move + b"];W[dp]" + b";B[jj];W[kk]" * 16
    return f"(;FF[4]GM[1]SZ[19]KM[6.5]PB[{pb}]PW[{pw}]BR[{br}]WR[{wr}]".encode("utf-8") + body + b")"


def test_compact_eval_codec_preserves_sparse_policy_captures_and_pvs():
    base_b = BIT[16 * BOARD_SIZE + 3]
    base_w = BIT[3 * BOARD_SIZE + 15]
    bkey = make_board_key(base_b, base_w, "W", 6.5, "japanese")
    seq: SeqKey = (("W", (2, 15)), ("B", (3, 14)))

    pol = [0.0001] * NUM_POINTS
    pol[(BOARD_SIZE - 1 - 15) * BOARD_SIZE + 2] = 0.42
    pol[(BOARD_SIZE - 1 - 14) * BOARD_SIZE + 3] = 0.18

    # 1. Captureless board (0 bitboard bytes stored, reconstructed exactly!)
    plain_b = base_b | BIT[14 * BOARD_SIZE + 3]
    plain_w = base_w | BIT[15 * BOARD_SIZE + 2]
    ent = NodeEvalCacheEntry(
        score_lead_black=-0.35,
        cumulative_loss=0.45,
        board_b=plain_b,
        board_w=plain_w,
        child_move_scores={(2, 14): -0.4, (4, 16): -0.8},
        mcts_coords=((2, 14), (4, 16)),
        best_pv=((2, 14), (4, 16), (2, 13)),
        child_pvs={(2, 14): ((2, 14), (4, 16))},
        policy_arr=tuple(pol),
        has_root_moves=True,
        visits_run=24,
    )
    blob = encode_eval_entry(bkey, seq, ent)
    assert len(blob) < 260  # >10x smaller than raw 361-float policy alone!
    dec = decode_eval_entry(bkey, seq, blob)
    assert abs(dec.score_lead_black - (-0.35)) < 1e-5
    assert abs(dec.cumulative_loss - 0.45) < 1e-5
    assert dec.board_b == plain_b and dec.board_w == plain_w
    assert dec.has_root_moves is True and dec.visits_run == 24
    assert dec.mcts_coords == ((2, 14), (4, 16))
    assert dec.best_pv == ((2, 14), (4, 16), (2, 13))
    assert dec.child_pvs[(2, 14)] == ((2, 14), (4, 16))
    assert dec.policy_arr is not None
    assert abs(dec.policy_arr[(BOARD_SIZE - 1 - 15) * BOARD_SIZE + 2] - 0.42) < 1e-5

    # 2. Board with captures (bitboards stored explicitly and restored 100% intact)
    cap_ent = NodeEvalCacheEntry(
        score_lead_black=1.25,
        cumulative_loss=0.0,
        board_b=plain_b,
        board_w=0,  # white stone captured!
        has_root_moves=False,
        visits_run=10,
    )
    cap_dec = decode_eval_entry(bkey, seq, encode_eval_entry(bkey, seq, cap_ent))
    assert cap_dec.board_b == plain_b and cap_dec.board_w == 0


def test_save_state_umbrella_across_sort_orders_missing_packs_and_new_downloads(tmp_path: Path):
    ds_dir = tmp_path / "datasets"
    saves_dir = tmp_path / "saves"
    ds_dir.mkdir()
    saves_dir.mkdir()

    rec1 = parse_sgf_mainline_fast(_make_sample_sgf("ProA", "ProB", "9p", "9p", b"pq"), source_key="pack1:g1")
    rec2 = parse_sgf_mainline_fast(_make_sample_sgf("DanA", "DanB", "3d", "3d", b"qo"), source_key="pack1:g2")
    assert rec1 is not None and rec2 is not None
    write_records_to_sqlite(ds_dir / "pack_one.db", [rec1, rec2], pack_label="Pack One")

    ds = JosekiDatasetCollection(datasets_dir=ds_dir)
    assert ds.reload_all() == 2

    reg_op = RegionOp((0, 4, 14, 18), False)
    mask_bb = build_region_bb([reg_op])
    ub = BIT[16 * BOARD_SIZE + 3]  # B D17
    pat = PatternSpec(user_black_bb=ub, user_white_bb=0, mask_bb=mask_bb, region_ops=(reg_op,))

    eval_cache = JosekiEvalCache()
    store = JosekiSaveStore.create_new(
        pattern=pat, title="D17 Corner Study", saves_dir=saves_dir, flush_interval_sec=0.15
    )
    store.attach_eval_cache(eval_cache)

    # 1. Initial scan & compute under Sort Order A (Skill 9p, max_games=1) -> evaluates Pro game
    spans_a, _stats_a = ds.search_pattern(mask_bb=mask_bb, user_black_bb=ub, user_white_bb=0, rank_filter=RankFilter())
    assert len(spans_a) >= 2

    queries_sent = {"count": 0}

    def mock_query_fn(query, cb, _err_cb):
        queries_sent["count"] += 1
        vis = int(query["maxVisits"])
        cb(
            {
                "id": query["id"],
                "rootInfo": {"scoreLead": 0.1, "visits": vis},
                "moveInfos": [{"move": "C16", "visits": 5, "scoreLead": 0.15, "order": 0, "pv": ["C16", "D15"]}],
            },
            False,
        )

    sort_pro = JosekiSortConfig(skill_weight=1.0, ideal_rank=9)
    sess = JosekiExplorerSession(
        mask_bb=mask_bb,
        pattern_spans=sort_pattern_spans(spans_a, sort_pro, mask_bb=mask_bb),
        params=ExplorerParams(max_games=1, bfs_depth=0, enable_depth1_prefetch=False, max_turns_per_game=1),
        sort_config=sort_pro,
        eval_cache=eval_cache,
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess.wait_idle(timeout=5.0)
    assert queries_sent["count"] > 0

    # 2. Change Sort Order to B (Skill 3d) WITHOUT changing filter pattern -> saves under SAME umbrella!
    sort_dan = JosekiSortConfig(skill_weight=1.0, ideal_rank=2)
    sess.set_sorted_spans(sort_pattern_spans(spans_a, sort_dan, mask_bb=mask_bb), sort_config=sort_dan)
    assert sess.wait_idle(timeout=5.0)
    store.update_ui_settings({"sort_ideal_text": "3", "sort_ideal_tier": "dan", "bfs_depth_text": "2"})
    sess.close()
    store.close()  # flushes everything to `.jstate`

    # 3. Pattern matches are recomputed (not stored); 0 KataGo queries are needed when reopening `.jstate`!
    cache_restored = JosekiEvalCache()
    store2 = JosekiSaveStore.open_existing(store.path)
    loaded_n, _ = store2.attach_eval_cache(cache_restored)
    assert loaded_n > 0
    assert store2.ui_settings["bfs_depth_text"] == "2"

    spans_restored, _st2 = ds.search_pattern(
        mask_bb=mask_bb, user_black_bb=ub, user_white_bb=0, rank_filter=RankFilter()
    )
    assert {sp.game.stable_id for sp in spans_restored} == {"pack1:g1", "pack1:g2"}

    # The save holds only evaluations: one row per starting board, no per-game scan bookkeeping.
    import sqlite3

    conn = sqlite3.connect(str(store.path))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    n_boards = conn.execute("SELECT COUNT(*) FROM boards").fetchone()[0]
    n_board_refs = conn.execute("SELECT COUNT(DISTINCT board_id) FROM eval_nodes").fetchone()[0]
    conn.close()
    assert tables == {"meta", "boards", "eval_nodes", "extended_pvs"}
    assert n_boards == n_board_refs == len({k[0] for k in cache_restored.export_snapshot()[0]})

    queries_sent["count"] = 0
    sess2 = JosekiExplorerSession(
        mask_bb=mask_bb,
        pattern_spans=sort_pattern_spans(spans_restored, sort_pro, mask_bb=mask_bb),
        params=ExplorerParams(max_games=2, bfs_depth=0, enable_depth1_prefetch=False, max_turns_per_game=1),
        sort_config=sort_pro,
        eval_cache=cache_restored,
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess2.wait_idle(timeout=5.0)
    assert queries_sent["count"] == 0  # 100% restored from `.jstate` with ZERO KataGo queries!
    assert len(sess2.snapshot().matched_games) == 2
    sess2.close()

    # 4. Simulate downloading a NEW pack (`pack_two.db` with a 9p game):
    #    - The rescan simply picks the new game up alongside the saved ones.
    #    - Before KataGo responds on the new game, already-saved `pack1` games appear on Frame 1!
    rec3 = parse_sgf_mainline_fast(_make_sample_sgf("NewPro1", "NewPro2", "9p", "9p", b"np"), source_key="pack2:g3")
    assert rec3 is not None
    write_records_to_sqlite(ds_dir / "pack_two.db", [rec3], pack_label="Pack Two")
    assert ds.reload_all() == 3

    spans_plus, _st3 = ds.search_pattern(mask_bb=mask_bb, user_black_bb=ub, user_white_bb=0, rank_filter=RankFilter())
    assert len({sp.game.stable_id for sp in spans_plus}) == 3

    # Hold KataGo responses pending so we inspect Frame-1 state: saved games load first!
    held_callbacks = []

    def slow_query_fn(query, cb, _err_cb):
        held_callbacks.append((query, cb))

    sess3 = JosekiExplorerSession(
        mask_bb=mask_bb,
        pattern_spans=sort_pattern_spans(spans_plus, sort_pro, mask_bb=mask_bb),
        params=ExplorerParams(
            max_games=2, max_in_flight=1, bfs_depth=0, enable_depth1_prefetch=False, max_turns_per_game=1
        ),
        sort_config=sort_pro,
        eval_cache=cache_restored,
        first_player="W",
        query_fn=slow_query_fn,
    )
    snap_frame1 = sess3.snapshot()
    # Both saved games (`pack1:g1`, `pack1:g2`) are ALREADY displayed on Frame 1 before `pack2:g3` finishes!
    assert {mg.game.stable_id for mg in snap_frame1.matched_games} >= {"pack1:g1", "pack1:g2"}
    sess3.close()

    # 5. Missing/disabled dataset pack: its games drop out of the rescan, but their evaluations stay saved
    #    and come straight back (0 KataGo queries) once the pack is enabled again.
    ds.set_pack_enabled("pack_one", False)
    spans_miss, _stm = ds.search_pattern(mask_bb=mask_bb, user_black_bb=ub, user_white_bb=0, rank_filter=RankFilter())
    assert {sp.game.stable_id for sp in spans_miss} == {"pack2:g3"}
    store2.close()

    ds.set_pack_enabled("pack_one", True)
    cache_again = JosekiEvalCache()
    store3 = JosekiSaveStore.open_existing(store.path)
    store3.attach_eval_cache(cache_again)
    spans_back, _stb = ds.search_pattern(mask_bb=mask_bb, user_black_bb=ub, user_white_bb=0, rank_filter=RankFilter())
    pack1_spans = [sp for sp in spans_back if sp.game.stable_id.startswith("pack1:")]
    queries_sent["count"] = 0
    sess4 = JosekiExplorerSession(
        mask_bb=mask_bb,
        pattern_spans=sort_pattern_spans(pack1_spans, sort_pro, mask_bb=mask_bb),
        params=ExplorerParams(max_games=2, bfs_depth=0, enable_depth1_prefetch=False, max_turns_per_game=1),
        sort_config=sort_pro,
        eval_cache=cache_again,
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess4.wait_idle(timeout=5.0)
    assert queries_sent["count"] == 0
    assert len(sess4.snapshot().matched_games) == 2
    sess4.close()
    store3.close()

    # A save written by another format version is rejected cleanly instead of being misread.
    old = saves_dir / "old_format.jstate"
    conn = sqlite3.connect(str(old))
    conn.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "INSERT INTO meta VALUES ('schema_version', '1'), ('pattern_json', '{}');"
    )
    conn.close()
    try:
        JosekiSaveStore.open_existing(old)
        raise AssertionError("old-format save must be rejected")
    except SaveFormatError:
        pass
    old.unlink()

    # 6. Corrupt `.jstate` file in saves_dir never crashes `list_save_states`
    (saves_dir / "broken.jstate").write_bytes(b"not a valid sqlite database")
    summaries = list_save_states(saves_dir)
    # every listed save reports its size on disk, readable or not
    assert summaries and all(sm.size_bytes > 0 and sm.size_text for sm in summaries)
    assert len(summaries) == 2
    assert any(s.corrupt_error for s in summaries)
    assert any(not s.corrupt_error and s.title == "D17 Corner Study" for s in summaries)


def test_bfs_depth_zero_skips_and_depth_two_runs_strict_layer_by_layer_bfs():
    mask = build_region_bb([RegionOp((0, 4, 12, 18))])
    tf = SymmetryTransform(0, False)
    sgf = _make_sample_sgf("A", "B", "9p", "9p")
    rec = parse_sgf_mainline_fast(sgf, source_key="bfs:1")
    assert rec is not None
    # Build in-memory 1-game DB
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "bfs.db"
        write_records_to_sqlite(dbp, [rec])
        ds = JosekiDatasetCollection(datasets_dir=Path(td))
        ds.reload_all()
        spans = [MatchSpan(ds.games[0], tf, 1, 3, None)]

    dispatched_seqs: List[Tuple[str, ...]] = []

    def mock_query_fn(query, cb, _err_cb):
        mvs = tuple(mv for _p, mv in query["moves"])
        dispatched_seqs.append(mvs)
        vis = int(query["maxVisits"])
        # Nominate C16 -> D15 -> C15 -> D14 along depth 0, 1, 2, 3
        next_map = {
            0: [("C16", 0.1)],
            1: [("D15", 0.1)],
            2: [("C15", 0.1)],
            3: [("D14", 0.1)],
        }
        minfos = [
            {"move": m, "visits": 2, "scoreLead": sc, "order": idx}
            for idx, (m, sc) in enumerate(next_map.get(len(mvs), []))
        ]
        cb({"id": query["id"], "rootInfo": {"scoreLead": 0.1, "visits": vis}, "moveInfos": minfos}, False)

    # Part A: `bfs_depth = 0` -> skips ALL background BFS prefetch (max move len == 1 for current candidate count!)
    sess0 = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            bfs_depth=0,
            enable_depth1_prefetch=False,
            enable_background_stabilize=False,
            child_seed_min_visits=6,
            max_turns_per_game=1,
            max_in_flight=1,
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess0.wait_prefetch_idle(timeout=5.0)
    assert max(len(s) for s in dispatched_seqs) == 1  # NO depth-1 reply or depth-2 queries!
    sess0.close()

    # Part B: `bfs_depth = 2` -> runs strict layer-by-layer BFS through Depth 1 (`len<=2`) THEN Depth 2 (`len<=3`),
    # and stops strictly at Depth 2 (`max len == 3`, zero `len >= 4` queries)!
    dispatched_seqs.clear()
    sess2 = JosekiExplorerSession(
        mask_bb=mask,
        pattern_spans=spans,
        params=ExplorerParams(
            bfs_depth=2,
            enable_depth1_prefetch=True,
            enable_background_stabilize=False,
            child_seed_min_visits=6,
            max_turns_per_game=1,
            max_in_flight=1,
        ),
        first_player="W",
        query_fn=mock_query_fn,
    )
    assert sess2.wait_prefetch_idle(timeout=5.0)
    lengths = [len(s) for s in dispatched_seqs]
    assert 2 in lengths and 3 in lengths
    assert max(lengths) == 3  # Hard stop at BFS depth 2 (len 2 root + len 3 reply counts)!
    # Strict BFS ordering: all len==2 queries happen BEFORE any len==3 query!
    first_len3 = lengths.index(3)
    assert all(ln <= 2 for ln in lengths[:first_len3])
    sess2.close()


def test_year_filter_is_exact_and_excludes_undated_games(tmp_path: Path):
    def sgf(name: str, date: str) -> bytes:
        dt = f"DT[{date}]" if date else ""
        return (
            f"(;FF[4]GM[1]SZ[19]KM[6.5]PB[{name}]PW[x]BR[9p]WR[9p]{dt}".encode()
            + b";B[dc];W[pp]"
            + b";B[jj];W[kk]" * 16
            + b")"
        )

    recs = [
        parse_sgf_mainline_fast(sgf(n, d), source_key=f"y:{n}")
        for n, d in (
            ("old", "1995-06-19"),
            ("y2018", "2018-12-31"),
            ("y2019", "2019-01-01"),
            ("new", "2024"),
            ("undated", ""),
        )
    ]
    assert all(r is not None for r in recs)
    write_records_to_sqlite(tmp_path / "years.db", recs, pack_label="Years")
    ds = JosekiDatasetCollection(datasets_dir=tmp_path)
    assert ds.reload_all() == 5
    assert {g.black_name: g.year for g in ds.games} == {
        "old": 1995,
        "y2018": 2018,
        "y2019": 2019,
        "new": 2024,
        "undated": None,
    }

    mask = build_region_bb([RegionOp((0, 4, 14, 18), False)])
    ub = BIT[16 * BOARD_SIZE + 3]

    def names(**kw):
        spans, _ = ds.search_pattern(mask_bb=mask, user_black_bb=ub, user_white_bb=0, **kw)
        return {sp.game.black_name for sp in spans}

    assert names() == {"old", "y2018", "y2019", "new", "undated"}
    assert names(year_min=2019) == {"y2019", "new"}  # AI era
    assert names(year_max=2018) == {"old", "y2018"}  # Pre-AI
    assert names(year_min=2018, year_max=2019) == {"y2018", "y2019"}


def test_user_folder_games_are_indexed_in_place_and_follow_the_folder(tmp_path: Path):
    import shutil

    ds_dir = tmp_path / "datasets"
    folder = tmp_path / "my games"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.sgf").write_bytes(_make_sample_sgf("FolderA", "x", "3d", "3d"))
    (folder / "sub" / "b.SGF").write_bytes(_make_sample_sgf("FolderB", "x", "5k", "5k"))
    (folder / "notes.txt").write_text("not a game")
    (folder / "broken.sgf").write_bytes(b"not an sgf")
    before = sorted(p.name for p in folder.rglob("*"))

    ds = JosekiDatasetCollection(datasets_dir=ds_dir)
    pid = ds.add_user_folder(folder)
    assert ds.add_user_folder(folder) == pid  # idempotent
    assert ds.reload_all() == 2
    assert {g.black_name for g in ds.games} == {"FolderA", "FolderB"}
    # SGFs are read where they are: nothing added to the folder, no SGF bytes kept in the index.
    assert sorted(p.name for p in folder.rglob("*")) == before
    import sqlite3

    conn = sqlite3.connect(str(ds_dir / f"{pid}.db"))
    assert conn.execute("SELECT COALESCE(SUM(LENGTH(sgf_zlib)), 0) FROM games").fetchone()[0] == 0
    conn.close()

    st = ds.list_pack_statuses()[0]
    assert (st.kind, st.folder_path, st.game_count, st.is_enabled) == ("folder", str(folder.resolve()), 2, True)

    # New, changed and deleted files are picked up on the next load.
    (folder / "c.sgf").write_bytes(_make_sample_sgf("FolderC", "x", "1d", "1d"))
    (folder / "a.sgf").unlink()
    assert ds.reload_all() == 2
    assert {g.black_name for g in ds.games} == {"FolderB", "FolderC"}

    # Toggle off / on like any other source; persists across a fresh collection.
    assert ds.set_pack_enabled(pid, False) == 0
    assert JosekiDatasetCollection(datasets_dir=ds_dir).reload_all() == 0
    assert ds.set_pack_enabled(pid, True) == 2

    # Folder disappears: its games drop out and the source is flagged, without errors.
    moved = tmp_path / "elsewhere"
    shutil.move(str(folder), str(moved))
    assert ds.reload_all() == 0
    st = ds.list_pack_statuses()[0]
    assert st.is_available is False and st.is_enabled is False
    shutil.move(str(moved), str(folder))
    assert ds.reload_all() == 2

    # Removing the source forgets the index but never touches the user's files.
    ds.remove_user_folder(pid)
    assert ds.reload_all() == 0 and not (ds_dir / f"{pid}.db").exists()
    assert (folder / "c.sgf").exists() and ds.list_user_folders() == {}
