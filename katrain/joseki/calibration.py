"""Empirical validation & neural-net parameter calibration for Deep Joseki Teacher.

Simulates multi-step user actions in `JosekiExplorerSession` across real human game boards
and compares:
  1. Which games survive the `<= max_line_points_lost` filter at every ply,
  2. Which candidate moves are viable on each displayed game (`step_loss` & `cum_loss`),
  3. Surviving unique-game counts on candidate continuations,
against stabilized deep KataGo Analysis-Mode rollouts (`ground_truth_visits = 500`).
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from katrain.joseki.ai_filter import gtp_to_coord
from katrain.joseki.dataset import JosekiDatasetCollection, MatchSpan
from katrain.joseki.explorer import (
    ExplorerParams,
    JosekiEvalCache,
    JosekiExplorerSession,
    SeqKey,
    SeqStep,
    build_game_contexts_for_spans,
    compute_minimax_path_loss,
    replay_seq_on_board,
)
from katrain.joseki.ranks import RankFilter
from katrain.joseki.sorting import JosekiSortConfig, sort_pattern_spans
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    RegionOp,
    build_region_bb,
    coord_to_gtp,
    coords_to_bb,
)
from katrain.joseki.variation_tree import build_rollout_katago_query


@dataclass(frozen=True)
class BenchmarkScenario:
    """One corner pattern + simulated multi-move Joseki Tree trajectories."""

    name: str
    description: str
    mask_bb: int
    user_black_bb: int
    user_white_bb: int
    first_player: str
    sort_config: JosekiSortConfig
    num_games: int
    # Simulated trajectories clicked in the Joseki Tree (mix of sound josekis & mid-line blunders!)
    trajectories_gtp: Tuple[Tuple[Tuple[str, str], ...], ...]


@dataclass
class NodeTruth:
    """Stabilized deep KataGo evaluation (`500v`) at `(game_uid, turn, seq_key)`."""

    score_lead_black: float
    visits: int
    move_scores_black: Dict[str, float]  # move_gtp -> scoreLead (for moves with sufficient deep visits)
    top_local_gtps: List[str]


@dataclass
class CalibrationMetrics:
    """Comparison summary of an `ExplorerParams` setting against stabilized deep rollouts."""

    label: str
    params_summary: str
    elapsed_sec: float
    survival_precision: float
    survival_recall: float
    survival_f1: float
    severe_false_pass_rate: float  # fraction of truly bad (>3.0pt loss) game-lines falsely kept!
    line_loss_mae: float
    viability_band_accuracy: float  # exact/adjacent match on current-game viable vs non-viable (`<= tol`)
    cand_count_mae: float


def default_benchmark_scenarios() -> List[BenchmarkScenario]:
    """Build 3 diverse corner scenarios with both sound joseki lines and mid-line trap sequences."""
    # 1. Preset Shimari: B at D17 (3,16) + C14 (2,13), L-box A15:E19 U A13:D14
    shimari_mask = build_region_bb(
        [
            RegionOp((0, 4, 14, 18), subtract=False),
            RegionOp((0, 3, 12, 13), subtract=False),
        ]
    )
    shimari_b = coords_to_bb([(3, 16), (2, 13)])

    # 2. Star Point 4-4: B at D16 (3,15), box A14:F19
    star_mask = build_region_bb([RegionOp((0, 5, 13, 18), subtract=False)])
    star_b = coords_to_bb([(3, 15)])

    # 3. 3-4 + Knight Approach: B at D17 (3,16), W at F17 (5,16), box A14:H19
    komoku_mask = build_region_bb([RegionOp((0, 7, 13, 18), subtract=False)])
    komoku_b = coords_to_bb([(3, 16)])
    komoku_w = coords_to_bb([(5, 16)])

    return [
        BenchmarkScenario(
            name="shimari_d17_c14",
            description="Shimari D17+C14 (L-box): sound 3-3 / shoulder lines + mid-sequence overplays",
            mask_bb=shimari_mask,
            user_black_bb=shimari_b,
            user_white_bb=0,
            first_player="W",
            sort_config=JosekiSortConfig(skill_weight=1.0, ideal_rank=18),
            num_games=12,
            trajectories_gtp=(
                # Sound 3-3 invasion line
                (("W", "C17"), ("B", "C16"), ("W", "D16"), ("B", "E17"), ("W", "B16")),
                # Tempting mid-sequence blunder: W C17 -> B C16 -> W B18 (premature 2nd-line crawl / self-cramp) -> B B17 -> W A18
                (("W", "C17"), ("B", "C16"), ("W", "B18"), ("B", "B17"), ("W", "A18")),
                # Sound inside/attachment probe vs terrible Black passive reply halfway through
                (("W", "C17"), ("B", "D16"), ("W", "C16"), ("B", "B19"), ("W", "B17")),
            ),
        ),
        BenchmarkScenario(
            name="star_44_midgame_thick",
            description="4-4 Star Point sorted by Black Thickness: 3-3 invasion + premature hane trap",
            mask_bb=star_mask,
            user_black_bb=star_b,
            user_white_bb=0,
            first_player="W",
            sort_config=JosekiSortConfig(skill_weight=1.0, ideal_rank=18, thickness_weight=1.0, thickness_target="B"),
            num_games=12,
            trajectories_gtp=(
                # Standard direct 3-3 joseki
                (("W", "C17"), ("B", "C16"), ("W", "D17"), ("B", "E17"), ("W", "E18"), ("B", "F18")),
                # Classic amateur mistake halfway through: premature 2nd-line hane B E18 without E17!
                (("W", "C17"), ("B", "C16"), ("W", "D17"), ("B", "E18"), ("W", "E17"), ("B", "F17")),
            ),
        ),
        BenchmarkScenario(
            name="komoku_d17_f17",
            description="3-4 + F17 Approach: kosumitsuke / attachment joseki + bad cut trap",
            mask_bb=komoku_mask,
            user_black_bb=komoku_b,
            user_white_bb=komoku_w,
            first_player="B",
            sort_config=JosekiSortConfig(skill_weight=1.0, ideal_rank=18),
            num_games=12,
            trajectories_gtp=(
                # Clean kosumitsuke joseki
                (("B", "E16"), ("W", "F16"), ("B", "E17"), ("W", "G16")),
                # Attachment B F16 -> W F15 -> reckless cut / overplay sequence
                (("B", "F16"), ("W", "F15"), ("B", "E16"), ("W", "G17"), ("B", "G16"), ("W", "E17")),
            ),
        ),
    ]


def _gtp_traj_to_coords(traj: Sequence[Tuple[str, str]]) -> List[SeqStep]:
    out: List[SeqStep] = []
    for pl, gtp in traj:
        c = gtp_to_coord(gtp)
        if c is not None:
            out.append((pl.upper(), c))
    return out


def select_scenario_spans(
    datasets: JosekiDatasetCollection,
    scenario: BenchmarkScenario,
) -> List[MatchSpan]:
    """Select top unique-game `MatchSpan`s for `scenario`."""
    spans, _stats = datasets.search_pattern(
        mask_bb=scenario.mask_bb,
        user_black_bb=scenario.user_black_bb,
        user_white_bb=scenario.user_white_bb,
        rank_filter=RankFilter(),
        include_color_swap=True,
        exclude_handicap=True,
    )
    sorted_spans = sort_pattern_spans(spans, scenario.sort_config, mask_bb=scenario.mask_bb)

    # Pick first `scenario.num_games * 2` unique games so session has exact pool + backfill headroom
    picked: List[MatchSpan] = []
    seen_guids: Set[int] = set()
    for sp in sorted_spans:
        if sp.game.uid not in seen_guids:
            if len(seen_guids) >= scenario.num_games:
                continue
            seen_guids.add(sp.game.uid)
        picked.append(sp)
    return picked


def run_batch_katago_queries(
    engine: Any,
    queries: Sequence[Tuple[str, Dict[str, Any]]],
    max_in_flight: int = 12,
    timeout_per_batch: float = 90.0,
) -> Dict[str, Dict[str, Any]]:
    """Run `(key, query_dict)` items through `engine` with bounded concurrency."""
    results: Dict[str, Dict[str, Any]] = {}
    cond = threading.Condition()
    in_flight: Set[str] = set()
    idx = 0
    total = len(queries)

    while idx < total or in_flight:
        to_send: List[Tuple[str, Dict[str, Any]]] = []
        with cond:
            while idx < total and len(in_flight) + len(to_send) < max_in_flight:
                k, q = queries[idx]
                idx += 1
                in_flight.add(k)
                to_send.append((k, q))

        for k, q in to_send:

            def _cb(analysis: Dict[str, Any], partial: bool = False, _k: str = k) -> None:
                if partial or analysis.get("isDuringSearch", False):
                    return
                with cond:
                    if _k in in_flight:
                        in_flight.discard(_k)
                        results[_k] = analysis
                        cond.notify_all()

            def _err(_e: Any = None, _k: str = k) -> None:
                with cond:
                    if _k in in_flight:
                        in_flight.discard(_k)
                        cond.notify_all()

            engine.send_query(q, _cb, _err)

        with cond:
            if in_flight:
                cond.wait(timeout=min(0.25, timeout_per_batch))

    return results


def compute_or_load_ground_truth(
    engine: Any,
    datasets: JosekiDatasetCollection,
    scenarios: Sequence[BenchmarkScenario],
    cache_path: Path,
    gt_visits: int = 500,
) -> Dict[str, NodeTruth]:
    """Compute or load stabilized `500v` Analysis-Mode evaluations across all scenario prefixes."""
    cached_raw: Dict[str, Any] = {}
    if cache_path.exists():
        try:
            cached_raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached_raw = {}

    truth: Dict[str, NodeTruth] = {}
    for k, v in cached_raw.items():
        if int(v.get("visits", 0)) >= gt_visits:
            truth[k] = NodeTruth(
                score_lead_black=float(v["score_lead_black"]),
                visits=int(v["visits"]),
                move_scores_black={mk: float(mv) for mk, mv in v.get("move_scores_black", {}).items()},
                top_local_gtps=list(v.get("top_local_gtps", [])),
            )

    pending_queries: List[Tuple[str, Dict[str, Any], int]] = []
    qid_seq = 0

    for sc in scenarios:
        spans = select_scenario_spans(datasets, sc)
        by_guid: Dict[int, List[MatchSpan]] = {}
        for sp in spans:
            by_guid.setdefault(sp.game.uid, []).append(sp)

        trajs = [_gtp_traj_to_coords(t) for t in sc.trajectories_gtp]

        for guid, g_spans in by_guid.items():
            ctxs = build_game_contexts_for_spans(
                g_spans,
                first_player=sc.first_player,
                max_turns_per_game=1,
                allow_parity_fallback=True,
            )
            for ctx in ctxs:
                # Evaluate `()` and every legal prefix of every trajectory in `sc`!
                prefixes: List[SeqKey] = [()]
                seen_p: Set[SeqKey] = {()}
                for tr in trajs:
                    for plen in range(1, len(tr) + 1):
                        pk: SeqKey = tuple(tr[:plen])
                        if pk not in seen_p:
                            seen_p.add(pk)
                            prefixes.append(pk)

                for pk in prefixes:
                    if replay_seq_on_board(ctx.board_b, ctx.board_w, pk) is None:
                        continue
                    seq_str = ",".join(f"{pl}:{coord_to_gtp(c)}" for pl, c in pk)
                    tkey = f"{sc.name}|g{guid}|t{ctx.turn}|{sc.first_player}|{seq_str}"
                    if tkey in truth:
                        continue
                    qid_seq += 1
                    q = build_rollout_katago_query(
                        base_b=ctx.board_b,
                        base_w=ctx.board_w,
                        initial_player=ctx.initial_player,
                        moves_played=[(pl, coord_to_gtp(c)) for pl, c in pk],
                        komi=ctx.komi,
                        rules=ctx.rules,
                        max_visits=gt_visits,
                        wide_root_noise=0.0,
                        max_time_per_query=60.0,
                        query_id=f"GT_{qid_seq}",
                        include_policy=not bool(pk),
                    )
                    pending_queries.append((tkey, q, sc.mask_bb))

    if pending_queries:
        mask_by_key = {tkey: mbb for tkey, _q, mbb in pending_queries}
        raw_res = run_batch_katago_queries(
            engine,
            [(tkey, q) for tkey, q, _mbb in pending_queries],
            max_in_flight=12,
        )
        for tkey, analysis in raw_res.items():
            rinfo = analysis.get("rootInfo") or {}
            moves = sorted(
                list(analysis.get("moveInfos") or []),
                key=lambda d: (d.get("order", 999), -int(d.get("visits", 0))),
            )
            sc_b = float(rinfo.get("scoreLead", rinfo.get("scoreMean", 0.0)))
            vis = int(rinfo.get("visits", gt_visits))
            mv_scores: Dict[str, float] = {}
            top_loc: List[str] = []
            mbb = mask_by_key[tkey]
            for d in moves:
                m_gtp = str(d.get("move", ""))
                c = gtp_to_coord(m_gtp)
                if c is None:
                    continue
                m_vis = int(d.get("visits", 0))
                if m_vis >= 8:
                    mv_scores[coord_to_gtp(c)] = float(d.get("scoreLead", d.get("scoreMean", sc_b)))
                if mbb & BIT[c[1] * BOARD_SIZE + c[0]]:
                    top_loc.append(coord_to_gtp(c))

            nt = NodeTruth(
                score_lead_black=sc_b,
                visits=vis,
                move_scores_black=mv_scores,
                top_local_gtps=top_loc[:7],
            )
            truth[tkey] = nt
            cached_raw[tkey] = {
                "score_lead_black": nt.score_lead_black,
                "visits": nt.visits,
                "move_scores_black": nt.move_scores_black,
                "top_local_gtps": nt.top_local_gtps,
            }

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached_raw, indent=2), encoding="utf-8")

    return truth


def evaluate_params_against_ground_truth(
    engine: Any,
    datasets: JosekiDatasetCollection,
    scenarios: Sequence[BenchmarkScenario],
    truth: Dict[str, NodeTruth],
    label: str,
    params: ExplorerParams,
) -> CalibrationMetrics:
    """Simulate user trajectories in `JosekiExplorerSession` with `params` and score against `500v` truth."""
    tol = params.max_line_points_lost
    tp = 0
    fp = 0
    fn = 0
    severe_bad_total = 0
    severe_false_pass = 0
    loss_abs_errors: List[float] = []
    viability_matches = 0
    viability_total = 0
    cand_count_errors: List[float] = []

    t0 = time.perf_counter()

    for sc in scenarios:
        spans = select_scenario_spans(datasets, sc)
        by_guid: Dict[int, List[MatchSpan]] = {}
        for sp in spans:
            by_guid.setdefault(sp.game.uid, []).append(sp)

        # Fresh cache per benchmarked `params` so nothing leaks across parameter configs!
        eval_cache = JosekiEvalCache()
        run_params = ExplorerParams(
            max_line_points_lost=params.max_line_points_lost,
            fast_eval_visits=params.fast_eval_visits,
            eval_visits=params.eval_visits,
            cand_eval_visits=params.cand_eval_visits,
            child_seed_min_visits=params.child_seed_min_visits,
            uncertainty_margin=params.uncertainty_margin,
            use_minimax_path_loss=params.use_minimax_path_loss,
            require_root_on_line=params.require_root_on_line,
            enable_depth1_prefetch=False,
            max_games=sc.num_games,
            max_turns_per_game=1,
            min_outside_games=params.min_outside_games,
            max_time_per_query=params.max_time_per_query,
            wide_root_noise=params.wide_root_noise,
            max_in_flight=params.max_in_flight,
        )

        sess = JosekiExplorerSession(
            mask_bb=sc.mask_bb,
            pattern_spans=spans,
            params=run_params,
            sort_config=sc.sort_config,
            eval_cache=eval_cache,
            first_player=sc.first_player,
            engine=engine,
        )
        sess.wait_idle(timeout=45.0)

        # Map each game's tested turn in `truth`
        game_turn_map: Dict[int, Tuple[MatchSpan, int]] = {}
        for guid, g_spans in by_guid.items():
            ctxs = build_game_contexts_for_spans(
                g_spans,
                first_player=sc.first_player,
                max_turns_per_game=1,
                allow_parity_fallback=True,
            )
            if ctxs:
                game_turn_map[guid] = (ctxs[0].span, ctxs[0].turn)

        for traj_gtp in sc.trajectories_gtp:
            sess.reset_line()
            sess.wait_idle(timeout=30.0)
            traj_steps = _gtp_traj_to_coords(traj_gtp)

            for plen in range(1, len(traj_steps) + 1):
                _pl, coord = traj_steps[plen - 1]
                sess.play_move(coord)
                sess.wait_idle(timeout=45.0)
                snap = sess.snapshot()
                pk: SeqKey = tuple(traj_steps[:plen])
                players = [p for p, _c in pk]

                pred_surviving_losses: Dict[int, float] = {
                    mg.game.uid: mg.valid_turns[0].line_loss for mg in snap.matched_games if mg.valid_turns
                }

                # Compare survival & line_loss against 500v Ground Truth across all scenario games!
                for guid, (sp_ref, turn_ref) in game_turn_map.items():
                    scores_gt: List[float] = []
                    all_gt_found = True
                    for sub_len in range(plen + 1):
                        sub_str = ",".join(f"{p}:{coord_to_gtp(c)}" for p, c in pk[:sub_len])
                        tkey = f"{sc.name}|g{guid}|t{turn_ref}|{sc.first_player}|{sub_str}"
                        nt = truth.get(tkey)
                        if nt is None:
                            all_gt_found = False
                            break
                        scores_gt.append(nt.score_lead_black)
                    if not all_gt_found:
                        continue

                    gt_cum_loss, _gt_step = compute_minimax_path_loss(scores_gt, players)
                    gt_pass = gt_cum_loss <= tol
                    pred_pass = guid in pred_surviving_losses

                    if pred_pass and gt_pass:
                        tp += 1
                    elif pred_pass and not gt_pass:
                        fp += 1
                    elif (not pred_pass) and gt_pass:
                        fn += 1

                    if gt_cum_loss > 3.0:
                        severe_bad_total += 1
                        if pred_pass:
                            severe_false_pass += 1

                    if pred_pass:
                        loss_abs_errors.append(abs(pred_surviving_losses[guid] - gt_cum_loss))

                # Also check per-game move viability & candidate surviving-game counts at `pk` (if next step exists in truth)!
                if plen < len(traj_steps) and snap.matched_games:
                    nxt_pl, nxt_coord = traj_steps[plen]
                    nxt_gtp = coord_to_gtp(nxt_coord)
                    # Check candidate game-count accuracy if `nxt_coord` is among `snap.candidates`
                    cand_match = next((c for c in snap.candidates if c.coord == nxt_coord), None)
                    gt_nxt_passing = 0
                    for mg in snap.matched_games:
                        guid = mg.game.uid
                        if guid not in game_turn_map:
                            continue
                        sp_ref, turn_ref = game_turn_map[guid]
                        scores_gt_n: List[float] = []
                        ok_n = True
                        for sub_len in range(plen + 2):
                            sub_pk = (*pk, (nxt_pl, nxt_coord))[:sub_len]
                            sub_str = ",".join(f"{p}:{coord_to_gtp(c)}" for p, c in sub_pk)
                            nt = truth.get(f"{sc.name}|g{guid}|t{turn_ref}|{sc.first_player}|{sub_str}")
                            if nt is None:
                                ok_n = False
                                break
                            scores_gt_n.append(nt.score_lead_black)
                        if not ok_n:
                            continue
                        gt_next_cum, _ = compute_minimax_path_loss(scores_gt_n, [*players, nxt_pl])
                        gt_viable = gt_next_cum <= tol
                        if gt_viable:
                            gt_nxt_passing += 1

                        cur_map = sess.candidate_losses_for_game_turn(sp_ref, turn_ref, pk, [nxt_coord])
                        pred_pair = cur_map.get(nxt_coord)
                        if pred_pair is not None and not math.isinf(pred_pair[1]):
                            pred_viable = pred_pair[1] <= tol
                            viability_total += 1
                            if pred_viable == gt_viable:
                                viability_matches += 1
                    if cand_match is not None:
                        cand_count_errors.append(abs(cand_match.surviving_games - gt_nxt_passing))
                    _ = nxt_gtp

        sess.close()

    elapsed = time.perf_counter() - t0
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    severe_fpr = severe_false_pass / max(1, severe_bad_total)
    mae_loss = sum(loss_abs_errors) / max(1, len(loss_abs_errors))
    viab_acc = viability_matches / max(1, viability_total)
    cand_mae = sum(cand_count_errors) / max(1, len(cand_count_errors))

    p_sum = (
        f"vis={params.eval_visits}, seed>={params.child_seed_min_visits}, "
        f"minimax={params.use_minimax_path_loss}, root_line={params.require_root_on_line}, "
        f"noise={params.wide_root_noise}"
    )
    return CalibrationMetrics(
        label=label,
        params_summary=p_sum,
        elapsed_sec=elapsed,
        survival_precision=prec,
        survival_recall=rec,
        survival_f1=f1,
        severe_false_pass_rate=severe_fpr,
        line_loss_mae=mae_loss,
        viability_band_accuracy=viab_acc,
        cand_count_mae=cand_mae,
    )
