"""Fast continuous 2D smooth-bubble outward ray-tracing for Go surrounding thickness.

Constructs a C-infinity smooth log-sum-exp distance bubble around `mask_bb`, samples
Lambertian outward hemisphere rays (`cos(phi) dphi` uniform in `d(sin phi)`), and
ray-traces exact Euclidean Go-stone circles (`r = 0.485 < 1 / sqrt(2)`).

Because `r < 1 / sqrt(2)`, circle hit order along every continuous ray in each of the
4 directional quadrants `(++ , -- , -+ , +-)` is mathematically identical to integer bit
order (`y * 19 + x` or horizontally mirrored `y * 19 + (18 - x)`). Precomputing the
ray bitmasks once per `mask_bb` (plus its 8 D4 transforms) lets Python find the exact
first-hit stone on any 361-bit board in O(1) via `(hit & -hit)` or `hit.bit_length()`,
evaluating ~8,000+ boards/sec in pure Python with full gap-penetration and occlusion.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    NUM_POINTS,
    apply_d4_coord,
)

STONE_RADIUS = 0.485  # Must remain < 1/sqrt(2) (~0.7071) so quadrant bit order == exact hit order
BUBBLE_PAD = 0.65
SMOOTH_K = 4.0
DECAY_LEN = 8.0
ANGLES_PER_SEGMENT = 16

# Fast 9-bit reversal table for mirroring 19-bit rows horizontally (`x -> 18 - x`)
_REV9: Tuple[int, ...] = tuple(int(f"{v:09b}"[::-1], 2) for v in range(512))


def flip_x_bitboard(bb: int) -> int:
    """Mirror a 361-bit board horizontally (`x -> 18 - x`) row-by-row."""
    out = 0
    shift = 0
    rem = bb
    while rem:
        row = rem & 0x7FFFF
        if row:
            rev = (_REV9[row & 0x1FF] << 10) | (row & 0x200) | _REV9[(row >> 10) & 0x1FF]
            out |= rev << shift
        rem >>= 19
        shift += 19
    return out


def _apply_d4_vec(d4_id: int, dx: float, dy: float) -> Tuple[float, float]:
    """Apply the orthogonal linear part of `apply_d4_coord(d4_id, ...)` to direction `(dx, dy)`."""
    if d4_id == 0:
        return (dx, dy)
    if d4_id == 1:
        return (-dy, dx)
    if d4_id == 2:
        return (-dx, -dy)
    if d4_id == 3:
        return (dy, -dx)
    if d4_id == 4:
        return (-dx, dy)
    if d4_id == 5:
        return (dx, -dy)
    if d4_id == 6:
        return (dy, dx)
    if d4_id == 7:
        return (-dy, -dx)
    raise ValueError(f"Invalid d4_id: {d4_id}")


# Quadrant ray table tuple:
#   q_pp: List[(ray_mask, Dict[lsb_bit, weight])]       for dx >= 0, dy >= 0 (LSB = first hit)
#   q_mm: List[(ray_mask, Dict[msb_idx, weight])]       for dx <  0, dy <  0 (MSB = first hit)
#   q_mp: List[(fx_ray_mask, Dict[fx_lsb_bit, weight])] for dx <  0, dy >= 0 (LSB on flip_x = first hit)
#   q_pm: List[(fx_ray_mask, Dict[fx_msb_idx, weight])] for dx >= 0, dy <  0 (MSB on flip_x = first hit)
_QuadTables = Tuple[
    List[Tuple[int, Dict[int, float]]],
    List[Tuple[int, Dict[int, float]]],
    List[Tuple[int, Dict[int, float]]],
    List[Tuple[int, Dict[int, float]]],
]


class SmoothBubbleRayTracer:
    """Precomputed continuous 2D outward ray-tracer for a highlighted `mask_bb`."""

    def __init__(
        self,
        mask_bb: int,
        pad: float = BUBBLE_PAD,
        n_angles: int = ANGLES_PER_SEGMENT,
        stone_r: float = STONE_RADIUS,
        decay_len: float = DECAY_LEN,
    ) -> None:
        self.mask_bb: int = int(mask_bb) & FULL_BOARD_MASK
        self._d4_tables: Dict[int, _QuadTables] = {}
        self._game_tau_cache: Dict[Tuple[int, int, int], float] = {}
        self.num_rays: int = 0

        if not self.mask_bb:
            empty: _QuadTables = ([], [], [], [])
            for d4 in range(8):
                self._d4_tables[d4] = empty
            return

        raw_user_rays = self._trace_continuous_user_rays(
            mask_bb=self.mask_bb,
            pad=pad,
            n_angles=n_angles,
            stone_r=min(0.70, max(0.15, stone_r)),
            decay_len=max(0.5, decay_len),
        )
        self.num_rays = len(raw_user_rays)

        for d4_id in range(8):
            self._d4_tables[d4_id] = self._compile_quadrant_tables(raw_user_rays, d4_id)

    @staticmethod
    def _trace_continuous_user_rays(
        mask_bb: int,
        pad: float,
        n_angles: int,
        stone_r: float,
        decay_len: float,
    ) -> List[Tuple[float, float, List[Tuple[Tuple[int, int], float]]]]:
        mask_pts = [(i % BOARD_SIZE, i // BOARD_SIZE) for i in range(NUM_POINTS) if (mask_bb >> i) & 1]

        def dist_and_grad(px: float, py: float) -> Tuple[float, float, float]:
            s_exp = 0.0
            gx = 0.0
            gy = 0.0
            for mx, my in mask_pts:
                dx = px - mx
                dy = py - my
                d = math.hypot(dx, dy) + 1e-9
                w = math.exp(-SMOOTH_K * d)
                s_exp += w
                gx += w * (dx / d)
                gy += w * (dy / d)
            smooth_d = -math.log(max(1e-300, s_exp)) / SMOOTH_K
            gnorm = math.hypot(gx, gy) + 1e-12
            return smooth_d, gx / gnorm, gy / gnorm

        # Marching squares on symmetric [-1.0, +19.0]^2 grid (`res = 0.4` -> 50x50 cells)
        res = 0.4
        nx = int(round(20.0 / res))
        grid_d = [[0.0] * (nx + 1) for _ in range(nx + 1)]
        for iy in range(nx + 1):
            py = -1.0 + iy * res
            row = grid_d[iy]
            for ix in range(nx + 1):
                px = -1.0 + ix * res
                d, _, _ = dist_and_grad(px, py)
                row[ix] = d - pad

        emitters: List[Tuple[float, float, float, float, float]] = []
        for iy in range(nx):
            py0 = -1.0 + iy * res
            for ix in range(nx):
                px0 = -1.0 + ix * res
                v00 = grid_d[iy][ix]
                v10 = grid_d[iy][ix + 1]
                v11 = grid_d[iy + 1][ix + 1]
                v01 = grid_d[iy + 1][ix]
                pts: List[Tuple[float, float]] = []
                if (v00 < 0.0) != (v10 < 0.0):
                    pts.append((px0 + res * v00 / (v00 - v10), py0))
                if (v10 < 0.0) != (v11 < 0.0):
                    pts.append((px0 + res, py0 + res * v10 / (v10 - v11)))
                if (v11 < 0.0) != (v01 < 0.0):
                    pts.append((px0 + res * (1.0 - v11 / (v11 - v01)), py0 + res))
                if (v01 < 0.0) != (v00 < 0.0):
                    pts.append((px0, py0 + res * (1.0 - v01 / (v01 - v00))))
                if len(pts) >= 2:
                    mx = 0.5 * (pts[0][0] + pts[1][0])
                    my = 0.5 * (pts[0][1] + pts[1][1])
                    seg_len = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                    if -0.48 <= mx <= 18.48 and -0.48 <= my <= 18.48 and seg_len > 1e-4:
                        _, nx_u, ny_u = dist_and_grad(mx, my)
                        emitters.append((mx, my, nx_u, ny_u, seg_len))

        outside_pts = [(i % BOARD_SIZE, i // BOARD_SIZE) for i in range(NUM_POINTS) if not ((mask_bb >> i) & 1)]
        r2 = stone_r * stone_r
        sin_vals = [-1.0 + (2.0 * (a + 0.5) / n_angles) for a in range(n_angles)]
        cos_vals = [math.sqrt(max(0.0, 1.0 - s * s)) for s in sin_vals]

        unnorm_rays: List[Tuple[float, float, List[Tuple[Tuple[int, int], float]]]] = []
        total_flux = 0.0

        for ox, oy, nx_u, ny_u, seg_len in emitters:
            tx_u, ty_u = -ny_u, nx_u
            flux = seg_len / n_angles
            for s_phi, c_phi in zip(sin_vals, cos_vals):
                dx = c_phi * nx_u + s_phi * tx_u
                dy = c_phi * ny_u + s_phi * ty_u
                # Keep only rays that enter playable goban space outside the bubble
                if not (-0.5 <= ox + 0.6 * dx <= 18.5 and -0.5 <= oy + 0.6 * dy <= 18.5):
                    continue
                total_flux += flux
                hits: List[Tuple[float, Tuple[int, int], float]] = []
                for sx, sy in outside_pts:
                    vx = sx - ox
                    vy = sy - oy
                    t_proj = vx * dx + vy * dy
                    if t_proj <= 0.0:
                        continue
                    perp2 = (vx * vx + vy * vy) - t_proj * t_proj
                    if perp2 < r2:
                        t_hit = t_proj - math.sqrt(r2 - perp2)
                        wt = flux * math.exp(-max(0.0, t_hit) / decay_len)
                        hits.append((t_hit, (sx, sy), wt))
                if hits:
                    hits.sort(key=lambda item: item[0])
                    unnorm_rays.append((dx, dy, [(coord, wt) for _t, coord, wt in hits]))

        inv_flux = 1.0 / max(1e-9, total_flux)
        return [(dx, dy, [(coord, wt * inv_flux) for coord, wt in hlist]) for dx, dy, hlist in unnorm_rays]

    @staticmethod
    def _compile_quadrant_tables(
        raw_user_rays: List[Tuple[float, float, List[Tuple[Tuple[int, int], float]]]],
        d4_id: int,
    ) -> _QuadTables:
        q_pp: List[Tuple[int, Dict[int, float]]] = []
        q_mm: List[Tuple[int, Dict[int, float]]] = []
        q_mp: List[Tuple[int, Dict[int, float]]] = []
        q_pm: List[Tuple[int, Dict[int, float]]] = []

        for dx_u, dy_u, hlist in raw_user_rays:
            dx, dy = _apply_d4_vec(d4_id, dx_u, dy_u)
            if dx >= 0.0 and dy >= 0.0:
                rm = 0
                wmap: Dict[int, float] = {}
                for coord_u, wt in hlist:
                    gx, gy = apply_d4_coord(d4_id, coord_u)  # type: ignore[misc]
                    b_bit = BIT[gy * BOARD_SIZE + gx]
                    rm |= b_bit
                    wmap[b_bit] = wt
                q_pp.append((rm, wmap))
            elif dx < 0.0 and dy < 0.0:
                rm = 0
                wmap_i: Dict[int, float] = {}
                for coord_u, wt in hlist:
                    gx, gy = apply_d4_coord(d4_id, coord_u)  # type: ignore[misc]
                    idx = gy * BOARD_SIZE + gx
                    rm |= BIT[idx]
                    wmap_i[idx] = wt
                q_mm.append((rm, wmap_i))
            elif dx < 0.0 and dy >= 0.0:
                rm = 0
                wmap_fx: Dict[int, float] = {}
                for coord_u, wt in hlist:
                    gx, gy = apply_d4_coord(d4_id, coord_u)  # type: ignore[misc]
                    fx_bit = BIT[gy * BOARD_SIZE + (BOARD_SIZE - 1 - gx)]
                    rm |= fx_bit
                    wmap_fx[fx_bit] = wt
                q_mp.append((rm, wmap_fx))
            else:
                rm = 0
                wmap_fxi: Dict[int, float] = {}
                for coord_u, wt in hlist:
                    gx, gy = apply_d4_coord(d4_id, coord_u)  # type: ignore[misc]
                    fx_idx = gy * BOARD_SIZE + (BOARD_SIZE - 1 - gx)
                    rm |= BIT[fx_idx]
                    wmap_fxi[fx_idx] = wt
                q_pm.append((rm, wmap_fxi))

        return (q_pp, q_mm, q_mp, q_pm)

    def radiance_user_board(self, user_b: int, user_w: int) -> Tuple[float, float]:
        """Return `(black_radiance, white_radiance)` in `[0, 1]` on a User-Space board."""
        return self._eval_tables(user_b, user_w, self._d4_tables[0])

    def net_thickness_user_board(self, user_b: int, user_w: int) -> float:
        """Return `black_radiance - white_radiance` in `[-1, +1]` on a User-Space board."""
        br, wr = self._eval_tables(user_b, user_w, self._d4_tables[0])
        return br - wr

    def net_thickness_game_board(
        self,
        game_b: int,
        game_w: int,
        d4_id: int,
        color_swap: bool,
        cache_key: Optional[Tuple[int, int]] = None,
    ) -> float:
        """Return User-Space `black_radiance - white_radiance` directly from Game-Space bitboards."""
        if cache_key is not None:
            ck = (cache_key[0], cache_key[1], d4_id)
            raw_diff = self._game_tau_cache.get(ck)
            if raw_diff is None:
                if len(self._game_tau_cache) >= 50000:
                    self._game_tau_cache.clear()
                br, wr = self._eval_tables(game_b, game_w, self._d4_tables[d4_id])
                raw_diff = br - wr
                self._game_tau_cache[ck] = raw_diff
            return -raw_diff if color_swap else raw_diff

        br, wr = self._eval_tables(game_b, game_w, self._d4_id_safe(d4_id))
        return (wr - br) if color_swap else (br - wr)

    def _d4_id_safe(self, d4_id: int) -> _QuadTables:
        return self._d4_tables[d4_id]

    @staticmethod
    def _eval_tables(b: int, w: int, tables: _QuadTables) -> Tuple[float, float]:
        q_pp, q_mm, q_mp, q_pm = tables
        occ = b | w
        if occ == 0:
            return (0.0, 0.0)

        b_rad = 0.0
        w_rad = 0.0

        for rm, wmap in q_pp:
            h = occ & rm
            if h:
                lsb = h & -h
                if b & lsb:
                    b_rad += wmap[lsb]
                else:
                    w_rad += wmap[lsb]

        for rm, wmap_i in q_mm:
            h = occ & rm
            if h:
                idx = h.bit_length() - 1
                if (b >> idx) & 1:
                    b_rad += wmap_i[idx]
                else:
                    w_rad += wmap_i[idx]

        if q_mp or q_pm:
            occ_fx = flip_x_bitboard(occ)
            b_fx = flip_x_bitboard(b)
            for rm, wmap_fx in q_mp:
                h = occ_fx & rm
                if h:
                    lsb = h & -h
                    if b_fx & lsb:
                        b_rad += wmap_fx[lsb]
                    else:
                        w_rad += wmap_fx[lsb]

            for rm, wmap_fxi in q_pm:
                h = occ_fx & rm
                if h:
                    idx = h.bit_length() - 1
                    if (b_fx >> idx) & 1:
                        b_rad += wmap_fxi[idx]
                    else:
                        w_rad += wmap_fxi[idx]

        return (b_rad, w_rad)


_TRACER_CACHE: Dict[int, SmoothBubbleRayTracer] = {}


def get_bubble_ray_tracer(mask_bb: int) -> SmoothBubbleRayTracer:
    """Return cached `SmoothBubbleRayTracer` for `mask_bb`."""
    key = int(mask_bb) & FULL_BOARD_MASK
    cached = _TRACER_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_TRACER_CACHE) >= 16:
        _TRACER_CACHE.clear()
    tracer = SmoothBubbleRayTracer(key)
    _TRACER_CACHE[key] = tracer
    return tracer
