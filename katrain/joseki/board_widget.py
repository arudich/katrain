"""Interactive 19x19 board widget for pattern setup, multi-rectangle highlighting, and match preview."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from kivy.clock import Clock
from kivy.core.image import Image as CoreImage
from kivy.core.text import Label as CoreLabel
from kivy.graphics import Color, Ellipse, Line, Rectangle
from kivy.metrics import dp
from kivy.properties import BooleanProperty, NumericProperty, StringProperty
from kivy.resources import resource_find
from kivy.uix.widget import Widget

from katrain.gui.theme import Theme
from katrain.joseki.ai_filter import gtp_to_coord
from katrain.joseki.dataset import FastBoard19, MappedGamePreview

if TYPE_CHECKING:
    from katrain.joseki.ai_filter import AIMatchedPosition
    from katrain.joseki.explorer import CandidateContinuation, CandidateGameDetail, SeqStep
    from katrain.joseki.variation_tree import JosekiVariationNode
from katrain.joseki.symmetry import (
    BIT,
    BOARD_SIZE,
    FULL_BOARD_MASK,
    GTP_COLS,
    QUADRANT_LABELS,
    Coord,
    Rect,
    RegionOp,
    bb_to_coords,
    build_region_bb,
    compute_mask_boundary_segments,
    detect_primary_quadrant,
    normalize_rect,
)

STAR_POINTS_19 = [(x, y) for x in (3, 9, 15) for y in (3, 9, 15)]

# Dev convenience preset: off by default for git/users; set `KATRAIN_JOSEKI_DEV_PRESET=1`
# (or flip `DEV_PRESET_INITIAL_PATTERN = True` locally) to pre-populate Top-Left B D17 + B C14
# with the L-shaped highlight [A15:E19] U [A13:D14].
DEV_PRESET_INITIAL_PATTERN = os.environ.get("KATRAIN_JOSEKI_DEV_PRESET", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


class JosekiBoardWidget(Widget):
    """Self-contained 19x19 Go board for Deep Joseki Teacher."""

    tool_mode = StringProperty("play")  # "play", "black", "white", "erase", "region_add", "region_sub"
    next_play_color = StringProperty("B")
    preview_active = BooleanProperty(False)
    preview_turn = NumericProperty(0)
    variation_mode = BooleanProperty(False)
    explorer_mode = BooleanProperty(False)
    highlight_opacity = NumericProperty(1.0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.on_state_changed: Optional[Callable[[], None]] = None
        self.on_variation_node_selected: Optional[Callable[[JosekiVariationNode], None]] = None
        self.on_explorer_move_clicked: Optional[Callable[[Coord], None]] = None
        self.on_explorer_step_back: Optional[Callable[[], None]] = None
        self.on_explorer_hover_coord: Optional[Callable[[Optional[Coord]], None]] = None

        # Pattern setup state + one undo/redo stack covering stones AND highlight boxes:
        # (black_bb, white_bb, next_play_color, region_ops)
        self._board = FastBoard19()
        self._history: List[Tuple[int, int, str, Tuple[RegionOp, ...]]] = [(0, 0, "B", ())]
        self._history_idx: int = 0

        # Composite region operations (union / subtraction of rectangles)
        self.region_ops: List[RegionOp] = []
        self.mask_bb: int = 0
        if DEV_PRESET_INITIAL_PATTERN:
            self._board.set_stone("B", 3, 16)  # D17
            self._board.set_stone("B", 2, 13)  # C14
            self.next_play_color = "W"
            self.region_ops = [
                RegionOp(rect=(0, 4, 14, 18), subtract=False),  # A15..E19
                RegionOp(rect=(0, 3, 12, 13), subtract=False),  # A13..D14
            ]
            self.mask_bb = build_region_bb(self.region_ops)
            self._history = [(self._board.black, self._board.white, "W", tuple(self.region_ops))]
        self._drag_rect: Optional[Rect] = None
        self._drag_subtract: bool = False
        self._hover_coord: Optional[Coord] = None

        # Match preview, variation tree & explorer state
        self.preview_data: Optional[MappedGamePreview] = None
        self.ai_overlay: Optional[AIMatchedPosition] = None
        self.variation_node: Optional[JosekiVariationNode] = None
        self.explorer_seq: List[SeqStep] = []
        self.explorer_candidates: List[CandidateContinuation] = []
        self.explorer_next_player: str = "W"
        self.explorer_current_game_losses: Dict[Coord, Optional[Tuple[float, float]]] = {}
        self.explorer_current_game_details: Dict[Coord, Optional[CandidateGameDetail]] = {}
        self.explorer_max_loss: float = 2.0
        self.explorer_hover_pv_len: int = 12

        # Cached textures (loaded lazily when GL context exists)
        self._textures_loaded = False
        self._window_bound = False
        self._board_tex = None
        self._stone_tex = {"B": None, "W": None}
        self._coord_tex_font_px = 0
        self._coord_tex_col = {}
        self._coord_tex_row = {}

        # Geometry cache
        self._origin_x = 0.0
        self._origin_y = 0.0
        self._grid_step = 1.0
        self._board_px = 1.0

        self._redraw_trigger = Clock.create_trigger(self._redraw, -1)
        self.bind(
            pos=self._redraw_trigger,
            size=self._redraw_trigger,
            tool_mode=self._redraw_trigger,
            next_play_color=self._redraw_trigger,
            preview_active=self._redraw_trigger,
            preview_turn=self._redraw_trigger,
            variation_mode=self._redraw_trigger,
            explorer_mode=self._redraw_trigger,
            highlight_opacity=self._redraw_trigger,
        )

    # --- Public pattern / region state API ---

    @property
    def user_black_bb(self) -> int:
        return self._board.black

    @property
    def user_white_bb(self) -> int:
        return self._board.white

    @property
    def target_quadrant_label(self) -> str:
        if not self.mask_bb:
            return "None"
        return QUADRANT_LABELS.get(detect_primary_quadrant(self.mask_bb), "Top-Right")

    @property
    def mask_point_count(self) -> int:
        return self.mask_bb.bit_count()

    @property
    def stones_in_mask_count(self) -> int:
        return ((self._board.black | self._board.white) & self.mask_bb).bit_count()

    def _push_board_history(self) -> None:
        del self._history[self._history_idx + 1 :]
        self._history.append((self._board.black, self._board.white, self.next_play_color, tuple(self.region_ops)))
        self._history_idx = len(self._history) - 1
        self._notify_changed()

    def _restore_history(self, idx: int) -> None:
        self._history_idx = idx
        b, w, nxt, ops = self._history[idx]
        self._board.black, self._board.white, self.next_play_color = b, w, nxt
        self.region_ops = list(ops)
        self.mask_bb = build_region_bb(self.region_ops) if self.region_ops else 0
        self._notify_changed()

    @property
    def can_undo(self) -> bool:
        return not self.preview_active and self._history_idx > 0

    @property
    def can_redo(self) -> bool:
        return not self.preview_active and self._history_idx < len(self._history) - 1

    def undo(self) -> bool:
        """Step back one setup action (a stone, a highlight box, or a clear)."""
        if not self.can_undo:
            return False
        self._restore_history(self._history_idx - 1)
        return True

    def redo(self) -> bool:
        if not self.can_redo:
            return False
        self._restore_history(self._history_idx + 1)
        return True

    def clear_stones(self) -> None:
        if self.preview_active:
            self.exit_preview()
        if self._board.black == 0 and self._board.white == 0:
            return
        self._board.black = 0
        self._board.white = 0
        self.next_play_color = "B"
        self._push_board_history()

    def add_region_op(self, rect: Rect, subtract: bool = False) -> None:
        self.region_ops.append(RegionOp(rect=normalize_rect(*rect), subtract=subtract))
        self.mask_bb = build_region_bb(self.region_ops)
        self._push_board_history()

    def clear_region(self) -> None:
        if not self.region_ops and self.mask_bb == 0:
            return
        self.region_ops.clear()
        self.mask_bb = 0
        self._push_board_history()

    def load_pattern_spec(
        self,
        user_black_bb: int,
        user_white_bb: int,
        region_ops: List[RegionOp],
        mask_bb: int = 0,
    ) -> None:
        """Restore pattern stones and highlight region from a Save State."""
        self.explorer_mode = False
        self.preview_active = False
        self.preview_data = None
        self.variation_mode = False
        self.variation_node = None
        self._board.black = int(user_black_bb) & FULL_BOARD_MASK
        self._board.white = int(user_white_bb) & FULL_BOARD_MASK
        self.region_ops = list(region_ops)
        computed_mask = build_region_bb(self.region_ops) if self.region_ops else 0
        self.mask_bb = computed_mask if computed_mask != 0 else (int(mask_bb) & FULL_BOARD_MASK)
        self._history = [(self._board.black, self._board.white, self.next_play_color, tuple(self.region_ops))]
        self._history_idx = 0
        self._notify_changed()

    # --- Match preview API ---

    def show_match_preview(
        self,
        preview: MappedGamePreview,
        initial_turn: Optional[int] = None,
        ai_overlay: Optional[AIMatchedPosition] = None,
        variation_node: Optional[JosekiVariationNode] = None,
    ) -> None:
        self.explorer_mode = False
        self.explorer_seq = []
        self.explorer_candidates = []
        self.preview_data = preview
        self.ai_overlay = ai_overlay
        self.variation_node = variation_node
        self.variation_mode = variation_node is not None
        self.preview_active = True
        target = preview.span.start_turn if initial_turn is None else initial_turn
        max_t = len(preview.board_states_user) - 1
        self.preview_turn = max(0, min(max_t, target))
        self._notify_changed()

    def show_explorer_state(
        self,
        preview: Optional[MappedGamePreview],
        turn: int,
        seq: List[SeqStep],
        candidates: List[CandidateContinuation],
        next_player: str,
        current_game_losses: Optional[Dict[Coord, Optional[Tuple[float, float]]]] = None,
        current_game_details: Optional[Dict[Coord, Optional[CandidateGameDetail]]] = None,
        max_loss: float = 2.0,
        hover_pv_len: int = 12,
    ) -> None:
        """Display a downloaded human game at `turn` with `seq` played out and game-count `candidates`."""
        self.variation_node = None
        self.variation_mode = False
        self.ai_overlay = None
        self.explorer_seq = list(seq)
        self.explorer_candidates = list(candidates)
        self.explorer_next_player = next_player
        self.explorer_current_game_details = dict(current_game_details) if current_game_details is not None else {}
        if current_game_losses is not None:
            self.explorer_current_game_losses = dict(current_game_losses)
        elif current_game_details is not None:
            self.explorer_current_game_losses = {
                c: (None if d is None else (d.step_loss, d.cumulative_loss)) for c, d in current_game_details.items()
            }
        else:
            self.explorer_current_game_losses = {}
        self.explorer_max_loss = float(max_loss)
        self.explorer_hover_pv_len = max(1, int(hover_pv_len))
        self.explorer_mode = True
        if preview is not None:
            self.preview_data = preview
            self.preview_active = True
            max_t = len(preview.board_states_user) - 1
            self.preview_turn = max(0, min(max_t, turn))
        else:
            self.preview_data = None
            self.preview_active = False
        self._notify_changed()

    def exit_explorer_mode(self) -> None:
        self.explorer_mode = False
        self.explorer_seq = []
        self.explorer_candidates = []
        self._notify_changed()

    def show_variation_node(self, node: Optional[JosekiVariationNode]) -> None:
        """Display an aggregated variation sequence directly on the user's pattern board."""
        self.preview_active = False
        self.preview_data = None
        self.ai_overlay = None
        self.variation_node = node
        self.variation_mode = node is not None
        self._notify_changed()

    def clear_variation_mode(self) -> None:
        self.variation_node = None
        self.variation_mode = False
        self._notify_changed()

    def step_preview(self, delta: int) -> None:
        if not self.preview_active or not self.preview_data:
            return
        max_t = len(self.preview_data.board_states_user) - 1
        self.preview_turn = max(0, min(max_t, int(self.preview_turn) + delta))
        self._notify_changed()

    def jump_preview_turn(self, turn: int) -> None:
        if not self.preview_active or not self.preview_data:
            return
        max_t = len(self.preview_data.board_states_user) - 1
        self.preview_turn = max(0, min(max_t, turn))
        self._notify_changed()

    def exit_preview(self) -> None:
        self.preview_active = False
        self.preview_data = None
        self.ai_overlay = None
        self.variation_node = None
        self.variation_mode = False
        self.explorer_mode = False
        self.explorer_seq = []
        self.explorer_candidates = []
        self._notify_changed()

    def _notify_changed(self) -> None:
        self._redraw_trigger()
        if self.on_state_changed:
            self.on_state_changed()

    # --- Coordinate conversions & mouse interaction ---

    def _update_geometry(self) -> None:
        # Match KaTrain's `BadukPanWidget` 19x19 geometry (`margins = [1.5, 0.75]`, `20.25` grid spaces)
        # pixel-for-pixel so the board never shifts when switching between Analysis and Joseki!
        w = round(float(self.width), 4)
        h = round(float(self.height), 4)
        grid_spaces = BOARD_SIZE - 1 + 1.5 + 0.75  # 20.25
        grid_sz = max(2.0, float(math.floor(min(w / grid_spaces, h / grid_spaces) + 0.1)))
        self._grid_step = grid_sz
        self._board_px = grid_spaces * grid_sz
        extra_x = round((w - self._board_px) / 2.0, 4)
        extra_y = round((h - self._board_px) / 2.0, 4)
        self._origin_x = round(float(self.x) + extra_x + math.floor(1.5 * grid_sz + 0.5), 4)
        self._origin_y = round(float(self.y) + extra_y + math.floor(1.5 * grid_sz + 0.5), 4)

    def drawn_board_rect(self) -> Tuple[float, float, float]:
        """`(x, y, side)` of the wooden board as drawn, which is a square centred inside this widget."""
        self._update_geometry()
        step = self._grid_step
        return (self._origin_x - 1.5 * step, self._origin_y - 1.5 * step, self._board_px)

    def _grid_to_px(self, gx: float, gy: float) -> Tuple[float, float]:
        return (self._origin_x + gx * self._grid_step, self._origin_y + gy * self._grid_step)

    def _px_to_closest_coord(self, px: float, py: float, max_dist_frac: float = 0.65) -> Optional[Coord]:
        if self._grid_step <= 1:
            return None
        fx = (px - self._origin_x) / self._grid_step
        fy = (py - self._origin_y) / self._grid_step
        ix = int(round(fx))
        iy = int(round(fy))
        if 0 <= ix < BOARD_SIZE and 0 <= iy < BOARD_SIZE:
            if max(abs(fx - ix), abs(fy - iy)) <= max_dist_frac:
                return (ix, iy)
        return None

    def _px_to_clamped_coord(self, px: float, py: float) -> Coord:
        fx = (px - self._origin_x) / max(1.0, self._grid_step)
        fy = (py - self._origin_y) / max(1.0, self._grid_step)
        ix = max(0, min(BOARD_SIZE - 1, int(round(fx))))
        iy = max(0, min(BOARD_SIZE - 1, int(round(fy))))
        return (ix, iy)

    def _on_mouse_pos(self, _window, pos) -> None:
        if not self.get_root_window():
            return
        lx, ly = self.to_widget(*pos)
        if not self.collide_point(lx, ly):
            if self._hover_coord is not None:
                self._hover_coord = None
                if self.explorer_mode and self.on_explorer_hover_coord is not None:
                    self.on_explorer_hover_coord(None)
                self._redraw_trigger()
            return
        coord = self._px_to_closest_coord(lx, ly, max_dist_frac=0.48)
        if coord != self._hover_coord:
            self._hover_coord = coord
            if self.explorer_mode and self.on_explorer_hover_coord is not None:
                self.on_explorer_hover_coord(coord)
            self._redraw_trigger()

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)

        if touch.is_mouse_scrolling:
            if self.preview_active:
                if touch.button == "scrollup":
                    self.step_preview(1)
                elif touch.button == "scrolldown":
                    self.step_preview(-1)
                return True
            return super().on_touch_down(touch)

        button = touch.button if "button" in touch.profile else "left"
        win = self.get_root_window()
        shift_held = "shift" in getattr(win, "modifiers", [])

        # Interactive Joseki Line Explorer (Tab 3): left-click plays a move, right-click unplaces!
        if self.explorer_mode and not shift_held:
            if button == "right":
                if self.on_explorer_step_back is not None:
                    self.on_explorer_step_back()
                return True
            if button == "left":
                coord = self._px_to_closest_coord(touch.x, touch.y)
                if coord is not None and self.on_explorer_move_clicked is not None:
                    self.on_explorer_move_clicked(coord)
                return True
            return True

        # Interactive Variation Tree clicking on the board (Checkpoint 3)
        if self.variation_mode and self.variation_node is not None and not shift_held:
            if button == "right":
                if self.variation_node.parent is not None and self.on_variation_node_selected is not None:
                    self.on_variation_node_selected(self.variation_node.parent)
                return True
            if button == "left":
                coord = self._px_to_closest_coord(touch.x, touch.y)
                if coord is not None and self.on_variation_node_selected is not None:
                    for child in self.variation_node.children.values():
                        if child.coord == coord:
                            self.on_variation_node_selected(child)
                            return True
            if self.preview_active:
                return True

        if self.preview_active:
            return True

        # Right-click erases a stone (or undoes last region box when in region mode)
        if button == "right":
            if self.tool_mode in ("region_add", "region_sub"):
                self.undo()
                return True
            coord = self._px_to_closest_coord(touch.x, touch.y)
            if coord is not None and self._board.color_at(*coord) is not None:
                self._board.set_stone(None, *coord)
                self._push_board_history()
            return True

        if button != "left":
            return True

        if self.tool_mode in ("region_add", "region_sub") or shift_held:
            c = self._px_to_clamped_coord(touch.x, touch.y)
            self._drag_subtract = self.tool_mode == "region_sub" and not shift_held
            self._drag_rect = (c[0], c[0], c[1], c[1])
            touch.grab(self)
            self._redraw_trigger()
            return True

        coord = self._px_to_closest_coord(touch.x, touch.y)
        if coord is None:
            return True

        x, y = coord
        existing = self._board.color_at(x, y)

        if self.tool_mode == "play":
            if existing is None:
                is_w = self.next_play_color == "W"
                try:
                    self._board.play_idx(is_w, y * BOARD_SIZE + x, strict=True)
                    self.next_play_color = "B" if is_w else "W"
                    self._push_board_history()
                except ValueError:
                    pass
        elif self.tool_mode == "black":
            new_col = None if existing == "B" else "B"
            self._board.set_stone(new_col, x, y)
            self._push_board_history()
        elif self.tool_mode == "white":
            new_col = None if existing == "W" else "W"
            self._board.set_stone(new_col, x, y)
            self._push_board_history()
        elif self.tool_mode == "erase":
            if existing is not None:
                self._board.set_stone(None, x, y)
                self._push_board_history()
            touch.grab(self)

        return True

    def on_touch_move(self, touch):
        if touch.grab_current is not self:
            return super().on_touch_move(touch)
        if self._drag_rect is not None:
            c = self._px_to_clamped_coord(touch.x, touch.y)
            self._drag_rect = (self._drag_rect[0], c[0], self._drag_rect[2], c[1])
            self._redraw_trigger()
            return True
        if self.tool_mode == "erase":
            coord = self._px_to_closest_coord(touch.x, touch.y)
            if coord is not None and self._board.color_at(*coord) is not None:
                self._board.set_stone(None, *coord)
                self._push_board_history()
            return True
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            if self._drag_rect is not None:
                rect = normalize_rect(*self._drag_rect)
                sub = self._drag_subtract
                self._drag_rect = None
                self.add_region_op(rect, subtract=sub)
            return True
        return super().on_touch_up(touch)

    # --- Rendering ---

    def _ensure_textures(self) -> None:
        if not self._window_bound and self.get_root_window() is not None:
            self.get_root_window().bind(mouse_pos=self._on_mouse_pos)
            self._window_bound = True
        if self._textures_loaded:
            return
        try:
            b_path = resource_find(Theme.BOARD_TEXTURE)
            if b_path:
                tex = CoreImage(b_path).texture
                tex.wrap = "repeat"
                self._board_tex = tex
            for col in ("B", "W"):
                s_path = resource_find(Theme.STONE_TEXTURE[col])
                if s_path:
                    self._stone_tex[col] = CoreImage(s_path, mipmap=True).texture
            self._textures_loaded = True
        except Exception:
            pass

    def _redraw(self, *_args) -> None:
        if self.width < 20 or self.height < 20:
            return
        self._ensure_textures()
        self._update_geometry()

        step = self._grid_step
        bx = self._origin_x - 1.5 * step
        by = self._origin_y - 1.5 * step

        self.canvas.clear()
        with self.canvas:
            # 1. Wooden goban background (matches BadukPanWidget.draw_board_background)
            if self._board_tex is not None:
                Color(*Theme.BOARD_COLOR_TINT)
                Rectangle(pos=(bx, by), size=(self._board_px, self._board_px), texture=self._board_tex)
            else:
                Color(0.85, 0.68, 0.40, 1.0)
                Rectangle(pos=(bx, by), size=(self._board_px, self._board_px))

            # 2. Highlighted mask fill (drawn underneath grid & stones so empty requirements are unmistakable)
            hl_op = max(0.0, min(1.0, float(self.highlight_opacity)))
            if self.mask_bb and hl_op > 0.005:
                Color(0.16, 0.62, 0.85, 0.24 * hl_op)
                for mx, my in bb_to_coords(self.mask_bb):
                    cx, cy = self._grid_to_px(mx, my)
                    Rectangle(pos=(cx - step * 0.5, cy - step * 0.5), size=(step, step))

            # 3. Grid lines & star points (matches BadukPanWidget.draw_lines / draw_star_points)
            Color(*Theme.LINE_COLOR)
            x0, y0 = self._grid_to_px(0, 0)
            x_end, y_end = self._grid_to_px(BOARD_SIZE - 1, BOARD_SIZE - 1)
            for i in range(BOARD_SIZE):
                gx, gy = self._grid_to_px(i, i)
                Line(points=[gx, y0, gx, y_end])
                Line(points=[x0, gy, x_end, gy])

            star_r = step * Theme.STARPOINT_SIZE
            for sx, sy in STAR_POINTS_19:
                cx, cy = self._grid_to_px(sx, sy)
                Ellipse(pos=(cx - star_r, cy - star_r), size=(star_r * 2, star_r * 2))

            # 4. Board coordinates (matches BadukPanWidget.draw_coordinates on bottom & left)
            font_px = max(8, int(round(step / 1.5)))
            if font_px != self._coord_tex_font_px:
                self._coord_tex_font_px = font_px
                self._coord_tex_col.clear()
                self._coord_tex_row.clear()
                for i in range(BOARD_SIZE):
                    col_lbl = CoreLabel(text=GTP_COLS[i], font_size=font_px, font_name="Roboto")
                    col_lbl.refresh()
                    self._coord_tex_col[i] = col_lbl.texture
                    row_lbl = CoreLabel(text=str(i + 1), font_size=font_px, font_name="Roboto")
                    row_lbl.refresh()
                    self._coord_tex_row[i] = row_lbl.texture
            Color(0.25, 0.25, 0.25, 1.0)
            coord_offset = round(step * 1.5 / 2.0, 4)
            cy_bot = y0 - coord_offset
            cx_left = x0 - coord_offset
            for i in range(BOARD_SIZE):
                ctex = self._coord_tex_col[i]
                gx, _ = self._grid_to_px(i, 0)
                Rectangle(pos=(gx - ctex.width / 2, cy_bot - ctex.height / 2), size=ctex.size, texture=ctex)

                rtex = self._coord_tex_row[i]
                _, gy = self._grid_to_px(0, i)
                Rectangle(pos=(cx_left - rtex.width / 2, gy - rtex.height / 2), size=rtex.size, texture=rtex)

            # 5. Stones
            var_seq: List[Tuple[str, Optional[Coord], str]] = []
            show_var_on_this_turn = False
            if self.preview_active and self.preview_data is not None:
                t = max(0, min(len(self.preview_data.board_states_user) - 1, int(self.preview_turn)))
                draw_b, draw_w = self.preview_data.board_states_user[t]
                fade_outside = False
                if self.explorer_mode and self.explorer_seq:
                    exp_board = FastBoard19(draw_b, draw_w)
                    for ep, (ex, ey) in self.explorer_seq:
                        try:
                            exp_board.play_idx(ep == "W", ey * BOARD_SIZE + ex, strict=False)
                        except Exception:
                            pass
                    draw_b, draw_w = exp_board.black, exp_board.white
                elif self.variation_node is not None and self.ai_overlay is not None and t == self.ai_overlay.turn:
                    draw_b, draw_w = self.variation_node.apply_to_bitboards(draw_b, draw_w)
                    var_seq = self.variation_node.sequence_from_root()
                    show_var_on_this_turn = True
            elif self.explorer_mode:
                exp_board = FastBoard19(self._board.black, self._board.white)
                for ep, (ex, ey) in self.explorer_seq:
                    try:
                        exp_board.play_idx(ep == "W", ey * BOARD_SIZE + ex, strict=False)
                    except Exception:
                        pass
                draw_b, draw_w = exp_board.black, exp_board.white
                fade_outside = self.mask_bb != 0
            elif self.variation_mode and self.variation_node is not None:
                draw_b, draw_w = self.variation_node.apply_to_bitboards(self._board.black, self._board.white)
                var_seq = self.variation_node.sequence_from_root()
                show_var_on_this_turn = True
                fade_outside = self.mask_bb != 0
            else:
                draw_b, draw_w = self._board.black, self._board.white
                fade_outside = self.mask_bb != 0

            stone_r = step * Theme.STONE_SIZE
            exp_seq_coords = {c for _p, c in self.explorer_seq} if self.explorer_mode else set()
            for col, bb in (("B", draw_b), ("W", draw_w)):
                tex = self._stone_tex.get(col)
                for sx, sy in bb_to_coords(bb):
                    in_mask = bool(self.mask_bb & BIT[sy * BOARD_SIZE + sx]) or ((sx, sy) in exp_seq_coords)
                    alpha = 0.50 if (fade_outside and not in_mask) else 1.0
                    cx, cy = self._grid_to_px(sx, sy)
                    if tex is not None:
                        Color(1, 1, 1, alpha)
                        Ellipse(
                            pos=(cx - stone_r, cy - stone_r),
                            size=(stone_r * 2, stone_r * 2),
                            texture=tex,
                        )
                    else:
                        if col == "B":
                            Color(0.08, 0.08, 0.08, alpha)
                        else:
                            Color(0.95, 0.95, 0.95, alpha)
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2))

            # 6. Preview mode last-move & next-local-move markers
            if self.preview_active and self.preview_data is not None:
                t = int(self.preview_turn)
                if 1 <= t <= len(self.preview_data.moves_user):
                    mv_col, mv_coord = self.preview_data.moves_user[t - 1]
                    if mv_coord is not None:
                        cx, cy = self._grid_to_px(*mv_coord)
                        if mv_col == "B":
                            Color(0.95, 0.95, 0.95, 0.95)
                        else:
                            Color(0.08, 0.08, 0.08, 0.95)
                        Line(circle=(cx, cy, stone_r * 0.45), width=max(1.4, dp(1.5)))

                # At end_turn of span, show next move played in the game as a B/W stone with an accent circle
                span = self.preview_data.span
                if (
                    not self.explorer_mode
                    and self.ai_overlay is None
                    and t == span.end_turn
                    and span.next_local_move is not None
                ):
                    nxt_col, nxt_coord = span.next_local_move
                    if nxt_coord is not None:
                        cx, cy = self._grid_to_px(*nxt_coord)
                        ntex = self._stone_tex.get(nxt_col)
                        if ntex is not None:
                            Color(1, 1, 1, 0.78)
                            Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=ntex)
                        else:
                            Color(*((0.08, 0.08, 0.08, 0.78) if nxt_col == "B" else (0.95, 0.95, 0.95, 0.78)))
                            Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2))
                        Color(0.98, 0.65, 0.15, 0.98)
                        Line(circle=(cx, cy, stone_r * 0.72), width=max(1.8, dp(2.2)))

                # AI Checkpoint-2 candidate move overlay: render as B/W stone + colored evaluation circle
                if self.ai_overlay is not None and not show_var_on_this_turn and t == self.ai_overlay.turn:
                    ai_pos = self.ai_overlay
                    ai_col = ai_pos.player_to_move
                    ai_tex = self._stone_tex.get(ai_col)
                    txt_rgba = (0.96, 0.96, 0.96, 1.0) if ai_col == "B" else (0.06, 0.06, 0.06, 1.0)

                    # Show global #1 tenuki move (if outside region) as faint B/W stone + magenta circle
                    glob_coord = gtp_to_coord(ai_pos.global_best_move)
                    if glob_coord is not None and not ai_pos.best_local_move.is_global_best:
                        gcx, gcy = self._grid_to_px(*glob_coord)
                        if ai_tex is not None:
                            Color(1, 1, 1, 0.55)
                            Ellipse(pos=(gcx - stone_r, gcy - stone_r), size=(stone_r * 2, stone_r * 2), texture=ai_tex)
                        Color(0.85, 0.35, 0.98, 0.98)
                        Line(circle=(gcx, gcy, stone_r * 0.78), width=max(1.8, dp(2.2)))

                    hovered_cand = None
                    for cand in reversed(ai_pos.local_candidates[:8]):
                        cx, cy = self._grid_to_px(*cand.coord)
                        is_best_local = cand.coord == ai_pos.best_local_move.coord

                        # 1. Draw the B or W stone showing which color AI is playing as
                        alpha_s = 0.90 if is_best_local else 0.74
                        if ai_tex is not None:
                            Color(1, 1, 1, alpha_s)
                            Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=ai_tex)
                        else:
                            Color(*((0.08, 0.08, 0.08, alpha_s) if ai_col == "B" else (0.95, 0.95, 0.95, alpha_s)))
                            Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2))

                        # 2. Draw colored evaluation circle on the stone
                        if cand.is_global_best:
                            ring_col = (0.12, 0.92, 0.48, 1.0)
                        elif cand.points_lost <= 0.5:
                            ring_col = (0.58, 0.92, 0.22, 1.0)
                        elif cand.points_lost <= 1.5:
                            ring_col = (0.98, 0.84, 0.16, 1.0)
                        else:
                            ring_col = (0.98, 0.48, 0.16, 1.0)
                        Color(*ring_col)
                        ring_r = stone_r * (0.78 if is_best_local else 0.68)
                        Line(circle=(cx, cy, ring_r), width=max(2.0, dp(2.5 if is_best_local else 1.9)))

                        # 3. Point-loss / TOP label in contrasting stone text color
                        txt = "TOP" if cand.is_global_best else f"-{max(0.0, cand.points_lost):.1f}"
                        clbl = CoreLabel(text=txt, font_size=max(8, int(step * 0.28)), bold=True)
                        clbl.refresh()
                        Color(*txt_rgba)
                        Rectangle(
                            pos=(cx - clbl.texture.width / 2, cy - clbl.texture.height / 2),
                            size=clbl.texture.size,
                            texture=clbl.texture,
                        )
                        if self._hover_coord == cand.coord:
                            hovered_cand = cand

                    # Render numbered PV stones on hover over a local candidate
                    if hovered_cand is not None and len(hovered_cand.pv) > 1:
                        pv_col = ai_pos.player_to_move
                        seen_pv = set()
                        for step_i, pv_gtp in enumerate(hovered_cand.pv[:10], start=1):
                            pvc = gtp_to_coord(pv_gtp)
                            if pvc is not None and pvc not in seen_pv:
                                seen_pv.add(pvc)
                                px, py = self._grid_to_px(*pvc)
                                tex = self._stone_tex.get(pv_col)
                                if tex is not None:
                                    Color(1, 1, 1, 0.92)
                                    Ellipse(
                                        pos=(px - stone_r, py - stone_r), size=(stone_r * 2, stone_r * 2), texture=tex
                                    )
                                nlbl = CoreLabel(text=str(step_i), font_size=max(9, int(step * 0.42)), bold=True)
                                nlbl.refresh()
                                Color(*((0.95, 0.95, 0.95, 1.0) if pv_col == "B" else (0.08, 0.08, 0.08, 1.0)))
                                Rectangle(
                                    pos=(px - nlbl.texture.width / 2, py - nlbl.texture.height / 2),
                                    size=nlbl.texture.size,
                                    texture=nlbl.texture,
                                )
                            pv_col = "W" if pv_col == "B" else "B"

            # 6b. Checkpoint-3 Variation Tree numbered stones & clickable next-move child stones
            if show_var_on_this_turn and self.variation_node is not None:
                final_occ_b, final_occ_w = draw_b, draw_w
                for step_num, (v_col, v_coord, _v_gtp) in enumerate(var_seq, start=1):
                    if v_coord is None:
                        continue
                    bit = BIT[v_coord[1] * BOARD_SIZE + v_coord[0]]
                    if not ((final_occ_b | final_occ_w) & bit):
                        continue
                    cx, cy = self._grid_to_px(*v_coord)
                    nlbl = CoreLabel(text=str(step_num), font_size=max(9, int(step * 0.42)), bold=True)
                    nlbl.refresh()
                    Color(*((0.96, 0.96, 0.96, 1.0) if v_col == "B" else (0.06, 0.06, 0.06, 1.0)))
                    Rectangle(
                        pos=(cx - nlbl.texture.width / 2, cy - nlbl.texture.height / 2),
                        size=nlbl.texture.size,
                        texture=nlbl.texture,
                    )

                child_nodes = [c for c in self.variation_node.children.values() if c.coord is not None]
                for idx_c, child in enumerate(reversed(child_nodes[:8])):
                    if child.coord is None or child.player is None:
                        continue
                    cx, cy = self._grid_to_px(*child.coord)
                    is_main_child = idx_c == len(child_nodes[:8]) - 1
                    ctex = self._stone_tex.get(child.player)
                    alpha_c = 0.88 if is_main_child else 0.72
                    if ctex is not None:
                        Color(1, 1, 1, alpha_c)
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=ctex)
                    else:
                        Color(*((0.08, 0.08, 0.08, alpha_c) if child.player == "B" else (0.95, 0.95, 0.95, alpha_c)))
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2))

                    if child.avg_points_lost <= 0.1:
                        Color(0.12, 0.92, 0.48, 1.0)
                    elif child.avg_points_lost <= 0.5:
                        Color(0.58, 0.92, 0.22, 1.0)
                    else:
                        Color(0.98, 0.84, 0.16, 1.0)
                    Line(
                        circle=(cx, cy, stone_r * (0.78 if is_main_child else 0.68)),
                        width=max(2.0, dp(2.4 if is_main_child else 1.8)),
                    )
                    clbl = CoreLabel(text=f"{child.unique_games_count}g", font_size=max(8, int(step * 0.29)), bold=True)
                    clbl.refresh()
                    Color(*((0.96, 0.96, 0.96, 1.0) if child.player == "B" else (0.06, 0.06, 0.06, 1.0)))
                    Rectangle(
                        pos=(cx - clbl.texture.width / 2, cy - clbl.texture.height / 2),
                        size=clbl.texture.size,
                        texture=clbl.texture,
                    )

            # 6c. Explorer Mode: numbered sequence stones (hidden while hovering a PV!) + candidate stones!
            if self.explorer_mode:
                final_occ = draw_b | draw_w
                cand_coords = set()
                visible_cands = [c for c in self.explorer_candidates if c.surviving_games > 0 or not c.fully_evaluated]
                shown_cands = visible_cands[:12]

                # Check if cursor is hovering a VIABLE candidate stone to preview its per-game variation branch (PV)!
                hovered_pv_steps: List[Tuple[str, Coord]] = []
                hovered_viable_coord: Optional[Coord] = None
                if self._hover_coord is not None:
                    for c_chk in shown_cands:
                        if c_chk.coord == self._hover_coord:
                            det_h = self.explorer_current_game_details.get(c_chk.coord)
                            loss_h = self.explorer_current_game_losses.get(c_chk.coord)
                            cum_h = det_h.cumulative_loss if det_h is not None else (loss_h[1] if loss_h else None)
                            if cum_h is not None and cum_h <= self.explorer_max_loss:
                                pv_c = det_h.pv_coords if (det_h is not None and det_h.pv_coords) else (c_chk.coord,)
                                if len(pv_c) >= 1:
                                    hovered_viable_coord = c_chk.coord
                                    pv_board = FastBoard19(draw_b, draw_w)
                                    cur_pl = c_chk.player
                                    max_hpv = max(1, int(self.explorer_hover_pv_len))
                                    for pvc in pv_c[:max_hpv]:
                                        try:
                                            pv_board.play_idx(cur_pl == "W", pvc[1] * BOARD_SIZE + pvc[0], strict=True)
                                            hovered_pv_steps.append((cur_pl, pvc))
                                            cur_pl = "W" if cur_pl == "B" else "B"
                                        except ValueError:
                                            break
                            break

                # Only draw joseki-line numbers when NOT hovering a candidate's variation branch,
                # so hover variation numbers `1..N` never duplicate joseki-line numbers!
                if not hovered_pv_steps:
                    for step_num, (e_col, e_coord) in enumerate(self.explorer_seq, start=1):
                        bit = BIT[e_coord[1] * BOARD_SIZE + e_coord[0]]
                        if not (final_occ & bit):
                            continue
                        cx, cy = self._grid_to_px(*e_coord)
                        nlbl = CoreLabel(text=str(step_num), font_size=max(9, int(step * 0.42)), bold=True)
                        nlbl.refresh()
                        Color(*((0.96, 0.96, 0.96, 1.0) if e_col == "B" else (0.06, 0.06, 0.06, 1.0)))
                        Rectangle(
                            pos=(cx - nlbl.texture.width / 2, cy - nlbl.texture.height / 2),
                            size=nlbl.texture.size,
                            texture=nlbl.texture,
                        )

                pv_occupied_coords = {pvc for _pl, pvc in hovered_pv_steps}

                for idx_c, cand in enumerate(reversed(shown_cands)):
                    if final_occ & BIT[cand.coord[1] * BOARD_SIZE + cand.coord[0]]:
                        continue
                    cand_coords.add(cand.coord)
                    # Hide underlying candidate markers where the active hover PV branch places numbered stones
                    if hovered_pv_steps and cand.coord in pv_occupied_coords:
                        continue

                    cx, cy = self._grid_to_px(*cand.coord)
                    is_top = idx_c == len(shown_cands) - 1
                    ctex = self._stone_tex.get(cand.player)
                    alpha_c = 0.45 if hovered_pv_steps else (0.88 if is_top else 0.76)
                    if ctex is not None:
                        Color(1, 1, 1, alpha_c)
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=ctex)
                    else:
                        Color(*((0.08, 0.08, 0.08, alpha_c) if cand.player == "B" else (0.95, 0.95, 0.95, alpha_c)))
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2))

                    # Ring color shows move viability on the CURRENTLY DISPLAYED game;
                    # labels show surviving game count (top) AND exact points lost in this game (bottom)!
                    loss_pair = self.explorer_current_game_losses.get(cand.coord)
                    is_viable_here = False
                    step_loss_val: Optional[float] = None
                    if loss_pair is None:
                        Color(0.35, 0.80, 0.98, 0.95)
                    else:
                        step_loss_here, cum_loss_here = loss_pair
                        if math.isfinite(step_loss_here):
                            step_loss_val = max(0.0, float(step_loss_here))
                        if cum_loss_here > self.explorer_max_loss:
                            Color(0.96, 0.26, 0.26, 1.0)
                        elif step_loss_here <= 0.50:
                            is_viable_here = True
                            Color(0.12, 0.92, 0.48, 1.0)
                        elif step_loss_here <= 1.25:
                            is_viable_here = True
                            Color(0.62, 0.92, 0.20, 1.0)
                        else:
                            is_viable_here = True
                            Color(0.98, 0.78, 0.14, 1.0)
                    Line(
                        circle=(cx, cy, stone_r * (0.88 if (is_top or is_viable_here) else 0.82)),
                        width=max(1.8, dp(2.2 if (is_top or is_viable_here) else 1.7)),
                    )

                    # Always show clean integer game count without trailing '..' / '...', sized to fit 3+ digits!
                    count_txt = str(cand.surviving_games)
                    txt_col = (0.96, 0.96, 0.96, 1.0) if cand.player == "B" else (0.06, 0.06, 0.06, 1.0)
                    Color(*txt_col)
                    max_txt_w = stone_r * 1.48
                    n_digits = len(count_txt)

                    if step_loss_val is not None:
                        cnt_scale = 0.29 if n_digits <= 2 else (0.24 if n_digits == 3 else 0.19)
                        cnt_px = max(7, int(round(step * cnt_scale)))
                        top_lbl = CoreLabel(text=count_txt, font_size=cnt_px, bold=True)
                        top_lbl.refresh()
                        if top_lbl.texture.width > max_txt_w and cnt_px > 7:
                            cnt_px = max(7, int(cnt_px * max_txt_w / max(1.0, top_lbl.texture.width)))
                            top_lbl = CoreLabel(text=count_txt, font_size=cnt_px, bold=True)
                            top_lbl.refresh()

                        loss_str = "0.0" if step_loss_val < 0.05 else f"-{step_loss_val:.1f}"
                        loss_px = max(6, int(round(step * (0.21 if len(loss_str) <= 4 else 0.18))))
                        bot_lbl = CoreLabel(text=loss_str, font_size=loss_px, bold=True)
                        bot_lbl.refresh()
                        if bot_lbl.texture.width > max_txt_w * 0.94 and loss_px > 6:
                            loss_px = max(6, int(loss_px * (max_txt_w * 0.94) / max(1.0, bot_lbl.texture.width)))
                            bot_lbl = CoreLabel(text=loss_str, font_size=loss_px, bold=True)
                            bot_lbl.refresh()

                        th = top_lbl.texture.height
                        bh = bot_lbl.texture.height
                        gap = -max(1.0, step * 0.04)
                        total_h = th + bh + gap
                        y_base = cy - total_h / 2.0
                        Rectangle(
                            pos=(cx - bot_lbl.texture.width / 2, y_base),
                            size=bot_lbl.texture.size,
                            texture=bot_lbl.texture,
                        )
                        Rectangle(
                            pos=(cx - top_lbl.texture.width / 2, y_base + bh + gap),
                            size=top_lbl.texture.size,
                            texture=top_lbl.texture,
                        )
                    else:
                        cnt_scale = 0.35 if n_digits <= 2 else (0.28 if n_digits == 3 else 0.22)
                        cnt_px = max(8, int(round(step * cnt_scale)))
                        clbl = CoreLabel(text=count_txt, font_size=cnt_px, bold=True)
                        clbl.refresh()
                        if clbl.texture.width > max_txt_w and cnt_px > 8:
                            cnt_px = max(8, int(cnt_px * max_txt_w / max(1.0, clbl.texture.width)))
                            clbl = CoreLabel(text=count_txt, font_size=cnt_px, bold=True)
                            clbl.refresh()
                        Rectangle(
                            pos=(cx - clbl.texture.width / 2, cy - clbl.texture.height / 2),
                            size=clbl.texture.size,
                            texture=clbl.texture,
                        )

                # Draw numbered per-game variation branch (`1, 2, 3, ...`) when hovering a viable candidate!
                if hovered_pv_steps:
                    seen_pv_coords = set()
                    for pv_i, (pv_col, pv_coord) in enumerate(hovered_pv_steps, start=1):
                        if pv_coord in seen_pv_coords:
                            continue
                        seen_pv_coords.add(pv_coord)
                        px, py = self._grid_to_px(*pv_coord)
                        ptex = self._stone_tex.get(pv_col)
                        if ptex is not None:
                            Color(1, 1, 1, 0.94)
                            Ellipse(pos=(px - stone_r, py - stone_r), size=(stone_r * 2, stone_r * 2), texture=ptex)
                        else:
                            Color(*((0.08, 0.08, 0.08, 0.94) if pv_col == "B" else (0.95, 0.95, 0.95, 0.94)))
                            Ellipse(pos=(px - stone_r, py - stone_r), size=(stone_r * 2, stone_r * 2))
                        if pv_coord == hovered_viable_coord:
                            Color(0.12, 0.92, 0.48, 1.0)
                            Line(circle=(px, py, stone_r * 0.82), width=max(2.2, dp(2.5)))
                        nlbl = CoreLabel(text=str(pv_i), font_size=max(9, int(step * 0.42)), bold=True)
                        nlbl.refresh()
                        Color(*((0.96, 0.96, 0.96, 1.0) if pv_col == "B" else (0.06, 0.06, 0.06, 1.0)))
                        Rectangle(
                            pos=(px - nlbl.texture.width / 2, py - nlbl.texture.height / 2),
                            size=nlbl.texture.size,
                            texture=nlbl.texture,
                        )

                # Faint hover stone so user sees they can test any local move (or any follow-up move)
                if self._hover_coord is not None and self._hover_coord not in cand_coords:
                    hx, hy = self._hover_coord
                    hbit = BIT[hy * BOARD_SIZE + hx]
                    if (bool(self.mask_bb & hbit) or bool(self.explorer_seq)) and not (final_occ & hbit):
                        htex = self._stone_tex.get(self.explorer_next_player)
                        cx, cy = self._grid_to_px(hx, hy)
                        if htex is not None:
                            Color(1, 1, 1, 0.40)
                            Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=htex)

            # 7. Hover ghost in Pattern Setup mode
            if (
                not self.preview_active
                and not self.variation_mode
                and not self.explorer_mode
                and self._hover_coord is not None
            ):
                hx, hy = self._hover_coord
                if self.tool_mode in ("play", "black", "white") and self._board.color_at(hx, hy) is None:
                    gcol = (
                        self.next_play_color
                        if self.tool_mode == "play"
                        else ("B" if self.tool_mode == "black" else "W")
                    )
                    tex = self._stone_tex.get(gcol)
                    cx, cy = self._grid_to_px(hx, hy)
                    if tex is not None:
                        Color(1, 1, 1, 0.45)
                        Ellipse(pos=(cx - stone_r, cy - stone_r), size=(stone_r * 2, stone_r * 2), texture=tex)

            # 8. Unified outer contour of the composite highlight region
            if self.mask_bb and hl_op > 0.005:
                Color(0.20, 0.85, 0.98, 0.98 * hl_op)
                border_w = max(1.0, dp(1.2 + 0.8 * hl_op))
                for x1, y1, x2, y2 in compute_mask_boundary_segments(self.mask_bb):
                    px1, py1 = self._grid_to_px(x1, y1)
                    px2, py2 = self._grid_to_px(x2, y2)
                    Line(points=[px1, py1, px2, py2], width=border_w, cap="square")

            # 9. Active rubber-band drag rectangle
            if self._drag_rect is not None:
                xmin, xmax, ymin, ymax = normalize_rect(*self._drag_rect)
                px1, py1 = self._grid_to_px(xmin - 0.5, ymin - 0.5)
                px2, py2 = self._grid_to_px(xmax + 0.5, ymax + 0.5)
                if self._drag_subtract:
                    Color(0.95, 0.30, 0.25, 0.28)
                else:
                    Color(0.20, 0.85, 0.55, 0.25)
                Rectangle(pos=(px1, py1), size=(px2 - px1, py2 - py1))
                if self._drag_subtract:
                    Color(0.95, 0.35, 0.30, 0.95)
                else:
                    Color(0.25, 0.95, 0.65, 0.95)
                Line(rectangle=(px1, py1, px2 - px1, py2 - py1), width=max(1.5, dp(1.8)))
