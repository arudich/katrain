"""Self-contained UI view for the Deep Joseki Teacher extension (Checkpoints 1 & 2)."""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kivy.clock import Clock
from kivy.lang import Builder
from kivy.metrics import dp, sp
from kivy.properties import BooleanProperty, NumericProperty, ObjectProperty, StringProperty
from kivy.uix.anchorlayout import AnchorLayout
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.popup import Popup
from kivy.uix.recycleview.views import RecycleDataViewBehavior
from kivy.uix.screenmanager import NoTransition, Screen
from kivy.uix.scrollview import ScrollView
from kivy.uix.slider import Slider  # noqa: F401
from kivy.uix.textinput import TextInput
from kivy.uix.widget import Widget
from pysgf import Move

from katrain.core.constants import MODE_ANALYZE, MODE_PLAY
from katrain.core.game import KaTrainSGF
from katrain.core.game_node import GameNode
from katrain.core.lang import i18n
from katrain.gui.theme import Theme
from katrain.gui.widgets.base import BGBoxLayout, LeftButtonBehavior
from katrain.gui.widgets.buttons import AutoSizedRectangleButton
from katrain.joseki.board_widget import JosekiBoardWidget  # noqa: F401
from katrain.joseki.dataset import (
    BuiltinDatasetPack,
    JosekiDatasetCollection,
    MatchSpan,
    download_builtin_pack,
)
from katrain.joseki.explorer import (
    ExplorerParams,
    ExplorerSnapshot,
    JosekiEvalCache,
    JosekiExplorerSession,
    MatchedExplorerGame,
)
from katrain.joseki.ranks import (
    MAX_RANK_VAL,
    MIN_RANK_VAL,
    RANK_PRESETS,
    RankFilter,
    format_rank_val,
    parse_flexible_rank_input,
    rank_val_to_num_and_tier,
)
from katrain.joseki.save_state import (
    SAVE_EXTENSION,
    JosekiSaveStore,
    PatternSpec,
    SaveStateSummary,
    default_saves_dir,
    list_save_states,
    suggest_save_title,
)
from katrain.joseki.sorting import (
    JosekiSortConfig,
    best_turn_in_span,
    sort_explorer_games,
    sort_pattern_spans,
)
from katrain.joseki.symmetry import BOARD_SIZE, bb_to_coords, coord_to_gtp


class JosekiProgressBar(Widget):
    """Clean themed progress bar replacing raw X/Y fraction text."""

    value = NumericProperty(0.0)
    max = NumericProperty(1.0)
    bar_h = NumericProperty(10.0)  # bar thickness in dp
    tooltip_text = StringProperty("")


class JosekiBarRow(AnchorLayout):
    """One of the rows that take turns in the bar above the board (pattern tools / keys over a game).

    Only one is shown at a time, and the hidden one still lies over the same stretch of the bar. Kivy
    keeps delivering clicks to hidden and disabled widgets, so a hidden row would swallow clicks meant
    for the visible one (this is what stopped `Clear Box` from working). A hidden row ignores touches.
    """

    def on_touch_down(self, touch):
        return False if self.opacity <= 0 else super().on_touch_down(touch)

    def on_touch_move(self, touch):
        return False if self.opacity <= 0 else super().on_touch_move(touch)

    def on_touch_up(self, touch):
        return False if self.opacity <= 0 else super().on_touch_up(touch)


class JosekiTimeline(Widget):
    """Clickable, draggable bar over every turn of the game on screen.

    The handle marks the turn being shown. Turns where the current joseki line has been checked are
    coloured as results arrive: bright where the line works, dark red where it does not, grey while
    still being checked. Turns outside the stretch where the pattern fits are left dark.
    """

    total_turns = NumericProperty(1)
    value = NumericProperty(0)
    tooltip_text = StringProperty("")

    __events__ = ("on_seek",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.turn_status: Dict[int, str] = {}
        self._redraw = Clock.create_trigger(self._draw, -1)
        self.bind(pos=self._redraw, size=self._redraw, total_turns=self._redraw, value=self._redraw)

    def on_seek(self, _turn: int) -> None:
        pass

    def set_status(self, status: Dict[int, str]) -> None:
        if status != self.turn_status:
            self.turn_status = dict(status)
            self._redraw()

    def _bar(self) -> Tuple[float, float, float, float]:
        pad = dp(7)
        h = dp(12)
        return (self.x + pad, self.center_y - h / 2, max(1.0, self.width - 2 * pad), h)

    def _x_for(self, turn: float) -> float:
        bx, _by, bw_, _bh = self._bar()
        return bx + bw_ * max(0.0, min(1.0, turn / max(1.0, float(self.total_turns))))

    def turn_at(self, x: float) -> int:
        bx, _by, bw_, _bh = self._bar()
        frac = max(0.0, min(1.0, (x - bx) / bw_))
        return int(round(frac * max(1.0, float(self.total_turns))))

    def _draw(self, *_args) -> None:
        from kivy.graphics import Color, Line, Rectangle, RoundedRectangle

        self.canvas.clear()
        if self.width <= 2 or self.opacity <= 0:
            return
        bx, by, bw_, bh = self._bar()
        colours = {
            "ok": Theme.PLAY_ANALYZE_TAB_COLOR,
            "fail": [0.45, 0.17, 0.17, 1],
            "pending": [0.42, 0.45, 0.5, 1],
        }
        with self.canvas:
            Color(*Theme.BACKGROUND_COLOR)
            RoundedRectangle(pos=(bx, by), size=(bw_, bh), radius=[dp(3)])
            # Each checked turn also covers the opponent's reply turn after it, so stretches read as solid.
            for turn in sorted(self.turn_status):
                x0 = self._x_for(turn - 0.5)
                x1 = self._x_for(turn + 1.5)
                Color(*colours.get(self.turn_status[turn], colours["pending"]))
                Rectangle(pos=(x0, by), size=(max(1.0, x1 - x0), bh))
            Color(*Theme.BUTTON_BORDER_COLOR)
            Line(rounded_rectangle=(bx, by, bw_, bh, dp(3)), width=1)
            hx = self._x_for(self.value)
            Color(*Theme.BOX_BACKGROUND_COLOR)
            RoundedRectangle(pos=(hx - dp(4.5), by - dp(4.5)), size=(dp(9), bh + dp(9)), radius=[dp(3)])
            Color(*Theme.TEXT_COLOR)
            RoundedRectangle(pos=(hx - dp(3), by - dp(3)), size=(dp(6), bh + dp(6)), radius=[dp(2)])

    def _seek(self, touch) -> None:
        turn = self.turn_at(touch.x)
        if turn != int(self.value):
            self.value = turn
        self.dispatch("on_seek", turn)

    def on_touch_down(self, touch):
        if self.disabled or self.opacity <= 0 or not self.collide_point(*touch.pos):
            return False
        if getattr(touch, "is_mouse_scrolling", False):
            return False
        touch.grab(self)
        self._seek(touch)
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is self:
            self._seek(touch)
            return True
        return False

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            return True
        return False


class JosekiMatchRow(RecycleDataViewBehavior, LeftButtonBehavior, BGBoxLayout):
    """Virtualized row in the matched-games, AI-matches, or variation-tree RecycleViews."""

    match_index = NumericProperty(0)
    summary_text = StringProperty("")
    selected = BooleanProperty(False)
    row_kind = StringProperty("pattern")  # "pattern", "ai", "tree_node", "tree_game"
    owner = ObjectProperty(None, allownone=True)

    def refresh_view_attrs(self, rv, index, data):
        self.match_index = data.get("match_index", index)
        self.summary_text = data.get("summary_text", "")
        self.selected = data.get("selected", False)
        self.row_kind = data.get("row_kind", "pattern")
        self.owner = data.get("owner")
        return super().refresh_view_attrs(rv, index, data)

    def on_left_release(self):
        if self.owner is not None:
            idx = int(self.match_index)
            if self.row_kind == "tree_game":
                self.owner.select_tree_game_index(idx)
            else:
                self.owner.select_match_index(idx)


_JOSEKI_KV_LOADED = False

_JOSEKI_KV = """
#:import i18n katrain.core.lang.i18n
#:import Theme katrain.gui.theme.Theme
#:import NoTransition kivy.uix.screenmanager.NoTransition
#:import ScrollEffect kivy.effects.scroll.ScrollEffect
#:set CP_SPACING Theme.CP_SPACING
#:set CP_PADDING Theme.CP_PADDING
#:set EPSILON 1e-9

<JosekiSectionCard@BGBoxLayout>:
    orientation: 'vertical'
    background_color: Theme.BOX_BACKGROUND_COLOR
    outline_color: Theme.BUTTON_INACTIVE_COLOR
    outline_width: 1
    background_radius: dp(4)
    padding: [CP_PADDING * 1.5, CP_PADDING, CP_PADDING * 1.5, CP_PADDING]
    spacing: CP_SPACING

<JosekiToolButton@AutoSizedRectangleToggleButton>:
    ripple_alpha: 0
    size_hint_y: None
    height: dp(30)
    padding_x: dp(10)
    _font_size: sp(12.5)
    group: 'joseki_board_tool'
    allow_no_selection: False
    inactive_outline_color: Theme.BUTTON_BORDER_COLOR
    active_outline_color: Theme.PLAY_ANALYZE_TAB_COLOR
    inactive_background_color: Theme.BACKGROUND_COLOR
    active_background_color: Theme.PLAY_ANALYZE_TAB_COLOR
    text_color: Theme.BOX_BACKGROUND_COLOR if self.state == 'down' else Theme.TEXT_COLOR

# `ks` is a size multiplier: the keys shown above a game grow to fill the bar.
<JosekiKeyCap@Widget>:
    dx: -1
    dy: 0
    ks: 1
    size_hint: None, None
    size: dp(24) * self.ks, dp(20) * self.ks
    pos_hint: {'center_y': 0.5}
    canvas.after:
        Color:
            rgba: Theme.TEXT_COLOR
        Line:
            points: [self.center_x - self.dx * dp(6) * self.ks, self.center_y - self.dy * dp(5) * self.ks, self.center_x + self.dx * dp(6) * self.ks, self.center_y + self.dy * dp(5) * self.ks]
            width: dp(1.1) * max(1, self.ks * 0.9)
        Line:
            points: [self.center_x + self.dx * dp(1.5) * self.ks - self.dy * dp(4.5) * self.ks, self.center_y + self.dy * dp(0.5) * self.ks + self.dx * dp(4.5) * self.ks, self.center_x + self.dx * dp(6) * self.ks, self.center_y + self.dy * dp(5) * self.ks, self.center_x + self.dx * dp(1.5) * self.ks + self.dy * dp(4.5) * self.ks, self.center_y + self.dy * dp(0.5) * self.ks - self.dx * dp(4.5) * self.ks]
            width: dp(1.1) * max(1, self.ks * 0.9)
    canvas.before:
        Color:
            rgba: Theme.BOX_BACKGROUND_COLOR
        RoundedRectangle:
            pos: self.pos
            size: self.size
            radius: [dp(4)]
        Color:
            rgba: Theme.BUTTON_BORDER_COLOR
        Line:
            rounded_rectangle: (self.x, self.y, self.width, self.height, dp(4))
            width: 1

<JosekiTextKeyCap@Label>:
    tooltip_text: ''
    ks: 1
    size_hint: None, None
    size: dp(46) * self.ks, dp(20) * self.ks
    pos_hint: {'center_y': 0.5}
    font_size: sp(11) * self.ks
    color: Theme.TEXT_COLOR
    canvas.before:
        Color:
            rgba: Theme.BOX_BACKGROUND_COLOR
        RoundedRectangle:
            pos: self.pos
            size: self.size
            radius: [dp(4)]
        Color:
            rgba: Theme.BUTTON_BORDER_COLOR
        Line:
            rounded_rectangle: (self.x, self.y, self.width, self.height, dp(4))
            width: 1

<JosekiDisclosure@Widget>:
    opened: True
    size_hint: None, None
    size: dp(14), dp(20)
    pos_hint: {'center_y': 0.5}
    canvas:
        Color:
            rgba: Theme.TEXT_COLOR
        Triangle:
            points: ([self.center_x - dp(5), self.center_y + dp(3), self.center_x + dp(5), self.center_y + dp(3), self.center_x, self.center_y - dp(4)] if self.opened else [self.center_x - dp(3), self.center_y + dp(5), self.center_x - dp(3), self.center_y - dp(5), self.center_x + dp(4), self.center_y])

<JosekiSortRowLabel@Label>:
    size_hint_x: None
    width: dp(64)
    font_size: sp(12)
    color: Theme.TEXT_COLOR
    text_size: self.size
    halign: 'left'
    valign: 'middle'

<JosekiKeyDivider@Widget>:
    ks: 1
    size_hint: None, None
    size: dp(11) * self.ks, dp(22) * self.ks
    pos_hint: {'center_y': 0.5}
    canvas:
        Color:
            rgba: Theme.BUTTON_BORDER_COLOR
        Line:
            points: [self.center_x, self.y, self.center_x, self.top]
            width: 1

<JosekiKeyHint@Label>:
    tooltip_text: ''
    ks: 1
    size_hint_x: None
    width: self.texture_size[0]
    font_size: sp(11.5) * self.ks
    color: Theme.MENU_ITEM_SHORTCUT_COLOR

<JosekiStageTabButton@SizedRectangleButton>:
    ripple_alpha: 0
    is_active: False
    tooltip_text: ''
    background_color: Theme.LIGHTER_BACKGROUND_COLOR if self.is_active else Theme.BOX_BACKGROUND_COLOR
    outline_color: Theme.PLAY_ANALYZE_TAB_COLOR if self.is_active else Theme.BUTTON_INACTIVE_COLOR
    outline_width: 1.5
    background_radius: dp(4)
    size_hint: 1, 1
    _font_size: sp(13)

<JosekiChoiceChip@AutoSizedRectangleButton>:
    ripple_alpha: 0
    is_active: False
    tooltip_text: ''
    size_hint_y: None
    height: dp(25)
    padding_x: dp(8)
    _font_size: sp(11.5)
    background_color: Theme.LIGHTER_BACKGROUND_COLOR if self.is_active else Theme.BACKGROUND_COLOR
    outline_color: Theme.PLAY_ANALYZE_TAB_COLOR if self.is_active else Theme.BUTTON_INACTIVE_COLOR
    outline_width: 1.2

<JosekiActionButton@AutoSizedRoundedRectangleButton>:
    tooltip_text: ''
    size_hint_y: None
    height: dp(30)
    padding_x: dp(12)
    _font_size: sp(12)

<JosekiPresetButton@SizedRoundedRectangleButton>:
    tooltip_text: ''
    size_hint: 0.2, None
    height: dp(26)
    _font_size: sp(11)

<JosekiParamInput@TextInput>:
    tooltip_text: ''
    multiline: False
    write_tab: False
    size_hint_y: None
    height: dp(26)
    padding: [dp(5), dp(4), dp(5), dp(2)]
    font_size: sp(12)
    foreground_color: Theme.TEXT_COLOR
    background_normal: ''
    background_active: ''
    background_color: Theme.BACKGROUND_COLOR
    cursor_color: Theme.PLAY_ANALYZE_TAB_COLOR

<JosekiParamLabel@Label>:
    tooltip_text: ''
    font_size: sp(11.5)
    color: Theme.TEXT_COLOR
    text_size: self.size
    halign: 'right'
    valign: 'middle'

<JosekiSmallToggle@AutoSizedRectangleToggleButton>:
    ripple_alpha: 0
    tooltip_text: ''
    size_hint_y: None
    height: dp(25)
    padding_x: dp(7)
    _font_size: sp(11)

<JosekiProgressBar>:
    canvas:
        Color:
            rgba: Theme.BACKGROUND_COLOR
        RoundedRectangle:
            pos: self.x, self.center_y - dp(self.bar_h) / 2
            size: self.width, dp(self.bar_h)
            radius: [dp(min(4, self.bar_h / 2))]
        Color:
            rgba: Theme.BUTTON_INACTIVE_COLOR
        Line:
            rounded_rectangle: (self.x, self.center_y - dp(self.bar_h) / 2, self.width, dp(self.bar_h), dp(min(4, self.bar_h / 2)))
            width: 1
        Color:
            rgba: Theme.PLAY_ANALYZE_TAB_COLOR if self.value > 0.002 else (0, 0, 0, 0)
        RoundedRectangle:
            pos: self.x, self.center_y - dp(self.bar_h) / 2
            size: max(dp(min(4, self.bar_h / 2)), self.width * min(1.0, max(0.0, self.value / max(1e-6, self.max)))) if self.value > 0.002 else 0, dp(self.bar_h)
            radius: [dp(min(4, self.bar_h / 2))]

<JosekiMatchRow>:
    orientation: 'horizontal'
    size_hint_y: None
    height: dp(34)
    padding: [dp(8), dp(2), dp(8), dp(2)]
    background_color: Theme.LIGHTER_BACKGROUND_COLOR if root.selected else Theme.BOX_BACKGROUND_COLOR
    outline_color: Theme.PLAY_ANALYZE_TAB_COLOR if root.selected else Theme.BACKGROUND_COLOR
    outline_width: 1
    Label:
        text: root.summary_text
        font_size: sp(12)
        color: Theme.PLAY_ANALYZE_TAB_COLOR if root.selected else Theme.TEXT_COLOR
        text_size: self.size
        halign: 'left'
        valign: 'middle'
        shorten: True
        shorten_from: 'right'
        max_lines: 1

<DeepJosekiScreen>:
    board_widget: board_widget
    stage_sm: stage_sm
    matches_rv: matches_rv
    tree_games_rv: tree_games_rv
    inp_min_rank: inp_min_rank
    inp_max_rank: inp_max_rank
    inp_year_from: inp_year_from
    inp_year_to: inp_year_to
    include_unranked_toggle: include_unranked_toggle
    allow_handicap_toggle: allow_handicap_toggle
    inp_explorer_max_loss: inp_explorer_max_loss
    inp_min_outside_games: inp_min_outside_games
    inp_rollout_visits: inp_rollout_visits
    inp_explorer_max_games: inp_explorer_max_games
    inp_hover_pv_len: inp_hover_pv_len
    inp_bfs_depth: inp_bfs_depth
    inp_sort_open: inp_sort_open
    inp_sort_mid: inp_sort_mid
    inp_sort_end: inp_sort_end
    inp_sort_skill_wt: inp_sort_skill_wt
    inp_sort_ideal_rank: inp_sort_ideal_rank
    inp_sort_thick_wt: inp_sort_thick_wt
    BGBoxLayout:
        background_color: Theme.BACKGROUND_COLOR
        orientation: 'horizontal'

        # --- Left Column: Matches KaTrainGui's (AnalysisControls + BadukPanWidget + BadukPanControls) pixel-for-pixel ---
        BoxLayout:
            orientation: 'vertical'
            size_hint_x: 1

            # Top Bar: exact same height formula & HamburgerButton placement as `AnalysisControls` in gui.kv
            BoxLayout:
                id: joseki_top_controls
                orientation: 'horizontal'
                size_hint_y: None
                height: 1 if (root.katrain and root.katrain.zen > 0) else max(sp(Theme.CONTROLS_PANEL_MIN_HEIGHT), min(sp(Theme.CONTROLS_PANEL_MAX_HEIGHT), self.width / Theme.CONTROLS_PANEL_ASPECT_RATIO))
                opacity: 0 if (root.katrain and root.katrain.zen > 0) else 1
                spacing: CP_SPACING
                padding: [0, 0, CP_PADDING, 0]
                HamburgerButton:
                    id: joseki_hamburger
                    size_hint: None, 1
                    on_release: root.open_nav_drawer()

                # Pattern Setup Tools (shown when not previewing a game): tools on the left, undo / redo on the
                # right, in a row as wide as the key row over a game, centred over the board and sized from it.
                JosekiBarRow:
                    anchor_x: 'center'
                    anchor_y: 'center'
                    size_hint_x: 1 if not board_widget.preview_active else EPSILON
                    opacity: 1 if not board_widget.preview_active else 0
                    disabled: board_widget.preview_active
                    BoxLayout:
                        id: tool_row
                        orientation: 'horizontal'
                        size_hint: None, 1
                        width: root.tool_row_width
                        spacing: dp(4) * root.tool_scale
                        JosekiToolButton:
                            id: tool_play
                            text: root.play_tool_label
                            height: dp(28) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11.5)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            state: 'down'
                            on_state: if self.state == 'down': root.set_tool('play')
                        JosekiToolButton:
                            id: tool_black
                            text: i18n._('deepjoseki:tool:black')
                            height: dp(28) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11.5)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_state: if self.state == 'down': root.set_tool('black')
                        JosekiToolButton:
                            id: tool_white
                            text: i18n._('deepjoseki:tool:white')
                            height: dp(28) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11.5)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_state: if self.state == 'down': root.set_tool('white')
                        JosekiToolButton:
                            id: tool_region_add
                            text: i18n._('deepjoseki:tool:box_add')
                            height: dp(28) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11.5)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_state: if self.state == 'down': root.set_tool('region_add')
                        JosekiToolButton:
                            id: tool_region_sub
                            text: i18n._('deepjoseki:tool:box_sub')
                            height: dp(28) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11.5)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_state: if self.state == 'down': root.set_tool('region_sub')
                        JosekiActionButton:
                            text: i18n._('deepjoseki:btn:clear_stones')
                            height: dp(27) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_left_release: board_widget.clear_stones()
                        JosekiActionButton:
                            text: i18n._('deepjoseki:btn:clear_region')
                            height: dp(27) * root.tool_scale
                            base_pad: dp(7)
                            base_font: sp(11)
                            padding_x: self.base_pad * root.tool_scale
                            _font_size: self.base_font * root.tool_scale
                            pos_hint: {'center_y': 0.5}
                            on_left_release: board_widget.clear_region()
                        Widget:
                            size_hint_x: 1
                        # Key: the arrow keys undo / redo stones and highlight boxes
                        JosekiKeyCap:
                            ks: root.tool_scale
                            dx: -1
                            on_touch_down: if self.collide_point(*args[1].pos) and not board_widget.preview_active: board_widget.undo()
                        JosekiKeyHint:
                            ks: root.tool_scale
                            text: 'Undo'
                            on_touch_down: if self.collide_point(*args[1].pos) and not board_widget.preview_active: board_widget.undo()
                        JosekiKeyDivider:
                            ks: root.tool_scale
                        JosekiKeyCap:
                            ks: root.tool_scale
                            dx: 1
                            on_touch_down: if self.collide_point(*args[1].pos) and not board_widget.preview_active: board_widget.redo()
                        JosekiKeyHint:
                            ks: root.tool_scale
                            text: 'Redo'
                            on_touch_down: if self.collide_point(*args[1].pos) and not board_widget.preview_active: board_widget.redo()

                # Shown over a game. Joseki Tree: the keys, centred over the board. Filter view: `Edit Pattern`
                # at the board's left edge and the keys at its right edge, like the pattern tools row.
                JosekiBarRow:
                    anchor_x: 'center'
                    anchor_y: 'center'
                    size_hint_x: 1 if board_widget.preview_active else EPSILON
                    opacity: 1 if board_widget.preview_active else 0
                    disabled: not board_widget.preview_active
                    BoxLayout:
                        id: key_row
                        orientation: 'horizontal'
                        size_hint: None, 1
                        width: self.minimum_width if board_widget.explorer_mode else root.tool_row_width
                        spacing: dp(4) * root.key_scale
                        JosekiActionButton:
                            text: i18n._('deepjoseki:btn:edit_pattern')
                            height: dp(27) * root.key_scale
                            _font_size: sp(12) * root.key_scale
                            padding_x: dp(11) * root.key_scale
                            pos_hint: {'center_y': 0.5}
                            width: 0 if board_widget.explorer_mode else self.label.texture_size[0]
                            opacity: 0 if board_widget.explorer_mode else 1
                            disabled: board_widget.explorer_mode or not board_widget.preview_active
                            on_left_release: board_widget.exit_preview()
                        # Pushes the keys to the right edge in the filter view; takes no room in the Joseki Tree.
                        Widget:
                            size_hint_x: EPSILON if board_widget.explorer_mode else 1
                        # Keys. Joseki Tree: Left/Right = joseki moves, W/S = game moves, A/D = viable turns, Up/Down = game.
                        # Filter view (game preview): Left/Right = game moves, Up/Down = game.
                        JosekiKeyCap:
                            ks: root.key_scale
                            dx: -1
                            dy: 0
                            on_touch_down: if self.collide_point(*args[1].pos) and board_widget.preview_active: root.press_nav_key('left')
                        JosekiKeyCap:
                            ks: root.key_scale
                            dx: 1
                            dy: 0
                            on_touch_down: if self.collide_point(*args[1].pos) and board_widget.preview_active: root.press_nav_key('right')
                        JosekiKeyHint:
                            ks: root.key_scale
                            text: 'Joseki Moves' if board_widget.explorer_mode else 'Game Moves'
                        # Joseki Tree only: W / S and A / D. Grouped so that, when hidden, they leave one gap
                        # in the row instead of one per key.
                        BoxLayout:
                            id: explorer_keys
                            orientation: 'horizontal'
                            size_hint_x: None
                            width: self.minimum_width if board_widget.explorer_mode else 0
                            opacity: 1 if board_widget.explorer_mode else 0
                            spacing: dp(4) * root.key_scale
                            JosekiKeyDivider:
                                ks: root.key_scale
                                width: dp(11) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                            JosekiTextKeyCap:
                                ks: root.key_scale
                                text: 'W'
                                tooltip_text: 'Step one turn forward / back through the game on screen.\\nW = forward, S = back.' if board_widget.explorer_mode else ''
                                width: dp(22) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                                on_touch_down: if self.collide_point(*args[1].pos) and board_widget.explorer_mode: root.explorer_step_game_turn(1)
                            JosekiTextKeyCap:
                                ks: root.key_scale
                                text: 'S'
                                tooltip_text: 'Step one turn forward / back through the game on screen.\\nW = forward, S = back.' if board_widget.explorer_mode else ''
                                width: dp(22) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                                on_touch_down: if self.collide_point(*args[1].pos) and board_widget.explorer_mode: root.explorer_step_game_turn(-1)
                            JosekiKeyHint:
                                ks: root.key_scale
                                text: 'Game Moves' if board_widget.explorer_mode else ''
                                tooltip_text: 'Step one turn forward / back through the game on screen.\\nW = forward, S = back.' if board_widget.explorer_mode else ''
                                opacity: 1 if board_widget.explorer_mode else 0
                            JosekiKeyDivider:
                                ks: root.key_scale
                                width: dp(11) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                            JosekiTextKeyCap:
                                ks: root.key_scale
                                text: 'A'
                                tooltip_text: 'Jump to the previous / next turn of this game where the joseki line works.\\nThese are the yellow parts of the bar under the board.\\nHold the key to keep stepping.' if board_widget.explorer_mode else ''
                                width: dp(22) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                                on_touch_down: if self.collide_point(*args[1].pos) and board_widget.explorer_mode: root.explorer_step_viable_turn(-1)
                            JosekiTextKeyCap:
                                ks: root.key_scale
                                text: 'D'
                                tooltip_text: 'Jump to the previous / next turn of this game where the joseki line works.\\nThese are the yellow parts of the bar under the board.\\nHold the key to keep stepping.' if board_widget.explorer_mode else ''
                                width: dp(22) * self.ks if board_widget.explorer_mode else 0
                                opacity: 1 if board_widget.explorer_mode else 0
                                on_touch_down: if self.collide_point(*args[1].pos) and board_widget.explorer_mode: root.explorer_step_viable_turn(1)
                            JosekiKeyHint:
                                ks: root.key_scale
                                text: 'Viable Turns' if board_widget.explorer_mode else ''
                                tooltip_text: 'Jump to the previous / next turn of this game where the joseki line works.\\nThese are the yellow parts of the bar under the board.\\nHold the key to keep stepping.' if board_widget.explorer_mode else ''
                                opacity: 1 if board_widget.explorer_mode else 0
                        JosekiKeyDivider:
                            ks: root.key_scale
                        JosekiKeyCap:
                            ks: root.key_scale
                            dx: 0
                            dy: 1
                            on_touch_down: if self.collide_point(*args[1].pos) and board_widget.preview_active: root.press_nav_key('up')
                        JosekiKeyCap:
                            ks: root.key_scale
                            dx: 0
                            dy: -1
                            on_touch_down: if self.collide_point(*args[1].pos) and board_widget.preview_active: root.press_nav_key('down')
                        JosekiKeyHint:
                            ks: root.key_scale
                            text: 'Select Game'
                # Balances the menu button on the left so the row sits over the middle of the board.
                Widget:
                    size_hint_x: None
                    width: root.key_balance_width if board_widget.preview_active else root.tool_balance_width

            # Goban: exact same bounding box & grid coordinates as `BadukPanWidget`
            JosekiBoardWidget:
                id: board_widget
                size_hint: 1, 1
                highlight_opacity: root.highlight_opacity_val

            # Bottom Bar: exact same height formula as `BadukPanControls` in gui.kv
            BoxLayout:
                id: joseki_bottom_controls
                orientation: 'vertical'
                size_hint_y: None
                # Taller by the room kept for the game title under the board.
                height: 1 if (root.katrain and root.katrain.zen > 0) else max(sp(Theme.CONTROLS_PANEL_MIN_HEIGHT), min(sp(Theme.CONTROLS_PANEL_MAX_HEIGHT), self.width / Theme.CONTROLS_PANEL_ASPECT_RATIO)) + title_room_below.height
                opacity: 0 if (root.katrain and root.katrain.zen > 0) else 1
                padding: [CP_PADDING * 1.5, 0, CP_PADDING * 1.5, 0]

                Widget:
                    id: title_room_below
                    size_hint_y: None
                    height: root.title_room_px if board_widget.preview_active else 0

                BoxLayout:
                    id: bottom_controls_row
                    orientation: 'horizontal'
                    spacing: dp(8)

                    # Persistent Highlighter Opacity Control (defaults to Light 45% in Joseki Tree)
                    BoxLayout:
                        orientation: 'horizontal'
                        size_hint_x: None
                        width: dp(310)
                        spacing: dp(4)
                        JosekiParamLabel:
                            text: 'Highlight:'
                            size_hint_x: None
                            width: dp(58)
                        JosekiChoiceChip:
                            text: 'Off'
                            is_active: root.highlight_opacity_val <= 0.02
                            height: dp(22)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.set_highlight_opacity(0.0)
                        JosekiChoiceChip:
                            text: 'Light'
                            is_active: 0.02 < root.highlight_opacity_val <= 0.65
                            height: dp(22)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.set_highlight_opacity(0.45)
                        JosekiChoiceChip:
                            text: 'Normal'
                            is_active: root.highlight_opacity_val >= 0.85
                            height: dp(22)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.set_highlight_opacity(1.0)
                        Slider:
                            min: 0.0
                            max: 1.0
                            step: 0.01
                            value: root.highlight_opacity_val
                            cursor_size: dp(14), dp(14)
                            size_hint_x: 1
                            on_value: root.on_highlight_slider_changed(self.value)
                        JosekiParamLabel:
                            text: f"{int(round(root.highlight_opacity_val * 100))}%"
                            size_hint_x: None
                            width: dp(34)

                    # Joseki Tree: timeline over every turn of the game on screen
                    BoxLayout:
                        orientation: 'horizontal'
                        size_hint_x: 1 if board_widget.explorer_mode else EPSILON
                        opacity: 1 if board_widget.explorer_mode else 0
                        disabled: not board_widget.explorer_mode
                        spacing: dp(6)
                        JosekiTimeline:
                            id: timeline
                            on_seek: root.explorer_seek_turn(args[1])
                        # The explanation lives on this icon, not on the bar: the pointer rests on the bar a lot.
                        Label:
                            text: '?'
                            tooltip_text: 'Click or drag the bar to move through the game.\\nYellow: the joseki line works at that turn.\\nDark red: the line does not work there.\\nGrey: still being checked.\\nUnmarked: outside the stretch where your pattern fits.'
                            size_hint: None, None
                            size: dp(18), dp(18)
                            pos_hint: {'center_y': 0.5}
                            font_size: sp(12)
                            bold: True
                            color: Theme.TEXT_COLOR
                            canvas.before:
                                Color:
                                    rgba: Theme.BOX_BACKGROUND_COLOR
                                Ellipse:
                                    pos: self.pos
                                    size: self.size
                                Color:
                                    rgba: Theme.BUTTON_BORDER_COLOR
                                Line:
                                    circle: (self.center_x, self.center_y, self.width / 2)
                                    width: 1
                        Label:
                            text: root.timeline_label
                            font_size: sp(12)
                            bold: True
                            color: Theme.TEXT_COLOR
                            size_hint_x: None
                            width: dp(96)
                            text_size: self.size
                            halign: 'left'
                            valign: 'middle'

                    # Filter view tip
                    Label:
                        text: root.board_footer_hint if (not board_widget.preview_active and not board_widget.explorer_mode) else ''
                        font_size: sp(13)
                        bold: True
                        color: Theme.TEXT_COLOR
                        size_hint_x: 1 if (not board_widget.explorer_mode and not board_widget.preview_active) else EPSILON
                        opacity: 1 if (not board_widget.explorer_mode and not board_widget.preview_active) else 0
                        text_size: self.size
                        halign: 'center'
                        valign: 'middle'
                        shorten: True
                        shorten_from: 'right'
                    BoxLayout:
                        orientation: 'horizontal'
                        size_hint_x: 1 if (board_widget.preview_active and not board_widget.explorer_mode) else EPSILON
                        opacity: 1 if (board_widget.preview_active and not board_widget.explorer_mode) else 0
                        disabled: not board_widget.preview_active or board_widget.explorer_mode
                        spacing: dp(5)
                        JosekiActionButton:
                            text: '|< T0'
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.jump_preview('game_start')
                        JosekiActionButton:
                            text: i18n._('deepjoseki:btn:span_start')
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.jump_preview('span_start')
                        JosekiActionButton:
                            text: '< -1'
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: board_widget.step_preview(-1)
                        Label:
                            text: root.preview_turn_label
                            font_size: sp(12)
                            bold: True
                            color: Theme.TEXT_COLOR
                            size_hint_x: 1
                            text_size: self.size
                            halign: 'center'
                            valign: 'middle'
                            shorten: True
                            shorten_from: 'right'
                        JosekiActionButton:
                            text: '+1 >'
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: board_widget.step_preview(1)
                        JosekiActionButton:
                            text: i18n._('deepjoseki:btn:span_end')
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: board_widget.jump_preview_turn(board_widget.preview_data.span.end_turn) if board_widget.preview_data else None
                        JosekiActionButton:
                            text: 'End >|'
                            height: dp(26)
                            padding_x: dp(8)
                            pos_hint: {'center_y': 0.5}
                            on_left_release: root.jump_preview('game_end')

        # --- Right Column: Exact same width (`self.height * Theme.RIGHT_PANEL_ASPECT_RATIO`) & PlayAnalyzeSelect header as KaTrainGui ---
        BoxLayout:
            size_hint_x: None
            width: 1 if (root.katrain and root.katrain.zen == 2) else self.height * Theme.RIGHT_PANEL_ASPECT_RATIO
            opacity: 0 if (root.katrain and root.katrain.zen == 2) else 1
            orientation: 'vertical'

            # Mode Switcher Header: 100% identical geometry (`size_hint: 0.88, 0.7`, `pos_hint: {'center_x': 0.5, 'center_y': 0.45}`) to `PlayAnalyzeSelect`
            FloatLayout:
                id: joseki_mode_select
                size_hint_y: None
                height: joseki_top_controls.height
                OutlineBox:
                    id: joseki_mode_outline
                    size_hint: 0.88, 0.7
                    pos_hint: {'center_x': 0.5, 'center_y': 0.45}
                    SizedButton:
                        text: i18n._('btn:Play')
                        background_color: Theme.BOX_BACKGROUND_COLOR
                        ripple_color: Theme.BACKGROUND_COLOR
                        text_color: Theme.PLAY_ANALYZE_TAB_COLOR
                        size_hint: 1 / 3, 1
                        _font_size: self.height * 0.44
                        on_left_release: root.exit_to_main_mode('play')
                    SizedButton:
                        text: i18n._('btn:Analysis')
                        background_color: Theme.BOX_BACKGROUND_COLOR
                        ripple_color: Theme.BACKGROUND_COLOR
                        text_color: Theme.PLAY_ANALYZE_TAB_COLOR
                        size_hint: 1 / 3, 1
                        _font_size: self.height * 0.44
                        on_left_release: root.exit_to_main_mode('analyze')
                    SizedButton:
                        text: i18n._('btn:Joseki')
                        background_color: Theme.PLAY_ANALYZE_TAB_COLOR
                        ripple_color: Theme.BACKGROUND_COLOR
                        text_color: Theme.BOX_BACKGROUND_COLOR
                        size_hint: 1 / 3, 1
                        _font_size: self.height * 0.44

            BoxLayout:
                orientation: 'vertical'
                padding: [CP_PADDING, CP_PADDING, CP_PADDING, CP_PADDING]
                spacing: CP_SPACING

                # Stage Selector Tabs (2-Tab Workflow: 1. Pattern & Filter | 2. Joseki Tree)
                BoxLayout:
                    orientation: 'horizontal'
                    size_hint_y: None
                    height: dp(36)
                    spacing: dp(6)
                    JosekiStageTabButton:
                        id: tab_stage1
                        text: i18n._('deepjoseki:tab:pattern_search')
                        is_active: root.active_stage_tab == 'pattern'
                        on_left_release: root.switch_stage_tab('pattern')
                    JosekiStageTabButton:
                        id: tab_stage3
                        text: i18n._('deepjoseki:tab:joseki_tree')
                        is_active: root.active_stage_tab == 'tree'
                        disabled: not root.filter_has_run
                        opacity: 1 if root.filter_has_run else 0.45
                        tooltip_text: '' if root.filter_has_run else 'Run a filter first.\\nSet up stones and a highlighted region, then click Find Matches.\\nThe Joseki Tree explores the games that filter finds.'
                        on_left_release: root.on_tree_tab_clicked()

                ScreenManager:
                    id: stage_sm
                    transition: NoTransition()

                    # ==================== TAB 1: PATTERN & SKILL SEARCH ====================
                    Screen:
                        name: 'pattern'
                        BoxLayout:
                            orientation: 'vertical'
                            spacing: CP_SPACING

                            # Setup panel: saves, game sources and the game filter
                            JosekiSectionCard:
                                size_hint_y: None
                                height: self.minimum_height
                                spacing: dp(5)
                                Label:
                                    text: 'Setup'
                                    font_size: sp(14)
                                    bold: True
                                    color: Theme.TEXT_COLOR
                                    size_hint_y: None
                                    height: dp(20)
                                    text_size: self.size
                                    halign: 'left'
                                    valign: 'middle'
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(28)
                                    spacing: dp(8)
                                    JosekiActionButton:
                                        text: root.save_chip_text
                                        height: dp(28)
                                        outline_color: Theme.PLAY_ANALYZE_TAB_COLOR if root.has_active_save else Theme.BUTTON_BORDER_COLOR
                                        on_left_release: root.open_save_states_popup()
                                    JosekiActionButton:
                                        text: 'Import Games...'
                                        height: dp(28)
                                        on_left_release: root.open_import_games_popup()
                                    Widget:
                                        size_hint_x: 1
                                Label:
                                    text: 'Filter Games'
                                    font_size: sp(14)
                                    bold: True
                                    color: Theme.TEXT_COLOR
                                    size_hint_y: None
                                    height: dp(22)
                                    text_size: self.size
                                    halign: 'left'
                                    valign: 'bottom'
                                    shorten: True
                                    shorten_from: 'right'
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(27)
                                    spacing: dp(4)
                                    JosekiPresetButton:
                                        text: i18n._('deepjoseki:preset:all')
                                        on_left_release: root.apply_rank_preset('all')
                                    JosekiPresetButton:
                                        text: 'DDK'
                                        on_left_release: root.apply_rank_preset('ddk')
                                    JosekiPresetButton:
                                        text: 'SDK'
                                        on_left_release: root.apply_rank_preset('sdk')
                                    JosekiPresetButton:
                                        text: 'Dan'
                                        on_left_release: root.apply_rank_preset('dan')
                                    JosekiPresetButton:
                                        text: 'Pro'
                                        on_left_release: root.apply_rank_preset('pro')

                                # Min Rank Row: Typeable input (e.g. '25', '25k', '4 dan') + Kyu / Dan / Pro buttons
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(27)
                                    spacing: dp(5)
                                    JosekiParamLabel:
                                        text: i18n._('deepjoseki:min_rank')
                                        size_hint_x: None
                                        width: dp(36)
                                    JosekiParamInput:
                                        id: inp_min_rank
                                        text: '30'
                                        size_hint_x: None
                                        width: dp(64)
                                        on_text: root.on_rank_text_edited('min', self.text)
                                        on_text_validate: root.normalize_rank_bound('min')
                                        on_focus: if not self.focus: root.normalize_rank_bound('min')
                                    JosekiChoiceChip:
                                        text: 'Kyu'
                                        is_active: root.min_rank_tier == 'kyu'
                                        on_left_release: root.set_rank_tier('min', 'kyu')
                                    JosekiChoiceChip:
                                        text: 'Dan'
                                        is_active: root.min_rank_tier == 'dan'
                                        on_left_release: root.set_rank_tier('min', 'dan')
                                    JosekiChoiceChip:
                                        text: 'Pro'
                                        is_active: root.min_rank_tier == 'pro'
                                        on_left_release: root.set_rank_tier('min', 'pro')
                                    Widget:
                                        size_hint_x: 1

                                # Max Rank Row: Typeable input (e.g. '9', '9p', '9 pro') + Kyu / Dan / Pro buttons
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(27)
                                    spacing: dp(5)
                                    JosekiParamLabel:
                                        text: i18n._('deepjoseki:max_rank')
                                        size_hint_x: None
                                        width: dp(36)
                                    JosekiParamInput:
                                        id: inp_max_rank
                                        text: '9'
                                        size_hint_x: None
                                        width: dp(64)
                                        on_text: root.on_rank_text_edited('max', self.text)
                                        on_text_validate: root.normalize_rank_bound('max')
                                        on_focus: if not self.focus: root.normalize_rank_bound('max')
                                    JosekiChoiceChip:
                                        text: 'Kyu'
                                        is_active: root.max_rank_tier == 'kyu'
                                        on_left_release: root.set_rank_tier('max', 'kyu')
                                    JosekiChoiceChip:
                                        text: 'Dan'
                                        is_active: root.max_rank_tier == 'dan'
                                        on_left_release: root.set_rank_tier('max', 'dan')
                                    JosekiChoiceChip:
                                        text: 'Pro'
                                        is_active: root.max_rank_tier == 'pro'
                                        on_left_release: root.set_rank_tier('max', 'pro')
                                    Widget:
                                        size_hint_x: 1

                                # Year Row: optional From / To year (blank = no limit) + era presets
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(27)
                                    spacing: dp(5)
                                    JosekiParamLabel:
                                        text: 'Year:'
                                        size_hint_x: None
                                        width: dp(36)
                                    JosekiParamInput:
                                        id: inp_year_from
                                        text: ''
                                        hint_text: 'from'
                                        size_hint_x: None
                                        width: dp(48)
                                        on_text_validate: root.normalize_year_bounds()
                                        on_focus: if not self.focus: root.normalize_year_bounds()
                                    JosekiParamInput:
                                        id: inp_year_to
                                        text: ''
                                        hint_text: 'to'
                                        size_hint_x: None
                                        width: dp(48)
                                        on_text_validate: root.normalize_year_bounds()
                                        on_focus: if not self.focus: root.normalize_year_bounds()
                                    JosekiChoiceChip:
                                        text: 'All'
                                        is_active: root.year_preset == 'all'
                                        on_left_release: root.apply_year_preset('all')
                                    JosekiChoiceChip:
                                        text: 'AI era'
                                        is_active: root.year_preset == 'ai'
                                        on_left_release: root.apply_year_preset('ai')
                                    JosekiChoiceChip:
                                        text: 'Pre-AI'
                                        is_active: root.year_preset == 'pre'
                                        on_left_release: root.apply_year_preset('pre')
                                    Widget:
                                        size_hint_x: 1

                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(27)
                                    spacing: dp(4)
                                    JosekiSmallToggle:
                                        id: both_ranks_toggle
                                        text: i18n._('deepjoseki:both_players_in_rank')
                                        tooltip_text: 'On: both Black and White must be within the Min-Max rank.\\nOff: at least one player must be.'
                                        state: 'down'
                                        on_state: root.require_both_ranks = (self.state == 'down')
                                    JosekiSmallToggle:
                                        id: include_unranked_toggle
                                        text: i18n._('deepjoseki:include_unranked')
                                        tooltip_text: 'Include games where one or both players have no recorded rank in the SGF.'
                                        state: 'normal'
                                        on_state: root.include_unranked = (self.state == 'down')
                                    JosekiSmallToggle:
                                        id: allow_handicap_toggle
                                        text: i18n._('deepjoseki:allow_handicap')
                                        tooltip_text: 'Include games with handicap or pre-placed setup stones.\\nExcluded by default.'
                                        state: 'normal'
                                        on_state: root.allow_handicap = (self.state == 'down')
                                    Widget:
                                        size_hint_x: 1
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(32)
                                    spacing: dp(8)
                                    JosekiActionButton:
                                        text: i18n._('deepjoseki:btn:search_matches')
                                        height: dp(30)
                                        padding_x: dp(14)
                                        _font_size: sp(13)
                                        outline_color: Theme.PLAY_ANALYZE_TAB_COLOR
                                        text_color: Theme.PLAY_ANALYZE_TAB_COLOR
                                        disabled: root.pattern_searching
                                        on_left_release: root.on_search_matches_clicked()
                                    Widget:
                                        size_hint_x: 1
                                Label:
                                    text: root.search_status_text
                                    font_size: sp(11.5)
                                    color: Theme.TEXT_COLOR
                                    size_hint_y: None
                                    height: max(dp(18), self.texture_size[1])
                                    text_size: self.width, None
                                    halign: 'left'
                                    valign: 'middle'
                                JosekiProgressBar:
                                    max: 1.0
                                    value: root.pattern_progress_frac
                                    size_hint_y: None
                                    height: dp(10)

                            # Card 3: Matched Games & Turn Spans
                            JosekiSectionCard:
                                size_hint_y: 1
                                Label:
                                    text: 'Matched Games & Turn Spans'
                                    font_size: sp(13.5)
                                    bold: True
                                    color: Theme.TEXT_COLOR
                                    size_hint_y: None
                                    height: dp(20)
                                    text_size: self.size
                                    halign: 'left'
                                    valign: 'middle'
                                    shorten: True
                                    shorten_from: 'right'
                                RecycleView:
                                    id: matches_rv
                                    viewclass: 'JosekiMatchRow'
                                    effect_cls: ScrollEffect
                                    scroll_type: ['bars', 'content']
                                    bar_width: dp(6)
                                    bar_color: Theme.SCROLLBAR_COLOR
                                    RecycleBoxLayout:
                                        default_size: None, dp(34)
                                        default_size_hint: 1, None
                                        size_hint_y: None
                                        height: self.minimum_height
                                        orientation: 'vertical'
                                        spacing: dp(2)

                    # ==================== TAB 2: GAME-BACKED JOSEKI LINE EXPLORER ====================
                    Screen:
                        name: 'tree'
                        BoxLayout:
                            orientation: 'vertical'
                            spacing: CP_SPACING

                            # Sort By panel: header (collapse toggle, what is active, previous sorts, reset) + weights
                            JosekiSectionCard:
                                size_hint_y: None
                                height: self.minimum_height
                                spacing: dp(5)
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(24)
                                    spacing: dp(6)
                                    on_touch_down: if self.collide_point(*args[1].pos): root.toggle_sort_expanded()
                                    JosekiDisclosure:
                                        opened: root.sort_expanded
                                    Label:
                                        text: 'Sort By'
                                        font_size: sp(13.5)
                                        bold: True
                                        color: Theme.TEXT_COLOR
                                        size_hint_x: None
                                        width: self.texture_size[0]
                                    Label:
                                        text: root.sort_summary_text
                                        font_size: sp(12)
                                        color: Theme.PLAY_ANALYZE_TAB_COLOR
                                        size_hint_x: 1
                                        text_size: self.size
                                        halign: 'left'
                                        valign: 'middle'
                                        shorten: True
                                        shorten_from: 'right'
                                BoxLayout:
                                    id: sort_body
                                    orientation: 'vertical'
                                    size_hint_y: None
                                    height: dp(26) * 4 + dp(4) * 3
                                    spacing: dp(4)
                                    BoxLayout:
                                        orientation: 'horizontal'
                                        size_hint_y: None
                                        height: dp(26)
                                        spacing: dp(5)
                                        JosekiSortRowLabel:
                                            text: 'Phase'
                                        JosekiParamLabel:
                                            text: 'Open'
                                            size_hint_x: None
                                            width: dp(34)
                                        JosekiParamInput:
                                            id: inp_sort_open
                                            text: '0'
                                            tooltip_text: 'Weight for positions early in the game (0 = off).'
                                            size_hint_x: None
                                            width: dp(40)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                        JosekiParamLabel:
                                            text: 'Mid'
                                            size_hint_x: None
                                            width: dp(28)
                                        JosekiParamInput:
                                            id: inp_sort_mid
                                            text: '0'
                                            tooltip_text: 'Weight for middle-game positions (0 = off).'
                                            size_hint_x: None
                                            width: dp(40)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                        JosekiParamLabel:
                                            text: 'End'
                                            size_hint_x: None
                                            width: dp(28)
                                        JosekiParamInput:
                                            id: inp_sort_end
                                            text: '0'
                                            tooltip_text: 'Weight for positions late in the game (0 = off).'
                                            size_hint_x: None
                                            width: dp(40)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                        Widget:
                                            size_hint_x: 1
                                    BoxLayout:
                                        orientation: 'horizontal'
                                        size_hint_y: None
                                        height: dp(26)
                                        spacing: dp(5)
                                        JosekiSortRowLabel:
                                            text: 'Skill'
                                        JosekiParamInput:
                                            id: inp_sort_ideal_rank
                                            text: '9'
                                            tooltip_text: 'Preferred player rank.\\nYou can type e.g. 15k, 4d or 9p.'
                                            size_hint_x: None
                                            width: dp(32)
                                            on_text: root.on_sort_ideal_text_edited(self.text)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                        JosekiChoiceChip:
                                            text: 'Kyu'
                                            tooltip_text: 'Prefer kyu players.'
                                            is_active: root.sort_ideal_tier == 'kyu'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_ideal_tier('kyu')
                                        JosekiChoiceChip:
                                            text: 'Dan'
                                            tooltip_text: 'Prefer amateur dan players.'
                                            is_active: root.sort_ideal_tier == 'dan'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_ideal_tier('dan')
                                        JosekiChoiceChip:
                                            text: 'Pro'
                                            tooltip_text: 'Prefer professional players.'
                                            is_active: root.sort_ideal_tier == 'pro'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_ideal_tier('pro')
                                        Widget:
                                            size_hint_x: 1
                                        JosekiParamLabel:
                                            text: 'Weight'
                                            size_hint_x: None
                                            width: dp(42)
                                        JosekiParamInput:
                                            id: inp_sort_skill_wt
                                            text: '1'
                                            tooltip_text: 'How much player skill counts (0 = ignore rank).'
                                            size_hint_x: None
                                            width: dp(40)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                    BoxLayout:
                                        orientation: 'horizontal'
                                        size_hint_y: None
                                        height: dp(26)
                                        spacing: dp(5)
                                        JosekiSortRowLabel:
                                            text: 'Thickness'
                                        JosekiChoiceChip:
                                            text: 'B'
                                            tooltip_text: 'Prefer games where Black is stronger around the region.'
                                            is_active: root.sort_thick_active and root.sort_thick_target == 'B'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_thick_target('B')
                                        JosekiChoiceChip:
                                            text: 'Even'
                                            tooltip_text: 'Prefer games where the surrounding stones are balanced.'
                                            is_active: root.sort_thick_active and root.sort_thick_target == 'even'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_thick_target('even')
                                        JosekiChoiceChip:
                                            text: 'W'
                                            tooltip_text: 'Prefer games where White is stronger around the region.'
                                            is_active: root.sort_thick_active and root.sort_thick_target == 'W'
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.set_sort_thick_target('W')
                                        Widget:
                                            size_hint_x: 1
                                        JosekiParamLabel:
                                            text: 'Weight'
                                            size_hint_x: None
                                            width: dp(42)
                                        JosekiParamInput:
                                            id: inp_sort_thick_wt
                                            text: '0'
                                            tooltip_text: 'How much surrounding thickness counts (0 = off).'
                                            size_hint_x: None
                                            width: dp(40)
                                            on_text_validate: root.apply_sort_changes()
                                            on_focus: if not self.focus: root.apply_sort_changes()
                                    BoxLayout:
                                        orientation: 'horizontal'
                                        size_hint_y: None
                                        height: dp(26)
                                        spacing: dp(5)
                                        JosekiActionButton:
                                            text: 'Previous Sort Filters'
                                            tooltip_text: 'Pick a sort order and filter you already used.\\nIts saved results are reused.'
                                            height: dp(26)
                                            padding_x: dp(8)
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.open_previous_filters_popup()
                                        Widget:
                                            size_hint_x: 1
                                        JosekiActionButton:
                                            text: 'Reset'
                                            tooltip_text: 'Back to the default sort: strongest players first.'
                                            height: dp(26)
                                            padding_x: dp(8)
                                            pos_hint: {'center_y': 0.5}
                                            on_left_release: root.reset_sort_defaults()

                            # Joseki Line & Max-Loss Filter Card
                            JosekiSectionCard:
                                size_hint_y: None
                                height: self.minimum_height
                                spacing: dp(5)
                                BoxLayout:
                                    orientation: 'horizontal'
                                    size_hint_y: None
                                    height: dp(24)
                                    spacing: dp(6)
                                    on_touch_down: if self.collide_point(*args[1].pos): root.toggle_explorer_expanded()
                                    JosekiDisclosure:
                                        opened: root.explorer_expanded
                                    Label:
                                        text: 'Joseki Line Explorer'
                                        font_size: sp(13.5)
                                        bold: True
                                        color: Theme.TEXT_COLOR
                                        size_hint_x: None
                                        width: self.texture_size[0]
                                    Label:
                                        text: 'MaxLoss ' + inp_explorer_max_loss.text + ', ' + ('White' if root.explorer_first_player == 'W' else 'Black') + ' First'
                                        font_size: sp(12)
                                        color: Theme.PLAY_ANALYZE_TAB_COLOR
                                        size_hint_x: 1
                                        text_size: self.size
                                        halign: 'left'
                                        valign: 'middle'
                                        shorten: True
                                        shorten_from: 'right'
                                BoxLayout:
                                    id: explorer_body
                                    orientation: 'vertical'
                                    size_hint_y: None
                                    height: dp(27) * 2 + dp(5)
                                    spacing: dp(5)
                                    # Row 1: what counts as a playable line. Groups are spread evenly across the full width.
                                    BoxLayout:
                                        size_hint_y: None
                                        height: dp(27)
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'MaxLoss<='
                                                tooltip_text: 'Most points a line may lose in total.\\nCounted over every move played from the filter position onward, not per move.\\nGames where the line loses more are dropped.'
                                                size_hint_x: None
                                                width: dp(64)
                                            JosekiParamInput:
                                                id: inp_explorer_max_loss
                                                text: '2.0'
                                                tooltip_text: 'Most points a line may lose in total.\\nCounted over every move played from the filter position onward, not per move.\\nGames where the line loses more are dropped.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_max_loss()
                                                on_focus: if not self.focus: root.apply_explorer_max_loss()
                                        Widget:
                                            size_hint_x: 1
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'Out>='
                                                tooltip_text: 'Include follow-up moves outside the highlighted region when they work in at least this many games.'
                                                size_hint_x: None
                                                width: dp(38)
                                            JosekiParamInput:
                                                id: inp_min_outside_games
                                                text: '5'
                                                tooltip_text: 'Minimum surviving games required to show a follow-up move outside your highlighted box.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_min_outside()
                                                on_focus: if not self.focus: root.apply_explorer_min_outside()
                                        Widget:
                                            size_hint_x: 1
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: '1st:'
                                                tooltip_text: 'Color of the first move played in the joseki sequence.'
                                                size_hint_x: None
                                                width: dp(24)
                                            JosekiChoiceChip:
                                                text: 'White'
                                                tooltip_text: 'Explore joseki sequences where White plays first.'
                                                is_active: root.explorer_first_player == 'W'
                                                pos_hint: {'center_y': 0.5}
                                                on_left_release: root.set_explorer_first_player('W')
                                            JosekiChoiceChip:
                                                text: 'Black'
                                                tooltip_text: 'Explore joseki sequences where Black plays first.'
                                                is_active: root.explorer_first_player == 'B'
                                                pos_hint: {'center_y': 0.5}
                                                on_left_release: root.set_explorer_first_player('B')

                                    # Row 2: how much is computed. Every change applies immediately.
                                    BoxLayout:
                                        size_hint_y: None
                                        height: dp(27)
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'EvalVis:'
                                                tooltip_text: 'KataGo visits per position.\\nMore is slower but steadier.\\nChanging it re-evaluates the current line straight away.'
                                                size_hint_x: None
                                                width: dp(46)
                                            JosekiParamInput:
                                                id: inp_rollout_visits
                                                text: '24'
                                                tooltip_text: 'KataGo visits per position.\\nApplied as soon as you press Enter or click away.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_eval_visits()
                                                on_focus: if not self.focus: root.apply_explorer_eval_visits()
                                        Widget:
                                            size_hint_x: 1
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'MaxG:'
                                                tooltip_text: 'Target number of matching games kept in the Joseki Tree list.\\nRefills automatically from the sorted pool.'
                                                size_hint_x: None
                                                width: dp(36)
                                            JosekiParamInput:
                                                id: inp_explorer_max_games
                                                text: '15'
                                                tooltip_text: 'Target number of surviving games shown (default 15).\\nRefills from all filtered games as lines narrow.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_max_games()
                                                on_focus: if not self.focus: root.apply_explorer_max_games()
                                        Widget:
                                            size_hint_x: 1
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'Hover:'
                                                tooltip_text: 'Number of variation moves previewed on the board when hovering over a viable candidate stone.'
                                                size_hint_x: None
                                                width: dp(40)
                                            JosekiParamInput:
                                                id: inp_hover_pv_len
                                                text: '12'
                                                tooltip_text: 'Hover variation preview length in moves (default 12).\\nIncludes tenukis and extensions outside the box.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_hover_len()
                                                on_focus: if not self.focus: root.apply_explorer_hover_len()
                                        Widget:
                                            size_hint_x: 1
                                        BoxLayout:
                                            size_hint_x: None
                                            width: self.minimum_width
                                            spacing: dp(4)
                                            JosekiParamLabel:
                                                text: 'BFS:'
                                                tooltip_text: 'Background precompute depth from the line on screen (Breadth-First Search).\\n0 = off\\n1 = default\\n2+ = deeper'
                                                size_hint_x: None
                                                width: dp(28)
                                            JosekiParamInput:
                                                id: inp_bfs_depth
                                                text: '1'
                                                tooltip_text: 'BFS precompute depth from the displayed line.\\n0 skips precompute.\\n2 or more computes deeper layers and saves continuously.'
                                                size_hint_x: None
                                                width: dp(34)
                                                halign: 'center'
                                                on_text_validate: root.apply_explorer_bfs_depth()
                                                on_focus: if not self.focus: root.apply_explorer_bfs_depth()

                                JosekiProgressBar:
                                    max: 1.0
                                    value: root.tree_progress_frac
                                    tooltip_text: 'Current position: progress evaluating the games and candidate moves for the line on screen.\\nThe board is complete when this bar is full.'
                                    size_hint_y: None
                                    height: dp(12)

                                JosekiProgressBar:
                                    max: 1.0
                                    value: root.bfs_progress_frac
                                    bar_h: 4
                                    tooltip_text: root.bfs_bar_tooltip
                                    size_hint_y: None
                                    height: dp(8)

                                Label:
                                    text: root.tree_status_text
                                    font_size: sp(11)
                                    color: Theme.MENU_ITEM_SHORTCUT_COLOR
                                    size_hint_y: None
                                    height: dp(24)
                                    text_size: self.size
                                    halign: 'left'
                                    valign: 'middle'

                            # Matching Games Card (1 Row per Unique Game + Same-Game Valid Turn Stepper)
                            JosekiSectionCard:
                                size_hint_y: 1
                                spacing: dp(5)
                                Label:
                                    text: root.tree_games_header_text
                                    font_size: sp(13)
                                    bold: True
                                    color: Theme.TEXT_COLOR
                                    size_hint_y: None
                                    height: dp(20)
                                    text_size: self.size
                                    halign: 'left'
                                    valign: 'middle'
                                    shorten: True
                                    shorten_from: 'right'

                                RecycleView:
                                    id: tree_games_rv
                                    viewclass: 'JosekiMatchRow'
                                    effect_cls: ScrollEffect
                                    scroll_type: ['bars', 'content']
                                    bar_width: dp(6)
                                    bar_color: Theme.SCROLLBAR_COLOR
                                    RecycleBoxLayout:
                                        default_size: None, dp(33)
                                        default_size_hint: 1, None
                                        size_hint_y: None
                                        height: self.minimum_height
                                        orientation: 'vertical'
                                        spacing: dp(2)

    # Game title: floats just under the board, sized and placed from the board (see `_update_board_chrome`).
    Label:
        id: game_title_row
        text: root.preview_banner_text if board_widget.preview_active else ''
        opacity: 1 if board_widget.preview_active else 0
        font_size: max(1, root.title_font_px)
        bold: True
        color: Theme.PLAY_ANALYZE_TAB_COLOR
        size_hint: None, None
        text_size: self.size
        halign: 'center'
        valign: 'middle'
        shorten: True
        shorten_from: 'right'

    # Floating Hover Explanation Bubble for Right-Panel Controls
    BGBoxLayout:
        id: tooltip_bubble
        size_hint: None, None
        width: dp(270)
        height: tooltip_lbl.texture_size[1] + dp(14) if root.active_tooltip_text else 0
        pos: root.tooltip_pos_x, root.tooltip_pos_y
        opacity: 1 if root.active_tooltip_text else 0
        padding: [dp(9), dp(6), dp(9), dp(6)]
        background_color: [0.11, 0.14, 0.19, 0.97]
        outline_color: Theme.PLAY_ANALYZE_TAB_COLOR
        outline_width: 1.1
        background_radius: dp(4)
        Label:
            id: tooltip_lbl
            text: root.active_tooltip_text
            font_size: sp(11.5)
            color: [0.95, 0.96, 0.98, 1.0]
            text_size: dp(252), None
            halign: 'left'
            valign: 'middle'
"""


class JosekiPopup(Popup):
    """Popup with an X button at the top right (closing it cancels, the same as pressing Escape)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        grid = self.children[0] if self.children else None
        if grid is None or len(grid.children) < 3:
            return
        title_lbl = grid.children[-1]
        grid.remove_widget(title_lbl)
        row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(34), spacing=dp(6))
        close_x = AutoSizedRectangleButton(
            text="X", size_hint_y=None, height=dp(24), padding_x=dp(9), pos_hint={"center_y": 0.5}
        )
        close_x.bind(on_left_release=lambda *_a: self.dismiss())
        title_lbl.bind(height=lambda _l, h: setattr(row, "height", max(dp(34), h)))
        row.add_widget(title_lbl)
        row.add_widget(close_x)
        grid.add_widget(row, index=len(grid.children))
        self.close_x_button = close_x


def _ensure_joseki_kv_loaded() -> None:
    global _JOSEKI_KV_LOADED
    if not _JOSEKI_KV_LOADED:
        Builder.load_string(_JOSEKI_KV)
        _JOSEKI_KV_LOADED = True


class DeepJosekiScreen(Screen):
    """Root screen for Deep Joseki Teacher, hosted inside KaTrainGui's ScreenManager."""

    katrain = ObjectProperty(None, allownone=True)
    board_widget = ObjectProperty(None, allownone=True)
    stage_sm = ObjectProperty(None, allownone=True)
    matches_rv = ObjectProperty(None, allownone=True)
    tree_games_rv = ObjectProperty(None, allownone=True)
    inp_min_rank = ObjectProperty(None, allownone=True)
    inp_max_rank = ObjectProperty(None, allownone=True)
    inp_year_from = ObjectProperty(None, allownone=True)
    inp_year_to = ObjectProperty(None, allownone=True)
    year_preset = StringProperty("all")  # "all", "ai", "pre" or "" for a custom range
    include_unranked_toggle = ObjectProperty(None, allownone=True)
    allow_handicap_toggle = ObjectProperty(None, allownone=True)

    # Explorer & Sort parameter widgets
    inp_explorer_max_loss = ObjectProperty(None, allownone=True)
    inp_min_outside_games = ObjectProperty(None, allownone=True)
    inp_rollout_visits = ObjectProperty(None, allownone=True)
    inp_explorer_max_games = ObjectProperty(None, allownone=True)
    inp_hover_pv_len = ObjectProperty(None, allownone=True)
    inp_bfs_depth = ObjectProperty(None, allownone=True)
    inp_sort_open = ObjectProperty(None, allownone=True)
    inp_sort_mid = ObjectProperty(None, allownone=True)
    inp_sort_end = ObjectProperty(None, allownone=True)
    inp_sort_skill_wt = ObjectProperty(None, allownone=True)
    inp_sort_ideal_rank = ObjectProperty(None, allownone=True)
    inp_sort_thick_wt = ObjectProperty(None, allownone=True)

    active_stage_tab = StringProperty("pattern")  # "pattern" or "tree"
    min_rank_tier = StringProperty("kyu")  # "kyu", "dan", "pro"
    max_rank_tier = StringProperty("pro")  # "kyu", "dan", "pro"
    sort_expanded = BooleanProperty(True)
    explorer_expanded = BooleanProperty(True)
    key_scale = NumericProperty(1.0)
    title_font_px = NumericProperty(14.0)
    title_room_px = NumericProperty(0.0)
    sort_ideal_tier = StringProperty("pro")
    sort_thick_target = StringProperty("B")
    sort_thick_active = BooleanProperty(False)
    sort_summary_text = StringProperty("Skill")
    timeline_label = StringProperty("")
    has_active_save = BooleanProperty(False)
    save_chip_text = StringProperty("Saves...")
    filter_has_run = BooleanProperty(False)
    highlight_opacity_val = NumericProperty(1.0)
    explorer_first_player = StringProperty("W")
    active_tooltip_text = StringProperty("")
    tooltip_pos_x = NumericProperty(0.0)
    tooltip_pos_y = NumericProperty(0.0)

    header_info_text = StringProperty("")
    play_tool_label = StringProperty("Play: B")
    board_footer_hint = StringProperty("")
    explorer_board_hint = StringProperty("Click a move to play it")
    preview_banner_text = StringProperty("")
    preview_turn_label = StringProperty("")
    dataset_summary_text = StringProperty("")
    search_status_text = StringProperty("")
    pattern_searching = BooleanProperty(False)
    pattern_progress_frac = NumericProperty(0.0)

    require_both_ranks = BooleanProperty(True)
    include_unranked = BooleanProperty(False)
    allow_handicap = BooleanProperty(False)

    explorer_seq_text = StringProperty("Line: Start (0 moves)")
    explorer_has_multi_turns = BooleanProperty(False)
    explorer_same_game_turn_text = StringProperty("")
    tree_progress_frac = NumericProperty(0.0)
    bfs_progress_frac = NumericProperty(0.0)
    bfs_bar_tooltip = StringProperty(
        "Precompute (BFS): background look-ahead from the line on screen, local moves only, "
        "so the next clicks load instantly."
    )
    tree_status_text = StringProperty("")
    tree_games_header_text = StringProperty("Matching Games")

    def __init__(self, **kwargs):
        _ensure_joseki_kv_loaded()
        self._updating_rank_widgets = False
        self.datasets = JosekiDatasetCollection()
        self._datasets_initialized = False
        self.current_matches: List[MatchSpan] = []
        self.selected_match_idx: int = -1
        self._last_searched_sig: Optional[Tuple] = None
        self._search_gen: int = 0
        self.explorer_hover_pv_len: int = 12

        self.eval_cache = JosekiEvalCache()
        self.explorer_session: Optional[JosekiExplorerSession] = None
        self.explorer_snapshot: Optional[ExplorerSnapshot] = None
        self.explorer_matched_games: List[MatchedExplorerGame] = []
        self.selected_tree_game_idx: int = 0
        self.selected_game_turn_idx: int = 0
        # Turns away from the anchor turn being shown as the plain game (no joseki line); 0 = at the anchor.
        self.explorer_pre_offset: int = 0
        # Timeline: a turn of the selected game chosen with the slider, as (game id, span, turn).
        self._custom_anchor: Optional[Tuple[str, MatchSpan, int]] = None
        self._timeline_key: Optional[Tuple] = None
        self._timeline_turns: List[int] = []
        self._nav_hold_key: Optional[str] = None
        self._nav_hold_event = None
        self._nav_hold_started: float = 0.0
        self._nav_hold_seen: float = 0.0
        self._highlight_opacity_setup: float = 1.0
        self._highlight_opacity_tree: float = 0.45  # Default to Light (45%) in Joseki Tree view!
        self._tooltip_window_bound: bool = False
        self._tooltip_candidate: str = ""
        self._tooltip_event = None
        self.active_save_store: Optional[JosekiSaveStore] = None
        self._declined_save_pattern_key: Optional[Tuple[int, int, int]] = None
        self._restoring_save_state: bool = False
        self._pending_restore: Optional[Dict] = None
        self._filter_history: List[Dict] = []
        self._sort_detail_label: str = "Skill(9p)×1"
        self._pinned_packs: Optional[List[str]] = None  # game packs the active Save State searches
        self._preferred_selected_game_id: Optional[str] = None

        super().__init__(**kwargs)
        self.board_footer_hint = i18n._("deepjoseki:board_workspace_hint")
        self.search_status_text = i18n._("deepjoseki:search_ready_hint")
        self.tree_status_text = i18n._("deepjoseki:tree_ready_hint")

    def on_kv_post(self, _base_widget):
        if self.board_widget is not None:
            self.board_widget.on_state_changed = self._on_board_state_changed
            self.board_widget.on_explorer_move_clicked = self.explorer_play_move
            self.board_widget.on_explorer_step_back = self.explorer_step_left
            self.board_widget.on_explorer_hover_coord = self._on_explorer_hover_coord
            self._on_board_state_changed()
        # Collapsible panels: body widget -> (its card, its position in the card).
        self._collapsibles: Dict[str, Tuple[Any, Any, int]] = {}
        for name, body_id in (("sort", "sort_body"), ("explorer", "explorer_body")):
            body = self.ids.get(body_id)
            if body is not None and body.parent is not None:
                self._collapsibles[name] = (body, body.parent, body.parent.children.index(body))
        self._apply_panel_expanded("sort", self.sort_expanded)
        self._apply_panel_expanded("explorer", self.explorer_expanded)
        bar, row, ham = self.ids.get("joseki_top_controls"), self.ids.get("key_row"), self.ids.get("joseki_hamburger")
        if bar is not None and row is not None and ham is not None:
            trig = Clock.create_trigger(self._update_board_chrome, 0)
            self._chrome_trigger = trig
            bar.bind(size=trig)
            ham.bind(width=trig)
            row.bind(minimum_width=trig)
            self.bind(play_tool_label=trig)
            if self.board_widget is not None:
                self.board_widget.bind(explorer_mode=trig, preview_active=trig, pos=trig, size=trig)
            trig()

    KEY_SCALE_MIN = 0.4
    KEY_SCALE_MAX = 3.0
    key_balance_width = NumericProperty(0)
    tool_scale = NumericProperty(1.0)
    tool_row_width = NumericProperty(100.0)
    tool_balance_width = NumericProperty(0)
    BOARD_FOR_SCALE_1 = 600.0  # board width (dp) at which the filter view's tools are drawn at their base size
    # Layout of the keys and the game title, as percentages of the drawn board's width.
    KEY_ROW_WIDTH_PCT = 88.0  # width of the key row above the board
    TITLE_FONT_PCT = 2.3  # title font size
    TITLE_ROOM_PCT = 3.0  # extra height kept under the board for the title
    TITLE_DROP_PCT = 1.75  # how far below the middle of that room the title sits

    def _row_width_at(self, row, scale: float, current: float) -> float:
        """Width a row of keys / buttons would have at `scale`, without looking at how its text is drawn now.

        Deriving it from the row's current width fed the result back into itself: text does not scale
        exactly in proportion, so the scale kept hopping between two values and the keys flickered.
        Key caps and dividers scale exactly, so their width divided by the `current` scale is safe; text
        is measured directly at the font size it would have. Stretchy spacers count as nothing.
        """
        from kivy.core.text import Label as CoreLabel

        current = max(0.01, current)
        cache = self.__dict__.setdefault("_key_text_widths", {})
        children = []
        for c in row.children:
            if isinstance(c, BoxLayout):  # a group of keys: count its items as if they sat in the row
                if c.width > 1 and c.opacity > 0:
                    children.extend(c.children)
            else:
                children.append(c)
        while children and (children[0].width <= 1 or children[0].opacity <= 0):
            children.pop(0)
        while children and (children[-1].width <= 1 or children[-1].opacity <= 0):
            children.pop()
        total, count = 0.0, 0
        for c in children:
            count += 1
            if c.size_hint_x is not None:  # a spacer that takes up whatever room is left
                continue
            text = getattr(c, "text", None)
            is_hint = type(c).__name__ == "JosekiKeyHint"
            is_button = text is not None and hasattr(c, "label")
            if c.width <= 1 or c.opacity <= 0 or not text or not (is_hint or is_button):
                total += c.width / current * scale  # arrow and letter caps, dividers, hidden items (zero width)
                continue
            base_font = sp(11.5) if is_hint else (getattr(c, "base_font", None) or sp(12))
            pad = 0.0 if is_hint else (getattr(c, "base_pad", None) or dp(11))
            font_px = round(base_font * scale, 1)
            font_name = c.font_name if is_hint else c.label.font_name
            key = (text, font_name, font_px)
            if key not in cache:
                if len(cache) > 4000:
                    cache.clear()
                lbl = CoreLabel(text=text, font_size=font_px, font_name=font_name)
                lbl.refresh()
                cache[key] = float(lbl.texture.size[0])
            total += cache[key] + 2 * pad * scale
        return total + max(0, count - 1) * dp(4) * scale

    def _update_board_chrome(self, *_args) -> None:
        """Size and place the keys above the board and the game title from the drawn board itself.

        The board is a square centred in its column; the key row is centred on it and takes a set share
        of its width, and the title's font, room and position are shares of the same width. So when the
        window is resized, the board, keys and title all change size together.
        """
        bar, row, ham = self.ids.get("joseki_top_controls"), self.ids.get("key_row"), self.ids.get("joseki_hamburger")
        bw, title = self.board_widget, self.ids.get("game_title_row")
        if bar is None or row is None or ham is None or bw is None or bar.width <= 2 or bw.width <= 2:
            return
        bx, by, side = bw.drawn_board_rect()
        if side <= 2:
            return
        pct = side / 100.0

        by_height = (bar.height - dp(6)) / dp(27)
        bar_left = bar.to_window(bar.x, bar.y)[0]
        bar_centre = bar_left + bar.width / 2
        board_left = bw.to_window(bx, by)[0]
        # A row justified to the board's edges: it starts at the board's left edge (or just after the
        # menu button, where that overlaps the board) and ends at the board's right edge.
        just_left = max(board_left, bar_left + ham.width + bar.spacing + dp(4))
        just_right = min(board_left + side, bar_left + bar.width - bar.padding[2])
        just_width = max(dp(50), just_right - just_left)
        if abs(just_width - self.tool_row_width) > 0.5:
            self.tool_row_width = just_width
        # Each row is centred in its slot of the bar, with a spacer after it. A spacer of the "centred"
        # width puts the row's centre on the bar's centre; every point taken off moves it half a point right.
        just_shift = 2 * ((just_left + just_right) / 2 - bar_centre)

        def justified_scale(r, current: float) -> float:
            """Size that follows the board, shrunk if needed so both ends of row `r` fit with a gap between."""
            sc = min(side / dp(self.BOARD_FOR_SCALE_1), by_height)
            for _ in range(4):
                need = self._row_width_at(r, sc, current) + dp(14) * sc
                if need <= just_width:
                    break
                sc *= just_width / need
            return round(max(self.KEY_SCALE_MIN, sc), 3)

        if bw.explorer_mode:
            # Joseki Tree keys: a share of the board's width, centred on the board, never taller than
            # the bar or wider than the room beside the menu button.
            room = bar.width - 2 * (ham.width + 2 * bar.spacing)
            target = min(room, self.KEY_ROW_WIDTH_PCT * pct)
            new = 1.0
            for _ in range(4):  # text is not perfectly proportional to its font size, so close in on the target
                new *= target / max(1.0, self._row_width_at(row, new, self.key_scale))
            new = round(max(self.KEY_SCALE_MIN, min(self.KEY_SCALE_MAX, by_height, new)), 3)

            # Hidden items at either end of the row (zero width, but still spaced) would pull the
            # visible keys off centre; the spacer absorbs them.
            def hidden_run(children) -> float:
                total = 0.0
                for c in children:
                    if c.width > 1 and c.opacity > 0:
                        break
                    total += c.width + row.spacing
                return total

            trailing, leading = hidden_run(row.children), hidden_run(reversed(row.children))
            balance = max(0.0, ham.width + bar.spacing - bar.padding[2] - trailing + leading)
        else:
            # Filter view, looking at a matched game: `Edit Pattern` left, keys right.
            new = justified_scale(row, self.key_scale)
            balance = max(0.0, ham.width + bar.spacing - bar.padding[2] - just_shift)
        if abs(new - self.key_scale) > 0.002:
            self.key_scale = new
        if abs(balance - self.key_balance_width) > 0.25:
            self.key_balance_width = balance

        # Filter view tools: tool buttons left, undo / redo right, justified the same way.
        tools = self.ids.get("tool_row")
        if tools is not None:
            ts = justified_scale(tools, self.tool_scale)
            if abs(ts - self.tool_scale) > 0.002:
                self.tool_scale = ts
            # One more gap lies to the right of this row than of the key row (the hidden key row's slot).
            tool_balance = max(0.0, ham.width - bar.spacing - bar.padding[2] - just_shift)
            if abs(tool_balance - self.tool_balance_width) > 0.25:
                self.tool_balance_width = tool_balance

        # Title. The room kept for it changes the board's height, which can change the board's size, so
        # small changes are ignored to keep this from chasing its own tail.
        title_room = max(0.0, self.TITLE_ROOM_PCT * pct)
        if abs(title_room - self.title_room_px) > 1.0:
            self.title_room_px = title_room
        self.title_font_px = max(1.0, round(self.TITLE_FONT_PCT * pct, 1))
        if title is not None:
            h = self.title_font_px * 1.5
            centre_y = by - self.title_room_px / 2 - self.TITLE_DROP_PCT * pct
            wx, wy = bw.to_window(bx, centre_y - h / 2)
            title.size = (side, h)
            title.pos = self.to_widget(wx, wy)

    def on_sort_expanded(self, *_args) -> None:
        self._apply_panel_expanded("sort", self.sort_expanded)

    def on_explorer_expanded(self, *_args) -> None:
        self._apply_panel_expanded("explorer", self.explorer_expanded)

    def _apply_panel_expanded(self, name: str, expanded: bool) -> None:
        """Show or hide a panel's rows by adding / removing them from the panel.

        Merely shrinking the rows to zero height left invisible controls lying over the header,
        where they swallowed the click that should have re-expanded the panel.
        """
        entry = getattr(self, "_collapsibles", {}).get(name)
        if entry is None:
            return
        body, card, index = entry
        if expanded and body.parent is None:
            card.add_widget(body, index=min(index, len(card.children)))
        elif not expanded and body.parent is not None:
            card.remove_widget(body)

    def on_pre_enter(self, *_args):
        win = self.get_root_window()
        if win is not None and not self._tooltip_window_bound:
            win.bind(mouse_pos=self._on_window_mouse_pos_tooltip)
            self._tooltip_window_bound = True
        if not self._datasets_initialized:
            self._datasets_initialized = True
            self._reload_datasets_async()
        if self.active_stage_tab == "tree":
            if self.explorer_session is not None:
                eng = getattr(self.katrain, "engine", None) if self.katrain else None
                self.explorer_session.resume(engine=eng)
                self._sync_explorer_board_display()
            elif self.board_widget is not None and self.board_widget.mask_bb != 0 and self.current_matches:
                self.init_explorer_session(force=False, preserve_line=True)

    def on_leave(self, *_args):
        self._hide_tooltip()
        self._stop_nav_hold()
        if self.explorer_session is not None:
            self.explorer_session.pause()
        if self.active_save_store is not None:
            self._sync_save_ui_settings()
            self.active_save_store.flush_sync()

    TOOLTIP_DELAY_SEC = 0.5

    def _hide_tooltip(self) -> None:
        self._tooltip_candidate = ""
        if self._tooltip_event is not None:
            self._tooltip_event.cancel()
            self._tooltip_event = None
        self.active_tooltip_text = ""

    def _on_window_mouse_pos_tooltip(self, _window, pos) -> None:
        if (
            not self.get_root_window()
            or (self.katrain and not self.katrain.is_deep_joseki_active)
            or (self.katrain and self.katrain.popup_open is not None)
        ):
            self._hide_tooltip()
            return
        # No hover explanations over the board itself; the bars above and below it have them.
        bw = self.board_widget
        if bw is not None:
            bw_right, bw_top = bw.to_window(bw.right, bw.top)
            _bx, bw_bottom = bw.to_window(bw.x, bw.y)
            if pos[0] <= bw_right and bw_bottom <= pos[1] <= bw_top:
                self._hide_tooltip()
                return

        bubble_widget = self.ids.get("tooltip_bubble")
        found_tip = ""
        # Depth-first search so child controls take precedence over parent containers
        stack = [self]
        while stack:
            w = stack.pop()
            if w is bubble_widget:
                continue
            # Disabled controls still explain themselves (e.g. why the Joseki Tree tab is unavailable).
            if getattr(w, "opacity", 1.0) <= 0.01:
                continue
            if w.height <= 1 or w.width <= 1:
                continue
            # Do not walk into unselected ScreenManager screens
            if isinstance(w, Screen) and w is not self and w.parent is not None:
                if getattr(w.parent, "current", w.name) != w.name:
                    continue
            px, py = w.to_parent(*w.to_widget(*pos))
            if w.collide_point(px, py):
                tip = getattr(w, "tooltip_text", "")
                if tip:
                    found_tip = str(tip)
                for ch in reversed(w.children):
                    stack.append(ch)

        if found_tip != self._tooltip_candidate:
            # Hover text only appears after the pointer has rested on a control for half a second.
            self._tooltip_candidate = found_tip
            if self._tooltip_event is not None:
                self._tooltip_event.cancel()
                self._tooltip_event = None
            self.active_tooltip_text = ""
            if found_tip:
                self._tooltip_event = Clock.schedule_once(
                    lambda _dt, tip=found_tip: setattr(self, "active_tooltip_text", tip), self.TOOLTIP_DELAY_SEC
                )
        if found_tip:
            sx, sy = self.to_widget(*pos)
            bubble_w = float(dp(274))
            bubble_h = float(self.ids.tooltip_bubble.height) if "tooltip_bubble" in self.ids else float(dp(56))
            tx = max(float(dp(8)), min(float(self.width) - bubble_w - float(dp(8)), sx - bubble_w - float(dp(12))))
            ty = max(float(dp(8)), min(float(self.height) - bubble_h - float(dp(8)), sy - bubble_h - float(dp(8))))
            self.tooltip_pos_x = tx
            self.tooltip_pos_y = ty

    def open_nav_drawer(self):
        if self.katrain and self.katrain.nav_drawer:
            self.katrain.nav_drawer.set_state("open")

    def return_to_game(self):
        self.exit_to_main_mode(None)

    def build_displayed_move_tree(self) -> Tuple[Optional[GameNode], Optional[GameNode]]:
        """Export whatever game/board state is currently displayed on `board_widget` as `(root_node, target_node)`."""
        bw = self.board_widget
        if bw is None:
            return None, None

        def _coord_sgf(c):
            if c is None:
                return ""
            x, y = c
            return chr(97 + x) + chr(97 + (BOARD_SIZE - 1 - y))

        # 1. Previewing a matched game (optionally with Explorer sequence or variation overlaid)
        if bw.preview_active and bw.preview_data is not None:
            sgf_str = bw.preview_data.to_sgf_string()
            root_node = KaTrainSGF.parse_sgf(sgf_str)
            target_turn = max(0, int(bw.preview_turn))
            cur = root_node
            step = 0
            while step < target_turn and cur.children:
                cur = cur.children[0]
                if cur.moves or cur.placements or cur.clear_placements:
                    step += 1

            if bw.explorer_mode and bw.explorer_seq:
                for e_player, e_coord in bw.explorer_seq:
                    cur = cur.play(Move(e_coord, player=e_player))
            elif bw.variation_node is not None and bw.ai_overlay is not None and target_turn == bw.ai_overlay.turn:
                for v_player, v_coord, _v_gtp in bw.variation_node.sequence_from_root():
                    cur = cur.play(Move(v_coord, player=v_player))

            return root_node, cur

        # 2. Viewing a Joseki Variation Tree node on the pattern setup board
        if bw.variation_mode and bw.variation_node is not None:
            seq = bw.variation_node.sequence_from_root()
            next_p = bw.next_play_color
            if not seq and bw.variation_node.children:
                first_child = next(iter(bw.variation_node.children.values()))
                if first_child.player in ("B", "W"):
                    next_p = first_child.player

            parts = ["(;FF[4]GM[1]SZ[19]KM[6.5]RU[japanese]"]
            if bw.user_black_bb:
                parts.append("AB" + "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(bw.user_black_bb)))
            if bw.user_white_bb:
                parts.append("AW" + "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(bw.user_white_bb)))
            if not seq:
                parts.append(f"PL[{next_p}]")
            for v_player, v_coord, _v_gtp in seq:
                parts.append(f";{v_player}[{_coord_sgf(v_coord)}]")
            parts.append(")")
            root_node = KaTrainSGF.parse_sgf("".join(parts))
            cur = root_node
            while cur.children:
                cur = cur.children[0]
            return root_node, cur

        # 3. Pattern Setup Board (stones placed/played by user)
        parts = ["(;FF[4]GM[1]SZ[19]KM[6.5]RU[japanese]"]
        if bw.user_black_bb:
            parts.append("AB" + "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(bw.user_black_bb)))
        if bw.user_white_bb:
            parts.append("AW" + "".join(f"[{_coord_sgf(c)}]" for c in bb_to_coords(bw.user_white_bb)))
        parts.append(f"PL[{bw.next_play_color}]")
        parts.append(")")
        root_node = KaTrainSGF.parse_sgf("".join(parts))
        return root_node, root_node

    def exit_to_main_mode(self, target_mode: Optional[str] = None) -> None:
        self._hide_tooltip()
        if self.explorer_session is not None:
            # Pause (do NOT destroy!) the explorer session so returning from Analysis/Play
            # preserves the active joseki sequence, arrow-key navigation, and game selection!
            self.explorer_session.pause()
        if not self.katrain:
            return
        # Only overwrite KaTrain's game state when explicitly switching to Analysis mode;
        # switching to Play (or Back) preserves the user's Play game untouched!
        root_node: Optional[GameNode] = None
        target_node: Optional[GameNode] = None
        mode_const = None
        if target_mode == "play":
            mode_const = MODE_PLAY
        elif target_mode == "analyze":
            mode_const = MODE_ANALYZE
            root_node, target_node = self.build_displayed_move_tree()
        self.katrain.close_deep_joseki_view(
            move_tree=root_node,
            target_node=target_node,
            target_mode=mode_const,
        )

    def set_highlight_opacity(self, val: float) -> None:
        clamped = max(0.0, min(1.0, float(val)))
        self.highlight_opacity_val = clamped
        if self.active_stage_tab == "tree":
            self._highlight_opacity_tree = clamped
        else:
            self._highlight_opacity_setup = clamped

    def on_highlight_slider_changed(self, val: float) -> None:
        if abs(float(val) - float(self.highlight_opacity_val)) > 1e-4:
            self.set_highlight_opacity(val)

    def _current_search_signature(self) -> Optional[Tuple]:
        bw = self.board_widget
        if bw is None:
            return None
        return (
            bw.mask_bb,
            bw.user_black_bb,
            bw.user_white_bb,
            self.current_rank_filter(),
            bool(self.allow_handicap),
            self.current_year_range(),
            len(self.datasets.games),
            tuple(self._pinned_packs or ()) if self.active_save_store is not None else (),
        )

    def switch_stage_tab(self, tab_name: str) -> None:
        self.active_stage_tab = tab_name
        if self.stage_sm is not None:
            self.stage_sm.transition = NoTransition()
            self.stage_sm.current = tab_name
        bw = self.board_widget
        if tab_name == "tree":
            self.highlight_opacity_val = self._highlight_opacity_tree
            cur_sig = self._current_search_signature()
            if self._last_searched_sig != cur_sig:
                self.run_pattern_search_async(then_init_tree=True)
            elif self.explorer_session is None:
                self.init_explorer_session(force=True)
            else:
                eng = getattr(self.katrain, "engine", None) if self.katrain else None
                self.explorer_session.resume(engine=eng)
                self._sync_explorer_board_display()
        else:
            self.highlight_opacity_val = self._highlight_opacity_setup
            if self.explorer_session is not None:
                self.explorer_session.pause()
            if bw is not None and bw.explorer_mode:
                bw.exit_explorer_mode()
                if 0 <= self.selected_match_idx < len(self.current_matches):
                    self.select_match_index(self.selected_match_idx)
                else:
                    bw.exit_preview()

    def set_tool(self, mode: str) -> None:
        if self.board_widget is not None:
            self.board_widget.tool_mode = mode

    # --- Keyboard navigation (Up/Down selects games, Left/Right steps moves) ---

    def _any_text_input_focused(self) -> bool:
        stack = list(self.children)
        while stack:
            w = stack.pop()
            if isinstance(w, TextInput) and w.focus:
                return True
            stack.extend(getattr(w, "children", []))
        return False

    def explorer_step_game_turn(self, delta: int) -> None:
        """W / S: move `delta` turns through the selected game, every turn, without skipping any."""
        anchor = self._current_anchor()
        if anchor is None or self.active_stage_tab != "tree":
            self._stop_nav_hold()
            return
        self.explorer_seek_turn(anchor[2] + self.explorer_pre_offset + int(delta), snap=False)

    def explorer_step_viable_turn(self, delta: int) -> None:
        """Move to the previous / next turn of the selected game where the line works (wraps around)."""
        anchor, sess = self._current_anchor(), self.explorer_session
        if anchor is None or sess is None or self.active_stage_tab != "tree":
            return
        oks = sorted(t for t, v in sess.span_status().items() if v == "ok")
        if not oks:
            return
        shown = anchor[2] + self.explorer_pre_offset
        if delta > 0:
            nxt = next((t for t in oks if t > shown), oks[0])
        else:
            nxt = next((t for t in reversed(oks) if t < shown), oks[-1])
        if nxt != shown or self.explorer_pre_offset != 0:
            self.explorer_seek_turn(nxt)

    NAV_HOLD_DELAY_SEC = 0.25  # how long W / S / A / D must be held before it starts repeating
    NAV_REPEAT_SEC = 0.03  # pace once it repeats (the same for all four keys)

    def _nav_step(self, key: str, shift: bool = False) -> None:
        if key in ("w", "s"):
            self.explorer_step_game_turn((1 if key == "w" else -1) * (10 if shift else 1))
        else:
            self.explorer_step_viable_turn(-1 if key == "a" else 1)

    def _start_nav_hold(self, key: str, shift: bool) -> None:
        """Step once now, then keep stepping while the key stays down.

        Our own timer is used instead of the keyboard's auto-repeat so the delay and pace are the same
        for every key and on every computer; the keyboard's repeated key-down events are ignored.
        """
        self._stop_nav_hold()
        self._nav_hold_key = key
        self._nav_hold_started = time.time()
        self._nav_step(key, shift)

        def tick(_dt):
            # Safety net for a missed key-up (e.g. the window lost focus): a held key keeps sending
            # key-down events, so if they have stopped arriving the key is no longer down.
            now = time.time()
            if now - self._nav_hold_started > 1.5 and now - self._nav_hold_seen > 0.75:
                self._stop_nav_hold()
                return
            self._nav_step(key, shift)

        def begin(_dt):
            self._nav_hold_event = Clock.schedule_interval(tick, self.NAV_REPEAT_SEC)

        self._nav_hold_event = Clock.schedule_once(begin, self.NAV_HOLD_DELAY_SEC)

    def _stop_nav_hold(self) -> None:
        if self._nav_hold_event is not None:
            self._nav_hold_event.cancel()
            self._nav_hold_event = None
        self._nav_hold_key = None

    def on_key_up(self, keycode) -> None:
        if keycode[1] == self._nav_hold_key:
            self._stop_nav_hold()

    def press_nav_key(self, key: str) -> None:
        """A clickable key cap above the board: behaves exactly like pressing that key."""
        self.on_key_down((0, key), [])

    def on_key_down(self, keycode, modifiers) -> bool:
        if self._any_text_input_focused():
            return False
        key = keycode[1]
        shift = "shift" in modifiers
        bw = self.board_widget

        # In Tab 3 (Joseki Line Explorer):
        # - Left / Right: take back / re-place joseki moves (the line only)
        # - W / S: one turn forward / back through the game; A / D: previous / next turn where the line works
        # - Up / Down: select the previous / next game
        if self.active_stage_tab == "tree":
            if key == "left":
                self.explorer_step_left(step=10 if shift else 1)
                return True
            if key == "right":
                self.explorer_step_right(step=10 if shift else 1)
                return True
            if key in ("w", "s", "a", "d"):
                # W / S: one turn forward / back through the game. A / D: previous / next turn where the
                # line works. All four repeat the same way while held (see `_start_nav_hold`).
                self._nav_hold_seen = time.time()
                if self._nav_hold_key != key:
                    self._start_nav_hold(key, shift)
                return True
            if key in ("up", "down") and self.explorer_matched_games:
                delta = -1 if key == "up" else 1
                nxt = max(0, min(len(self.explorer_matched_games) - 1, self.selected_tree_game_idx + delta))
                self.select_tree_game_index(nxt)
                self._scroll_rv_to_index(self.tree_games_rv, nxt, len(self.explorer_matched_games))
                return True
            return False

        if key in ("up", "down"):
            delta = -1 if key == "up" else 1
            if self.active_stage_tab == "pattern" and self.current_matches:
                nxt = max(0, min(len(self.current_matches) - 1, self.selected_match_idx + delta))
                if self.selected_match_idx < 0:
                    nxt = 0
                self.select_match_index(nxt)
                self._scroll_rv_to_index(self.matches_rv, nxt, len(self.current_matches))
                return True

        if bw is not None and not bw.preview_active and self.active_stage_tab == "pattern":
            # Setting up the pattern: arrow keys undo / redo stones and highlight boxes.
            if key == "left":
                bw.undo()
                return True
            if key == "right":
                bw.redo()
                return True

        if bw is not None and bw.preview_active:
            if key == "left":
                bw.step_preview(-10 if shift else -1)
                return True
            if key == "right":
                bw.step_preview(10 if shift else 1)
                return True
            if key == "home":
                self.jump_preview("span_start")
                return True
            if key == "end":
                self.jump_preview("span_end")
                return True
            if key == "escape":
                bw.exit_preview()
                return True

        return False

    @staticmethod
    def _scroll_rv_to_index(rv, idx: int, total: int) -> None:
        if rv is None or total <= 0 or not rv.children:
            return
        layout = rv.children[0]
        content_h = float(layout.height)
        view_h = float(rv.height)
        if view_h <= 1.0:
            return
        # When all items fit inside the viewport, stay pinned at top (scroll_y = 1.0)
        # so rows never shift downward or bounce back up.
        if content_h <= view_h + 1.0:
            if rv.scroll_y != 1.0:
                rv.scroll_y = 1.0
            return

        scrollable = content_h - view_h
        row_step = content_h / max(1, total)
        row_top = idx * row_step
        row_bot = (idx + 1) * row_step

        cur_top = (1.0 - float(rv.scroll_y)) * scrollable
        cur_bot = cur_top + view_h

        if row_top < cur_top:
            new_top = row_top
        elif row_bot > cur_bot:
            new_top = row_bot - view_h
        else:
            return

        rv.scroll_y = max(0.0, min(1.0, 1.0 - (new_top / scrollable)))

    def _on_board_state_changed(self) -> None:
        bw = self.board_widget
        if bw is None:
            return
        self.play_tool_label = f"Play: {bw.next_play_color}"
        pts = bw.mask_point_count
        st_in = bw.stones_in_mask_count
        quad = bw.target_quadrant_label
        self.header_info_text = (
            f"Quadrant: {quad}  |  Highlight: {pts} pts ({len(bw.region_ops)} boxes, {st_in} stones)"
        )
        if (
            not bw.preview_active
            and not bw.explorer_mode
            and not self._restoring_save_state
            and self.active_save_store is not None
            and not self.active_save_store.pattern.matches(bw.user_black_bb, bw.user_white_bb, bw.mask_bb)
        ):
            # Filter pattern changed -> flush & detach old save state (strictly 1 filter pattern per save state!)
            self.detach_save_state()

        if bw.preview_active and bw.preview_data is not None:
            sp_obj = bw.preview_data.span
            t = int(bw.preview_turn)
            total_t = sp_obj.game.num_turns
            in_span = sp_obj.start_turn <= t <= sp_obj.end_turn
            tag = " [IN SPAN]" if in_span else ""
            mv_txt = "Start"
            if 1 <= t <= len(bw.preview_data.moves_user):
                mp, mc = bw.preview_data.moves_user[t - 1]
                mv_txt = f"{mp} {coord_to_gtp(mc)}"
            self.preview_turn_label = f"Turn {t}/{total_t} ({mv_txt}){tag}"
            br = format_rank_val(sp_obj.mapped_black_rank)
            wr = format_rank_val(sp_obj.mapped_white_rank)
            ai_tag = ""
            if bw.ai_overlay is not None:
                best_m = bw.ai_overlay.best_local_move
                loss_s = "TOP" if best_m.is_global_best else f"-{max(0.0, best_m.points_lost):.2f}pt"
                ai_tag = f" | AI T{bw.ai_overlay.turn}: {bw.ai_overlay.player_to_move}->{best_m.move_gtp} ({loss_s})"
            self.preview_banner_text = (
                f"B({br}) {sp_obj.mapped_black_name} vs W({wr}) {sp_obj.mapped_white_name} "
                f"| {sp_obj.game.year or 'year unknown'}"
                + ("" if bw.explorer_mode else f" | Span T{sp_obj.start_turn}-T{sp_obj.end_turn}{ai_tag}")
            )

    # --- Dataset loading, pack toggling, downloading & importing ---

    def _update_dataset_summary(self) -> None:
        statuses = self.datasets.list_pack_statuses()
        dl_packs = [s for s in statuses if s.is_downloaded]
        en_packs = [s for s in dl_packs if s.is_enabled]
        total = len(self.datasets.games)
        if total == 0:
            if dl_packs and not en_packs:
                self.dataset_summary_text = (
                    f"0 games in use ({len(dl_packs)} sources available, all off). Click Import Games..."
                )
            else:
                self.dataset_summary_text = i18n._("deepjoseki:no_datasets_loaded")
            return
        bands = self.datasets.rank_band_counts()
        pack_tag = f"{len(en_packs)} of {len(dl_packs)} sources on" if dl_packs else "active"
        self.dataset_summary_text = (
            f"Using {total:,} games ({pack_tag})\n"
            f"DDK: {bands['ddk']:,} | SDK: {bands['sdk']:,} | Dan: {bands['dan']:,} | Pro: {bands['pro']:,}"
        )

    def _reload_datasets_async(self) -> None:
        self.dataset_summary_text = "Loading indexed datasets..."

        def _worker():
            self.datasets.reload_all()
            Clock.schedule_once(lambda _dt: self._update_dataset_summary(), 0)

        threading.Thread(target=_worker, daemon=True).start()

    def open_import_games_popup(self, start_tab: str = "games") -> None:
        """One place for game sources: your SGF folders + downloaded packs (tab 1) and downloading packs (tab 2)."""
        from kivy.uix.label import Label

        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))
        tabs_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(32), spacing=dp(6))
        tab_btns = {
            "games": AutoSizedRectangleButton(text="Your Games", size_hint_y=None, height=dp(30), padding_x=dp(16)),
            "download": AutoSizedRectangleButton(
                text="Download Packs", size_hint_y=None, height=dp(30), padding_x=dp(16)
            ),
        }
        add_folder_btn = AutoSizedRectangleButton(
            text="Add Folder...", size_hint_y=None, height=dp(30), padding_x=dp(12)
        )
        enable_all_btn = AutoSizedRectangleButton(text="Enable All", size_hint_y=None, height=dp(30), padding_x=dp(10))
        tabs_row.add_widget(tab_btns["games"])
        tabs_row.add_widget(tab_btns["download"])
        tabs_row.add_widget(Widget(size_hint_x=1))
        tabs_row.add_widget(add_folder_btn)
        tabs_row.add_widget(enable_all_btn)

        status_lbl = Label(
            text="",
            size_hint_y=None,
            height=dp(22),
            color=Theme.TEXT_COLOR,
            font_size=sp(12),
            halign="left",
            valign="middle",
            shorten=True,
            shorten_from="right",
        )
        status_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        pbar = JosekiProgressBar(max=1.0, value=0.0, size_hint_y=None, height=dp(12))
        scroll = ScrollView(size_hint=(1, 1))
        rows = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        rows.bind(minimum_height=rows.setter("height"))
        scroll.add_widget(rows)
        close_btn = AutoSizedRectangleButton(
            text="Close", size_hint_y=None, height=dp(34), padding_x=dp(20), pos_hint={"right": 1.0}
        )
        box.add_widget(tabs_row)
        box.add_widget(status_lbl)
        box.add_widget(pbar)
        box.add_widget(scroll)
        box.add_widget(close_btn)
        popup = JosekiPopup(
            title="Import Games",
            content=box,
            size_hint=(None, None),
            size=(dp(860), dp(560)),
            background_color=Theme.BACKGROUND_COLOR,
        )
        state = {"tab": start_tab, "busy": False}
        HINTS = {
            "games": "Folders are read in place (SGF files are never copied or moved). Turn any source ON or OFF.",
            "download": "Download ready-made packs of human games. Downloaded packs appear under Your Games.",
        }

        def _after_change(msg: str) -> None:
            self._update_dataset_summary()
            status_lbl.text = f"{msg} {len(self.datasets.games):,} games in use."
            pbar.value = 0.0
            _rebuild()
            if self.board_widget is not None and self.board_widget.mask_bb != 0 and self.filter_has_run:
                self.run_pattern_search_async(then_init_tree=(self.active_stage_tab == "tree"))

        def _run(action_fn, working: str, done: str) -> None:
            """Run a (possibly slow) source change off the UI thread, then refresh."""
            if state["busy"]:
                return
            state["busy"] = True
            status_lbl.text = working
            _rebuild()

            def _w():
                err = ""
                try:
                    action_fn()
                except Exception as exc:
                    err = str(exc)

                def _ui(_dt):
                    state["busy"] = False
                    _after_change(f"Error: {err}." if err else done)

                Clock.schedule_once(_ui, 0)

            threading.Thread(target=_w, daemon=True).start()

        def _progress(msg: str, frac: float) -> None:
            def _ui(_dt):
                status_lbl.text = msg
                pbar.value = frac

            Clock.schedule_once(_ui, 0)

        def _add_folder(path: str) -> None:
            folder = Path(path)

            def _do():
                pid = self.datasets.add_user_folder(folder)
                self.datasets.disabled_pack_ids.discard(pid)
                self.datasets._save_selection_prefs()
                self.datasets.sync_user_folders(
                    progress_cb=lambda name, d, t: _progress(
                        f"Reading {name}: {d:,} of {t:,} SGF files...", d / max(1, t)
                    )
                )
                self.datasets.reload_all(sync_folders=False)

            _run(_do, f"Discovering SGF files in {folder}...", f"Added folder {folder.name}.")

        def _open_folder_picker(*_a) -> None:
            from katrain.gui.widgets.filebrowser import I18NFileBrowser

            home = os.path.expanduser("~")
            lay = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(10))
            hint = Label(
                text="Open the folder you want, then click Use This Folder. Its .sgf files (and subfolders) are used in place.",
                size_hint_y=None,
                height=dp(24),
                color=Theme.TEXT_COLOR,
                font_size=sp(12),
                halign="left",
                valign="middle",
            )
            hint.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            fb = I18NFileBrowser(
                select_string="Open",
                dirselect=True,
                file_must_exist=True,
                filters=["*.sgf"],
                path=home,
                favorites=[
                    (p, n) for p, n in ((os.path.join(home, "Desktop"), "Desktop"), (home, "Home")) if os.path.isdir(p)
                ],
            )
            chosen_lbl = Label(
                text="",
                size_hint_x=1,
                color=Theme.PLAY_ANALYZE_TAB_COLOR,
                font_size=sp(12),
                halign="left",
                valign="middle",
            )
            chosen_lbl.shorten = True
            chosen_lbl.shorten_from = "left"
            chosen_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            use_btn = AutoSizedRectangleButton(
                text="Use This Folder",
                size_hint_y=None,
                height=dp(32),
                padding_x=dp(16),
                background_color=Theme.PLAY_ANALYZE_TAB_COLOR,
                text_color=Theme.BOX_BACKGROUND_COLOR,
            )
            cancel_btn = AutoSizedRectangleButton(text="Cancel", size_hint_y=None, height=dp(32), padding_x=dp(14))
            bottom = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(34), spacing=dp(8))
            bottom.add_widget(chosen_lbl)
            bottom.add_widget(cancel_btn)
            bottom.add_widget(use_btn)
            lay.add_widget(hint)
            lay.add_widget(fb)
            lay.add_widget(bottom)
            picker = JosekiPopup(
                title="Add Folder of SGF Games",
                content=lay,
                size_hint=(None, None),
                size=(dp(920), dp(640)),
                background_color=Theme.BACKGROUND_COLOR,
            )

            def _target() -> str:
                # A folder highlighted in the list wins; otherwise the folder currently open.
                sel = fb.selection[0] if fb.selection else ""
                if sel and os.path.isdir(sel):
                    return os.path.abspath(sel)
                return os.path.abspath(fb.path)

            def _show_target(*_args) -> None:
                chosen_lbl.text = f"Folder: {_target()}"

            def _use(*_args) -> None:
                target = _target()
                if not os.path.isdir(target):
                    return
                picker.dismiss()
                _add_folder(target)

            fb.bind(path=_show_target, selection=_show_target)
            use_btn.bind(on_left_release=_use)
            cancel_btn.bind(on_left_release=lambda *_a: picker.dismiss())
            picker._joseki_browser = fb  # used by automated UI checks
            _show_target()
            picker.open()

        def _download(pack: BuiltinDatasetPack) -> None:
            def _do():
                download_builtin_pack(pack, status_cb=_progress)
                self.datasets.disabled_pack_ids.discard(pack.pack_id)
                self.datasets._save_selection_prefs()
                self.datasets.reload_all()

            _run(_do, f"Downloading {pack.title}...", f"Downloaded {pack.title}.")

        def _btn(text: str, on_press, primary: bool = False, disabled: bool = False):
            b = AutoSizedRectangleButton(
                text=text,
                size_hint_y=None,
                height=dp(30),
                padding_x=dp(12),
                pos_hint={"center_y": 0.5},
                disabled=disabled or state["busy"],
                background_color=Theme.PLAY_ANALYZE_TAB_COLOR if primary else Theme.BACKGROUND_COLOR,
                text_color=Theme.BOX_BACKGROUND_COLOR if primary else Theme.TEXT_COLOR,
            )
            b.bind(on_left_release=lambda *_a: on_press())
            return b

        def _card(title: str, sub: str, active: bool, buttons) -> BGBoxLayout:
            card = BGBoxLayout(
                orientation="horizontal",
                size_hint_y=None,
                height=dp(58),
                padding=[dp(10), dp(5)],
                spacing=dp(8),
                background_color=Theme.LIGHTER_BACKGROUND_COLOR if active else Theme.BOX_BACKGROUND_COLOR,
                outline_color=Theme.PLAY_ANALYZE_TAB_COLOR if active else Theme.BUTTON_INACTIVE_COLOR,
                outline_width=1.2 if active else 1.0,
            )
            info = BoxLayout(orientation="vertical", size_hint_x=1)
            for txt, size, col, bold, va in (
                (title, sp(13), Theme.TEXT_COLOR, True, "bottom"),
                (sub, sp(11.5), Theme.MENU_ITEM_SHORTCUT_COLOR, False, "top"),
            ):
                lbl = Label(text=txt, font_size=size, color=col, bold=bold, halign="left", valign=va, shorten=True)
                lbl.shorten_from = "right"
                lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
                info.add_widget(lbl)
            card.add_widget(info)
            for b in buttons:
                card.add_widget(b)
            return card

        def _section(text: str, with_line: bool) -> BoxLayout:
            sec = BoxLayout(orientation="vertical", size_hint_y=None, height=dp(34 if with_line else 22))
            if with_line:
                sec.add_widget(Widget(size_hint_y=None, height=dp(6)))
                sec.add_widget(
                    BGBoxLayout(size_hint_y=None, height=dp(1.5), background_color=Theme.BUTTON_BORDER_COLOR)
                )
                sec.add_widget(Widget(size_hint_y=None, height=dp(4)))
            lbl = Label(text=text, font_size=sp(12), bold=True, color=Theme.PLAY_ANALYZE_TAB_COLOR, halign="left")
            lbl.valign = "middle"
            lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            sec.add_widget(lbl)
            return sec

        def _note(text: str) -> Label:
            lbl = Label(text=text, size_hint_y=None, height=dp(30), font_size=sp(11.5), halign="left", valign="middle")
            lbl.color = Theme.MENU_ITEM_SHORTCUT_COLOR
            lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            return lbl

        def _toggle_buttons(st):
            return [
                _btn(
                    "ON" if st.is_enabled else "OFF",
                    lambda pid=st.pack_id, cur=st.is_enabled, t=st.title: _run(
                        lambda: self.datasets.set_pack_enabled(pid, not cur),
                        f"Turning {t} {'off' if cur else 'on'}...",
                        f"Turned {t} {'off' if cur else 'on'}.",
                    ),
                    primary=st.is_enabled,
                    disabled=not st.is_available,
                ),
                _btn(
                    "Only",
                    lambda pid=st.pack_id, t=st.title: _run(
                        lambda: self.datasets.enable_only_pack(pid), f"Using only {t}...", f"Using only {t}."
                    ),
                    disabled=not st.is_available,
                ),
            ]

        def _rebuild() -> None:
            tab = state["tab"]
            for key, b in tab_btns.items():
                on = key == tab
                b.background_color = Theme.PLAY_ANALYZE_TAB_COLOR if on else Theme.BACKGROUND_COLOR
                b.text_color = Theme.BOX_BACKGROUND_COLOR if on else Theme.TEXT_COLOR
            add_folder_btn.disabled = state["busy"] or tab != "games"
            add_folder_btn.opacity = 1 if tab == "games" else 0
            enable_all_btn.disabled = state["busy"] or tab != "games"
            enable_all_btn.opacity = 1 if tab == "games" else 0
            if not state["busy"] and (not status_lbl.text or status_lbl.text in HINTS.values()):
                status_lbl.text = HINTS[tab]
            rows.clear_widgets()
            statuses = self.datasets.list_pack_statuses()

            if tab == "download":
                builtin = [x for x in statuses if x.builtin_pack is not None]
                for st in sorted(builtin, key=lambda x: x.is_downloaded):  # not-yet-downloaded packs first
                    if st.is_downloaded:
                        tail = [_btn("Downloaded", lambda: None, disabled=True)]
                        sub = f"{st.description}  |  {st.game_count:,} games"
                    else:
                        tail = [_btn("Download", lambda bp=st.builtin_pack: _download(bp), primary=True)]
                        sub = st.description
                    rows.add_widget(_card(st.title, sub, False, tail))
                return

            folders = [x for x in statuses if x.kind == "folder"]
            packs = [x for x in statuses if x.kind != "folder" and x.is_downloaded]
            rows.add_widget(_section("Your folders", with_line=False))
            if not folders:
                rows.add_widget(_note("No folders yet. Click Add Folder... to use your own SGF games."))
            for st in folders:
                state_txt = (
                    "Folder not found, its games are not in use"
                    if not st.is_available
                    else f"{st.game_count:,} games" + ("" if st.is_enabled else " (off)")
                )
                sub = f"{st.folder_path}  |  {state_txt}"
                extra = [
                    _btn(
                        "Remove",
                        lambda pid=st.pack_id, t=st.title: _run(
                            lambda: (self.datasets.remove_user_folder(pid), self.datasets.reload_all()),
                            f"Removing {t}...",
                            f"Removed {t} (your SGF files were not touched).",
                        ),
                    )
                ]
                rows.add_widget(_card(st.title, sub, st.is_enabled, [*_toggle_buttons(st), *extra]))

            rows.add_widget(_section("Downloaded packs", with_line=True))
            if not packs:
                rows.add_widget(_note("No packs downloaded yet. See the Download Packs tab."))
            for st in packs:
                sub = f"{st.description}  |  {st.game_count:,} games" + ("" if st.is_enabled else " (off)")
                rows.add_widget(_card(st.title, sub, st.is_enabled, _toggle_buttons(st)))

        def _switch(tab: str) -> None:
            state["tab"] = tab
            if not state["busy"]:
                status_lbl.text = HINTS[tab]
            _rebuild()

        tab_btns["games"].bind(on_left_release=lambda *_a: _switch("games"))
        tab_btns["download"].bind(on_left_release=lambda *_a: _switch("download"))
        add_folder_btn.bind(on_left_release=_open_folder_picker)
        enable_all_btn.bind(
            on_left_release=lambda *_a: _run(
                self.datasets.enable_all_packs, "Enabling everything...", "Enabled everything."
            )
        )
        close_btn.bind(on_left_release=lambda *_a: popup.dismiss())
        popup._joseki_add_folder = _add_folder  # used by automated UI checks
        _rebuild()
        popup.open()

    # --- Composable Bell-Distribution Sort Controls ---

    @staticmethod
    def _parse_signed_float(widget, default: float = 0.0) -> float:
        if widget is None:
            return default
        try:
            return float(widget.text.strip())
        except (ValueError, AttributeError):
            return default

    def toggle_sort_expanded(self) -> None:
        self.sort_expanded = not self.sort_expanded

    def toggle_explorer_expanded(self) -> None:
        self.explorer_expanded = not self.explorer_expanded
        self._sync_save_ui_settings()

    def on_sort_ideal_text_edited(self, raw_text: str) -> None:
        if self._updating_rank_widgets:
            return
        if any(ch.isalpha() for ch in (raw_text or "")):
            _num, parsed_tier, _rv = parse_flexible_rank_input(raw_text, fallback_tier=self.sort_ideal_tier)
            self.sort_ideal_tier = parsed_tier

    def set_sort_ideal_tier(self, tier: str) -> None:
        self.sort_ideal_tier = tier
        self.apply_sort_changes()

    def set_sort_thick_target(self, target: str) -> None:
        self.sort_thick_target = target
        if self.inp_sort_thick_wt is not None and self._parse_signed_float(self.inp_sort_thick_wt, 0.0) == 0.0:
            self.inp_sort_thick_wt.text = "1"
        self.apply_sort_changes()

    def _current_mask_bb(self) -> int:
        return self.board_widget.mask_bb if self.board_widget is not None else 0

    def current_sort_config(self) -> JosekiSortConfig:
        raw_ideal = self.inp_sort_ideal_rank.text if self.inp_sort_ideal_rank is not None else "9"
        cnum, tier, ideal_rv = parse_flexible_rank_input(
            raw_ideal,
            fallback_tier=self.sort_ideal_tier,
            fallback_num=9,
        )
        self._updating_rank_widgets = True
        try:
            self.sort_ideal_tier = tier
            if self.inp_sort_ideal_rank is not None and self.inp_sort_ideal_rank.text != str(cnum):
                self.inp_sort_ideal_rank.text = str(cnum)
        finally:
            self._updating_rank_widgets = False

        thick_wt = self._parse_signed_float(self.inp_sort_thick_wt, 0.0)
        self.sort_thick_active = thick_wt != 0.0
        cfg = JosekiSortConfig(
            opening_weight=self._parse_signed_float(self.inp_sort_open, 0.0),
            midgame_weight=self._parse_signed_float(self.inp_sort_mid, 0.0),
            endgame_weight=self._parse_signed_float(self.inp_sort_end, 0.0),
            skill_weight=self._parse_signed_float(self.inp_sort_skill_wt, 1.0),
            ideal_rank=ideal_rv,
            thickness_weight=thick_wt,
            thickness_target=self.sort_thick_target,
        )
        self.sort_summary_text = cfg.summary_names()
        self._sort_detail_label = cfg.summary_label()
        return cfg

    def apply_sort_changes(self) -> None:
        cfg = self.current_sort_config()
        m_bb = self._current_mask_bb()
        if len(self.current_matches) > 2000 and cfg.thickness_weight != 0.0:
            spans_snap = list(self.current_matches)
            self._search_gen += 1
            gen = self._search_gen
            self.pattern_searching = True
            self.pattern_progress_frac = 0.35

            def _sort_worker() -> None:
                res = sort_pattern_spans(spans_snap, cfg, mask_bb=m_bb)

                def _done(_dt) -> None:
                    if gen != self._search_gen:
                        return
                    self.current_matches = res
                    self.pattern_progress_frac = 1.0
                    self.pattern_searching = False
                    self._refresh_matches_rv()
                    if self.explorer_session is not None:
                        self.selected_tree_game_idx = 0
                        self.selected_game_turn_idx = 0
                        self.explorer_pre_offset = 0
                        if self.tree_games_rv is not None:
                            self.tree_games_rv.scroll_y = 1.0
                        self.explorer_session.set_sorted_spans(self.current_matches, sort_config=cfg)

                Clock.schedule_once(_done, 0)

            threading.Thread(target=_sort_worker, name="JosekiSortSpans", daemon=True).start()
            return

        if self.current_matches:
            self.current_matches = sort_pattern_spans(self.current_matches, cfg, mask_bb=m_bb)
            self._refresh_matches_rv()
        if self.explorer_session is not None:
            self.selected_tree_game_idx = 0
            self.selected_game_turn_idx = 0
            self.explorer_pre_offset = 0
            if self.tree_games_rv is not None:
                self.tree_games_rv.scroll_y = 1.0
            self.explorer_session.set_sorted_spans(self.current_matches, sort_config=cfg)
        elif self.explorer_snapshot is not None:
            self.explorer_matched_games = sort_explorer_games(
                self.explorer_snapshot.matched_games,
                cfg,
                mask_bb=m_bb,
            )
            self._refresh_tree_games_rv()
            if self.active_stage_tab == "tree":
                self._sync_explorer_board_display()
        self._sync_save_ui_settings()

    def reset_sort_defaults(self) -> None:
        self._updating_rank_widgets = True
        try:
            if self.inp_sort_open is not None:
                self.inp_sort_open.text = "0"
            if self.inp_sort_mid is not None:
                self.inp_sort_mid.text = "0"
            if self.inp_sort_end is not None:
                self.inp_sort_end.text = "0"
            if self.inp_sort_skill_wt is not None:
                self.inp_sort_skill_wt.text = "1"
            if self.inp_sort_ideal_rank is not None:
                self.inp_sort_ideal_rank.text = "9"
            if self.inp_sort_thick_wt is not None:
                self.inp_sort_thick_wt.text = "0"
            self.sort_ideal_tier = "pro"
            self.sort_thick_target = "B"
        finally:
            self._updating_rank_widgets = False
        self.apply_sort_changes()

    # --- Step 1: Rank Filter (Typeable + Kyu/Dan/Pro Tiers) & Pattern Search ---

    def _set_bound_from_rank_val(self, which: str, rank_val: int) -> None:
        num, tier = rank_val_to_num_and_tier(rank_val)
        self._updating_rank_widgets = True
        try:
            if which == "min":
                self.min_rank_tier = tier
                if self.inp_min_rank is not None:
                    self.inp_min_rank.text = str(num)
            else:
                self.max_rank_tier = tier
                if self.inp_max_rank is not None:
                    self.inp_max_rank.text = str(num)
        finally:
            self._updating_rank_widgets = False

    def on_rank_text_edited(self, which: str, raw_text: str) -> None:
        """Update Kyu/Dan/Pro tier highlight live whenever user types a tier suffix (e.g. '25k', '4 dan', '9 pro')."""
        if self._updating_rank_widgets:
            return
        cur_tier = self.min_rank_tier if which == "min" else self.max_rank_tier
        has_letters = any(ch.isalpha() for ch in (raw_text or ""))
        if has_letters:
            _num, parsed_tier, _rv = parse_flexible_rank_input(raw_text, fallback_tier=cur_tier)
            if which == "min":
                self.min_rank_tier = parsed_tier
            else:
                self.max_rank_tier = parsed_tier

    def normalize_rank_bound(self, which: str) -> int:
        """Parse and clamp user text into a clean integer + Kyu/Dan/Pro tier, updating the input box."""
        inp = self.inp_min_rank if which == "min" else self.inp_max_rank
        cur_tier = self.min_rank_tier if which == "min" else self.max_rank_tier
        fallback_num = 30 if (which == "min" and cur_tier == "kyu") else (1 if which == "min" else 9)
        raw = inp.text if inp is not None else str(fallback_num)
        cnum, tier, rv = parse_flexible_rank_input(raw, fallback_tier=cur_tier, fallback_num=fallback_num)
        self._updating_rank_widgets = True
        try:
            if which == "min":
                self.min_rank_tier = tier
            else:
                self.max_rank_tier = tier
            if inp is not None and inp.text != str(cnum):
                inp.text = str(cnum)
        finally:
            self._updating_rank_widgets = False
        return rv

    def set_rank_tier(self, which: str, tier: str) -> None:
        if which == "min":
            self.min_rank_tier = tier
        else:
            self.max_rank_tier = tier
        self.normalize_rank_bound(which)

    def apply_rank_preset(self, preset_key: str) -> None:
        lo, hi = RANK_PRESETS.get(preset_key, (MIN_RANK_VAL, MAX_RANK_VAL))
        self._set_bound_from_rank_val("min", lo)
        self._set_bound_from_rank_val("max", hi)

    def current_rank_filter(self) -> RankFilter:
        lo = self.normalize_rank_bound("min")
        hi = self.normalize_rank_bound("max")
        return RankFilter(
            min_rank=min(lo, hi),
            max_rank=max(lo, hi),
            require_both_players=bool(self.require_both_ranks),
            include_unranked=bool(self.include_unranked),
        )

    AI_ERA_FIRST_YEAR = 2019

    @staticmethod
    def _parse_year(widget) -> Optional[int]:
        raw = (widget.text if widget is not None else "").strip()
        digits = "".join(ch for ch in raw if ch.isdigit())[:4]
        if len(digits) != 4:
            return None
        y = int(digits)
        return y if 1000 <= y <= 2999 else None

    def current_year_range(self) -> Tuple[Optional[int], Optional[int]]:
        lo = self._parse_year(self.inp_year_from)
        hi = self._parse_year(self.inp_year_to)
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        return lo, hi

    def normalize_year_bounds(self) -> None:
        """Clean up typed years (blank or invalid = no limit) and highlight the matching preset."""
        lo, hi = self.current_year_range()
        if self.inp_year_from is not None:
            self.inp_year_from.text = "" if lo is None else str(lo)
        if self.inp_year_to is not None:
            self.inp_year_to.text = "" if hi is None else str(hi)
        if lo is None and hi is None:
            self.year_preset = "all"
        elif lo == self.AI_ERA_FIRST_YEAR and hi is None:
            self.year_preset = "ai"
        elif lo is None and hi == self.AI_ERA_FIRST_YEAR - 1:
            self.year_preset = "pre"
        else:
            self.year_preset = ""

    def apply_year_preset(self, preset: str) -> None:
        lo, hi = {
            "ai": (str(self.AI_ERA_FIRST_YEAR), ""),
            "pre": ("", str(self.AI_ERA_FIRST_YEAR - 1)),
        }.get(preset, ("", ""))
        if self.inp_year_from is not None:
            self.inp_year_from.text = lo
        if self.inp_year_to is not None:
            self.inp_year_to.text = hi
        self.normalize_year_bounds()

    def _no_games_message(self) -> str:
        """Why there is nothing to search, and where to fix it."""
        if any(st.is_downloaded for st in self.datasets.list_pack_statuses()):
            return "All game sources are turned off. Click Import Games... and turn at least one ON."
        return i18n._("deepjoseki:err:no_games")

    def _current_pattern_spec(self) -> Optional[PatternSpec]:
        bw = self.board_widget
        if bw is None:
            return None
        return PatternSpec(
            user_black_bb=bw.user_black_bb,
            user_white_bb=bw.user_white_bb,
            mask_bb=bw.mask_bb,
            region_ops=tuple(bw.region_ops),
        )

    def _collect_ui_settings_dict(self) -> Dict:
        seq_raw = []
        cur_val = 0
        if self.explorer_session is not None:
            seq_raw = [[pl, [c[0], c[1]]] for pl, c in self.explorer_session.full_seq]
            cur_val = int(self.explorer_session.cursor)
        elif self.explorer_snapshot is not None:
            seq_raw = [[pl, [c[0], c[1]]] for pl, c in self.explorer_snapshot.full_seq]
            cur_val = int(self.explorer_snapshot.cursor)

        sel_gid = ""
        if 0 <= self.selected_tree_game_idx < len(self.explorer_matched_games):
            sel_gid = self.explorer_matched_games[self.selected_tree_game_idx].game.stable_id
        elif 0 <= self.selected_match_idx < len(self.current_matches):
            sel_gid = self.current_matches[self.selected_match_idx].game.stable_id

        return {
            "min_rank_text": self.inp_min_rank.text if self.inp_min_rank is not None else "30",
            "min_rank_tier": self.min_rank_tier,
            "max_rank_text": self.inp_max_rank.text if self.inp_max_rank is not None else "9",
            "max_rank_tier": self.max_rank_tier,
            "require_both_ranks": bool(self.require_both_ranks),
            "include_unranked": bool(self.include_unranked),
            "allow_handicap": bool(self.allow_handicap),
            "year_from_text": self.inp_year_from.text if self.inp_year_from is not None else "",
            "year_to_text": self.inp_year_to.text if self.inp_year_to is not None else "",
            "sort_open_text": self.inp_sort_open.text if self.inp_sort_open is not None else "0",
            "sort_mid_text": self.inp_sort_mid.text if self.inp_sort_mid is not None else "0",
            "sort_end_text": self.inp_sort_end.text if self.inp_sort_end is not None else "0",
            "sort_ideal_text": self.inp_sort_ideal_rank.text if self.inp_sort_ideal_rank is not None else "9",
            "sort_ideal_tier": self.sort_ideal_tier,
            "sort_skill_wt_text": self.inp_sort_skill_wt.text if self.inp_sort_skill_wt is not None else "1",
            "sort_thick_target": self.sort_thick_target,
            "sort_thick_wt_text": self.inp_sort_thick_wt.text if self.inp_sort_thick_wt is not None else "0",
            "sort_expanded": bool(self.sort_expanded),
            "explorer_expanded": bool(self.explorer_expanded),
            "explorer_first_player": self.explorer_first_player,
            "max_loss_text": self.inp_explorer_max_loss.text if self.inp_explorer_max_loss is not None else "2.0",
            "min_outside_text": self.inp_min_outside_games.text if self.inp_min_outside_games is not None else "5",
            "eval_visits_text": self.inp_rollout_visits.text if self.inp_rollout_visits is not None else "24",
            "max_games_text": self.inp_explorer_max_games.text if self.inp_explorer_max_games is not None else "15",
            "hover_len_text": self.inp_hover_pv_len.text if self.inp_hover_pv_len is not None else "12",
            "bfs_depth_text": self.inp_bfs_depth.text if self.inp_bfs_depth is not None else "1",
            "highlight_opacity_setup": float(self._highlight_opacity_setup),
            "highlight_opacity_tree": float(self._highlight_opacity_tree),
            "active_stage_tab": self.active_stage_tab,
            "full_seq": seq_raw,
            "cursor": cur_val,
            "selected_game_id": sel_gid,
            "filter_history": self._filter_history,
            "pinned_packs": self._pinned_packs,
        }

    def _sync_save_ui_settings(self) -> None:
        if self._restoring_save_state or self._pending_restore is not None or self.active_save_store is None:
            return
        if self._pinned_packs is None and self.datasets.loaded_db_paths:
            # First time this save sees loaded packs: pin it to them so later downloads don't change its games.
            self._pinned_packs = self._active_pack_ids()
        settings = self._collect_ui_settings_dict()
        if self.explorer_session is not None and self.active_stage_tab == "tree":
            # A tree is being computed with these settings: remember them as a filter that has saved data.
            self._record_filter_use(settings)
            settings["filter_history"] = self._filter_history
        self.active_save_store.update_ui_settings(settings)

    def _update_save_chip(self) -> None:
        st = self.active_save_store
        if st is None:
            self.has_active_save = False
            self.save_chip_text = "Saves..."
        else:
            self.has_active_save = True
            short_t = st.title if len(st.title) <= 15 else (st.title[:14] + "…")
            self.save_chip_text = f"Save: {short_t}"

    def detach_save_state(self) -> None:
        st = self.active_save_store
        self.active_save_store = None
        self._filter_history = []
        self._pinned_packs = None
        self._update_save_chip()
        if st is not None:
            st.close()

    def create_and_attach_save_state(
        self,
        title: str = "",
        saves_dir: Optional[Path] = None,
    ) -> Optional[JosekiSaveStore]:
        pat = self._current_pattern_spec()
        if pat is None or pat.mask_bb == 0:
            return None
        if self.active_save_store is not None:
            self.detach_save_state()
        try:
            store = JosekiSaveStore.create_new(
                pattern=pat,
                title=title,
                saves_dir=saves_dir,
            )
            store.attach_eval_cache(self.eval_cache, seed_existing_from_ram=True)
            self.active_save_store = store
            self._filter_history = []
            self._pinned_packs = self._active_pack_ids() if self.datasets.loaded_db_paths else None
            self._declined_save_pattern_key = None
            self._update_save_chip()
            self._sync_save_ui_settings()
            return store
        except Exception as exc:
            self.search_status_text = f"Could not create save state: {exc}"
            return None

    def _apply_saved_settings(self, ui: Dict) -> None:
        """Write saved filter / sort / explorer settings back into the controls (only keys present in `ui`)."""
        if "min_rank_tier" in ui:
            self.min_rank_tier = str(ui["min_rank_tier"] or "kyu")
        if "max_rank_tier" in ui:
            self.max_rank_tier = str(ui["max_rank_tier"] or "pro")
        if self.inp_min_rank is not None and "min_rank_text" in ui:
            self.inp_min_rank.text = str(ui["min_rank_text"])
        if self.inp_max_rank is not None and "max_rank_text" in ui:
            self.inp_max_rank.text = str(ui["max_rank_text"])

        req_both = bool(ui.get("require_both_ranks", self.require_both_ranks))
        incl_unr = bool(ui.get("include_unranked", self.include_unranked))
        allow_hc = bool(ui.get("allow_handicap", self.allow_handicap))
        # Settings saved before the year filter existed were computed with no year limit.
        if self.inp_year_from is not None:
            self.inp_year_from.text = str(ui.get("year_from_text") or "")
        if self.inp_year_to is not None:
            self.inp_year_to.text = str(ui.get("year_to_text") or "")
        self.normalize_year_bounds()
        self.require_both_ranks = req_both
        self.include_unranked = incl_unr
        self.allow_handicap = allow_hc
        if "both_ranks_toggle" in self.ids:
            self.ids.both_ranks_toggle.state = "down" if req_both else "normal"
        if self.include_unranked_toggle is not None:
            self.include_unranked_toggle.state = "down" if incl_unr else "normal"
        if self.allow_handicap_toggle is not None:
            self.allow_handicap_toggle.state = "down" if allow_hc else "normal"

        if self.inp_sort_open is not None and "sort_open_text" in ui:
            self.inp_sort_open.text = str(ui["sort_open_text"])
        if self.inp_sort_mid is not None and "sort_mid_text" in ui:
            self.inp_sort_mid.text = str(ui["sort_mid_text"])
        if self.inp_sort_end is not None and "sort_end_text" in ui:
            self.inp_sort_end.text = str(ui["sort_end_text"])
        if self.inp_sort_ideal_rank is not None and "sort_ideal_text" in ui:
            self.inp_sort_ideal_rank.text = str(ui["sort_ideal_text"])
        if "sort_ideal_tier" in ui:
            self.sort_ideal_tier = str(ui["sort_ideal_tier"])
        if self.inp_sort_skill_wt is not None and "sort_skill_wt_text" in ui:
            self.inp_sort_skill_wt.text = str(ui["sort_skill_wt_text"])
        if "sort_thick_target" in ui:
            self.sort_thick_target = str(ui["sort_thick_target"])
        if self.inp_sort_thick_wt is not None and "sort_thick_wt_text" in ui:
            self.inp_sort_thick_wt.text = str(ui["sort_thick_wt_text"])
        self.sort_expanded = bool(ui.get("sort_expanded", self.sort_expanded))
        self.explorer_expanded = bool(ui.get("explorer_expanded", self.explorer_expanded))

        if "explorer_first_player" in ui:
            self.explorer_first_player = str(ui["explorer_first_player"] or "W")
        if self.inp_explorer_max_loss is not None and "max_loss_text" in ui:
            self.inp_explorer_max_loss.text = str(ui["max_loss_text"])
        if self.inp_min_outside_games is not None and "min_outside_text" in ui:
            self.inp_min_outside_games.text = str(ui["min_outside_text"])
        if self.inp_rollout_visits is not None and "eval_visits_text" in ui:
            self.inp_rollout_visits.text = str(ui["eval_visits_text"])
        if self.inp_explorer_max_games is not None and "max_games_text" in ui:
            self.inp_explorer_max_games.text = str(ui["max_games_text"])
        if self.inp_hover_pv_len is not None and "hover_len_text" in ui:
            self.inp_hover_pv_len.text = str(ui["hover_len_text"])
            self.explorer_hover_pv_len = self._parse_int(self.inp_hover_pv_len, 12, 1)
        if self.inp_bfs_depth is not None and "bfs_depth_text" in ui:
            self.inp_bfs_depth.text = str(ui["bfs_depth_text"])

        self._highlight_opacity_setup = float(ui.get("highlight_opacity_setup", self._highlight_opacity_setup))
        self._highlight_opacity_tree = float(ui.get("highlight_opacity_tree", self._highlight_opacity_tree))

    # --- Previous filters remembered inside the active Save State ---

    _FILTER_KEYS = (
        "min_rank_text",
        "min_rank_tier",
        "max_rank_text",
        "max_rank_tier",
        "require_both_ranks",
        "include_unranked",
        "allow_handicap",
        "year_from_text",
        "year_to_text",
        "sort_open_text",
        "sort_mid_text",
        "sort_end_text",
        "sort_ideal_text",
        "sort_ideal_tier",
        "sort_skill_wt_text",
        "sort_thick_target",
        "sort_thick_wt_text",
        "explorer_first_player",
        "max_loss_text",
        "min_outside_text",
        "eval_visits_text",
        "max_games_text",
    )
    _FILTER_HISTORY_MAX = 20

    def _active_pack_ids(self) -> List[str]:
        return sorted(Path(p).stem for p in self.datasets.loaded_db_paths)

    # --- Pack pinning: a Save State keeps searching the game packs it was explored with ---

    def _effective_pack_ids(self) -> List[str]:
        """Packs actually searched: all active packs, limited to the active save's pinned packs."""
        active = self._active_pack_ids()
        if self.active_save_store is None or self._pinned_packs is None:
            return active
        pins = set(self._pinned_packs)
        return [pid for pid in active if pid in pins]

    def _unpinned_new_pack_ids(self) -> List[str]:
        if self.active_save_store is None or self._pinned_packs is None:
            return []
        pins = set(self._pinned_packs)
        return [pid for pid in self._active_pack_ids() if pid not in pins]

    def _search_games_subset(self) -> Optional[List]:
        """`None` to search everything, else only the games from the active save's pinned packs."""
        if not self._unpinned_new_pack_ids():
            return None
        pins = set(self._pinned_packs or ())
        in_pin: Dict[str, bool] = {}
        out = []
        for g in self.datasets.games:
            ok = in_pin.get(g.db_path)
            if ok is None:
                ok = in_pin[g.db_path] = Path(g.db_path).stem in pins
            if ok:
                out.append(g)
        return out

    def _pin_note(self) -> str:
        new = self._unpinned_new_pack_ids()
        if not new:
            return ""
        return f" [save pinned to {len(self._effective_pack_ids())} packs; {len(new)} newer not included]"

    def include_new_packs_in_save(self) -> None:
        """Widen the active save to every currently active pack, then re-run the search."""
        if self.active_save_store is None:
            return
        self._pinned_packs = sorted(set(self._pinned_packs or ()) | set(self._active_pack_ids()))
        self._sync_save_ui_settings()
        self.active_save_store.flush_sync()
        bw = self.board_widget
        if bw is None or bw.mask_bb == 0:
            return
        if self.active_stage_tab == "tree":
            seq: Tuple = ()
            cursor = 0
            if self.explorer_snapshot is not None:
                seq = tuple(self.explorer_snapshot.full_seq)
                cursor = int(self.explorer_snapshot.cursor)
            self._show_tree_loading("Including new packs")
            self.run_pattern_search_async(
                restore={"to_tree": True, "seq": seq, "cursor": cursor, "status": "Including new packs"},
            )
        else:
            self.run_pattern_search_async()

    def confirm_include_new_packs(self, on_done=None) -> None:
        from kivy.uix.label import Label

        new = self._unpinned_new_pack_ids()
        if not new:
            return
        box = BoxLayout(orientation="vertical", spacing=dp(10), padding=dp(12))
        msg = Label(
            text=(
                f"Add {len(new)} newer game pack{'s' if len(new) != 1 else ''} to this Save State "
                f"({', '.join(new)})?\n\n"
                "Warning: new packs may result in needing to recompute for the same filters. "
                "Games from the new packs can replace games this save has already evaluated."
            ),
            color=Theme.TEXT_COLOR,
            font_size=sp(12.5),
            halign="left",
            valign="middle",
        )
        msg.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        box.add_widget(msg)
        btns = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(34), spacing=dp(10))
        btns.add_widget(Widget(size_hint_x=1))
        cancel_btn = AutoSizedRectangleButton(text="Cancel", size_hint_y=None, height=dp(32), padding_x=dp(14))
        ok_btn = AutoSizedRectangleButton(
            text="Include New Packs",
            size_hint_y=None,
            height=dp(32),
            padding_x=dp(16),
            background_color=Theme.PLAY_ANALYZE_TAB_COLOR,
            text_color=Theme.BOX_BACKGROUND_COLOR,
        )
        btns.add_widget(cancel_btn)
        btns.add_widget(ok_btn)
        box.add_widget(btns)
        popup = JosekiPopup(
            title="Include New Game Packs in This Save State?",
            content=box,
            size_hint=(None, None),
            size=(dp(600), dp(230)),
            background_color=Theme.BACKGROUND_COLOR,
        )

        def _ok(*_a):
            popup.dismiss()
            self.include_new_packs_in_save()
            if on_done is not None:
                on_done()

        ok_btn.bind(on_left_release=_ok)
        cancel_btn.bind(on_left_release=lambda *_a: popup.dismiss())
        popup.open()

    def _filter_label(self, st: Dict) -> str:
        lo = f"{st.get('min_rank_text', '')}{str(st.get('min_rank_tier', ''))[:1]}"
        hi = f"{st.get('max_rank_text', '')}{str(st.get('max_rank_tier', ''))[:1]}"
        flags = [
            "both players" if st.get("require_both_ranks") else "either player",
            *(["+unranked"] if st.get("include_unranked") else []),
            *(["+handicap"] if st.get("allow_handicap") else []),
        ]
        y_lo, y_hi = str(st.get("year_from_text") or ""), str(st.get("year_to_text") or "")
        years = f"  |  Years {y_lo or '...'}-{y_hi or '...'}" if (y_lo or y_hi) else ""
        first = "W" if st.get("explorer_first_player") == "W" else "B"
        return (
            f"Sort: {st.get('_sort_label', '?')}  |  Ranks {lo}-{hi} ({', '.join(flags)}){years}  |  {first} first  |  "
            f"MaxLoss {st.get('max_loss_text', '?')}  Out>={st.get('min_outside_text', '?')}  "
            f"MaxG {st.get('max_games_text', '?')}  EvalVis {st.get('eval_visits_text', '?')}"
        )

    def _record_filter_use(self, all_settings: Dict) -> None:
        """Remember the filter + sort settings a Joseki Tree was actually computed with (most recent first)."""
        st = {k: all_settings[k] for k in self._FILTER_KEYS if k in all_settings}
        st["_sort_label"] = self._sort_detail_label
        entry = {"settings": st, "packs": self._effective_pack_ids(), "used_at": time.time()}
        hist = [e for e in self._filter_history if e.get("settings") != st]
        self._filter_history = [entry, *hist][: self._FILTER_HISTORY_MAX]

    def apply_previous_filter(self, idx: int) -> None:
        if not (0 <= idx < len(self._filter_history)) or self.board_widget is None:
            return
        st = dict(self._filter_history[idx].get("settings") or {})
        keep_line = st.get("explorer_first_player", self.explorer_first_player) == self.explorer_first_player
        seq: Tuple = ()
        cursor = 0
        if keep_line and self.explorer_snapshot is not None:
            seq = tuple(self.explorer_snapshot.full_seq)
            cursor = int(self.explorer_snapshot.cursor)
        self._restoring_save_state = True
        try:
            self._apply_saved_settings(st)
            self.current_sort_config()
        finally:
            self._restoring_save_state = False
        self.active_stage_tab = "tree"
        if self.stage_sm is not None:
            self.stage_sm.transition = NoTransition()
            self.stage_sm.current = "tree"
        self.highlight_opacity_val = self._highlight_opacity_tree
        self._show_tree_loading("Applying previous filter")
        self.run_pattern_search_async(
            restore={"to_tree": True, "seq": seq, "cursor": cursor, "status": "Applying previous filter"},
        )

    def _show_tree_loading(self, what: str) -> None:
        """Make it obvious that a load is in progress and will finish on its own in a few seconds."""
        self.explorer_matched_games = []
        self.selected_tree_game_idx = -1
        self._refresh_tree_games_rv()
        self.tree_games_header_text = f"{what}... games appear here in a few seconds"
        self.explorer_seq_text = "Loading..."
        self.tree_progress_frac = 0.04
        self.bfs_progress_frac = 0.0

    def open_previous_filters_popup(self) -> None:
        from datetime import datetime

        from kivy.uix.label import Label

        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))
        info = Label(
            text=(
                "Sort orders and filters this Save State has already been explored with, most recent first. "
                "Picking one re-applies it, so the saved evaluations for it are reused."
            ),
            size_hint_y=None,
            height=dp(38),
            color=Theme.TEXT_COLOR,
            font_size=sp(12),
            halign="left",
            valign="middle",
        )
        info.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        box.add_widget(info)
        scroll = ScrollView(size_hint=(1, 1))
        rows = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        rows.bind(minimum_height=rows.setter("height"))
        scroll.add_widget(rows)
        box.add_widget(scroll)
        close_btn = AutoSizedRectangleButton(
            text="Close", size_hint_y=None, height=dp(34), padding_x=dp(20), pos_hint={"right": 1.0}
        )
        box.add_widget(close_btn)
        popup = JosekiPopup(
            title="Previous Sort Orders & Filters in This Save State",
            content=box,
            size_hint=(None, None),
            size=(dp(860), dp(460)),
            background_color=Theme.BACKGROUND_COLOR,
        )
        packs_now = self._effective_pack_ids()
        if not self._filter_history:
            why = (
                "No Save State is active. Create or load one with the Save button; the sort orders and filters "
                "you then use in the Joseki Tree are remembered here."
                if self.active_save_store is None
                else "Nothing recorded yet. Sort orders and filters are remembered once the Joseki Tree has loaded with them."
            )
            empty = Label(
                text=why, size_hint_y=None, height=dp(48), color=Theme.MENU_ITEM_SHORTCUT_COLOR, font_size=sp(12)
            )
            empty.bind(size=lambda inst, val: setattr(inst, "text_size", val))
            rows.add_widget(empty)
        for idx, entry in enumerate(self._filter_history):
            card = BGBoxLayout(
                orientation="horizontal",
                size_hint_y=None,
                height=dp(56),
                padding=[dp(10), dp(4)],
                spacing=dp(8),
                background_color=Theme.LIGHTER_BACKGROUND_COLOR if idx == 0 else Theme.BOX_BACKGROUND_COLOR,
                outline_color=Theme.PLAY_ANALYZE_TAB_COLOR if idx == 0 else Theme.BUTTON_INACTIVE_COLOR,
                outline_width=1.0,
            )
            ts = float(entry.get("used_at") or 0.0)
            when = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts > 0 else ""
            pack_note = (
                ""
                if list(entry.get("packs") or []) == packs_now
                else "  |  game packs differ from when this was used, so some games may be new"
            )
            texts = BoxLayout(orientation="vertical", size_hint_x=1)
            for txt, size, col in (
                (self._filter_label(entry.get("settings") or {}), sp(12), Theme.TEXT_COLOR),
                (f"{'Current' if idx == 0 else 'Used'} {when}{pack_note}", sp(11), Theme.MENU_ITEM_SHORTCUT_COLOR),
            ):
                lbl = Label(text=txt, font_size=size, color=col, halign="left", valign="middle", shorten=True)
                lbl.shorten_from = "right"
                lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
                texts.add_widget(lbl)
            card.add_widget(texts)
            use_btn = AutoSizedRectangleButton(
                text="Use", size_hint_y=None, height=dp(30), padding_x=dp(14), pos_hint={"center_y": 0.5}
            )

            def _use(_b, i=idx):
                popup.dismiss()
                self.apply_previous_filter(i)

            use_btn.bind(on_left_release=_use)
            card.add_widget(use_btn)
            rows.add_widget(card)
        close_btn.bind(on_left_release=lambda *_a: popup.dismiss())
        popup.open()

    def load_save_state(self, path: Path) -> bool:
        """Restore a `.jstate` Save State: evaluations load at once, matching games are re-found in the background."""
        bw = self.board_widget
        if bw is None:
            return False
        try:
            store = JosekiSaveStore.open_existing(path)
        except Exception as exc:
            self.search_status_text = f"Could not open save file: {exc}"
            return False

        self._close_explorer_session()
        if self.active_save_store is not None:
            self.detach_save_state()
        self.eval_cache.clear()
        loaded_nodes, _loaded_pvs = store.attach_eval_cache(self.eval_cache, seed_existing_from_ram=False)
        self.active_save_store = store
        self._declined_save_pattern_key = None
        self._update_save_chip()

        ui = store.ui_settings
        raw_hist = ui.get("filter_history")
        self._filter_history = [
            e for e in (raw_hist if isinstance(raw_hist, list) else []) if isinstance(e, dict) and e.get("settings")
        ]
        raw_pins = ui.get("pinned_packs")
        self._pinned_packs = [str(x) for x in raw_pins] if isinstance(raw_pins, list) else None
        if self._pinned_packs is None and self.datasets.loaded_db_paths:
            self._pinned_packs = self._active_pack_ids()
        self._restoring_save_state = True
        try:
            bw.load_pattern_spec(
                user_black_bb=store.pattern.user_black_bb,
                user_white_bb=store.pattern.user_white_bb,
                region_ops=list(store.pattern.region_ops),
                mask_bb=store.pattern.mask_bb,
            )
            self._apply_saved_settings(ui)
            self.current_sort_config()
        finally:
            self._restoring_save_state = False

        saved_seq = []
        for item in ui.get("full_seq") or []:
            if isinstance(item, list) and len(item) == 2 and isinstance(item[1], list) and len(item[1]) == 2:
                saved_seq.append((str(item[0]), (int(item[1][0]), int(item[1][1]))))
        saved_cursor = int(ui.get("cursor", len(saved_seq)))
        saved_tab = str(ui.get("active_stage_tab") or "pattern")
        self._preferred_selected_game_id = str(ui.get("selected_game_id") or "") or None

        if len(self.datasets.games) == 0:
            self.current_matches = []
            self._refresh_matches_rv()
            msg = (
                f"Restored '{store.title}' ({loaded_nodes:,} cached evals). "
                f"No active dataset packs loaded — open Dataset Packs to enable/download games."
            )
            self.search_status_text = msg
            self.tree_status_text = msg
            self.active_stage_tab = saved_tab
            if self.stage_sm is not None:
                self.stage_sm.transition = NoTransition()
                self.stage_sm.current = saved_tab
            self.highlight_opacity_val = (
                self._highlight_opacity_tree if saved_tab == "tree" else self._highlight_opacity_setup
            )
            return True

        # Pattern matches are not stored in the save (a rescan takes ~3s), so re-run the search in the
        # background and finish restoring the joseki line once it completes.
        to_tree = saved_tab == "tree" or bool(saved_seq)
        self.filter_has_run = True  # the save's filter is being re-run right now
        target_tab = "tree" if to_tree else "pattern"
        self.active_stage_tab = target_tab
        if self.stage_sm is not None:
            self.stage_sm.transition = NoTransition()
            self.stage_sm.current = target_tab
        self.highlight_opacity_val = self._highlight_opacity_tree if to_tree else self._highlight_opacity_setup
        what = f"Loading save '{store.title}' ({loaded_nodes:,} saved evaluations ready)"
        if to_tree:
            self._show_tree_loading(what)
        self.run_pattern_search_async(
            then_init_tree=False,
            restore={"to_tree": to_tree, "seq": tuple(saved_seq), "cursor": saved_cursor, "status": what},
        )
        return True

    def _finish_save_restore(self, restore: Dict) -> None:
        if restore.get("to_tree"):
            self.init_explorer_session(
                force=True,
                preserve_line=False,
                explicit_seq=restore.get("seq") or (),
                explicit_cursor=restore.get("cursor"),
            )
        elif self._preferred_selected_game_id:
            for idx, sp in enumerate(self.current_matches):
                if sp.game.stable_id == self._preferred_selected_game_id:
                    self.select_match_index(idx)
                    break
            self._preferred_selected_game_id = None

    def on_search_matches_clicked(self) -> None:
        bw = self.board_widget
        if bw is None or bw.mask_bb == 0:
            self.run_pattern_search_async()
            return
        self._maybe_offer_save_for_current_filter(then_continue=lambda: self.run_pattern_search_async())

    def on_tree_tab_clicked(self) -> None:
        bw = self.board_widget
        if bw is None or bw.mask_bb == 0 or self.active_stage_tab == "tree":
            self.switch_stage_tab("tree")
            return
        self._maybe_offer_save_for_current_filter(then_continue=lambda: self.switch_stage_tab("tree"))

    def _maybe_offer_save_for_current_filter(self, then_continue) -> None:
        pat = self._current_pattern_spec()
        if pat is None or pat.mask_bb == 0:
            then_continue()
            return
        if self.active_save_store is not None and self.active_save_store.pattern.matches(
            pat.user_black_bb, pat.user_white_bb, pat.mask_bb
        ):
            then_continue()
            return
        if self.active_save_store is not None:
            self.detach_save_state()
        if self._declined_save_pattern_key == pat.key:
            then_continue()
            return
        self._open_offer_save_popup(pat, then_continue=then_continue)

    def _open_offer_save_popup(self, pat: PatternSpec, then_continue) -> None:
        from kivy.uix.label import Label

        matching_existing = [
            s
            for s in list_save_states()
            if not s.corrupt_error and s.pattern.matches(pat.user_black_bb, pat.user_white_bb, pat.mask_bb)
        ]

        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))
        info = Label(
            text=(
                "Create a Save State for this filter pattern? Everything computed across all Sort By orders, "
                "rank tweaks, and Joseki Tree variations will be saved continuously under this pattern."
            ),
            size_hint_y=None,
            height=dp(42),
            color=Theme.TEXT_COLOR,
            font_size=sp(12),
            halign="left",
            valign="middle",
        )
        info.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        box.add_widget(info)

        name_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(30), spacing=dp(8))
        n_lbl = Label(
            text="Save Name:",
            size_hint_x=None,
            width=dp(82),
            color=Theme.TEXT_COLOR,
            font_size=sp(12),
            halign="right",
            valign="middle",
        )
        n_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        name_inp = TextInput(
            text=suggest_save_title(pat),
            multiline=False,
            size_hint_y=None,
            height=dp(28),
            padding=[dp(6), dp(5), dp(6), dp(3)],
            font_size=sp(12.5),
            foreground_color=Theme.TEXT_COLOR,
            background_normal="",
            background_active="",
            background_color=Theme.BOX_BACKGROUND_COLOR,
            cursor_color=Theme.PLAY_ANALYZE_TAB_COLOR,
        )
        name_row.add_widget(n_lbl)
        name_row.add_widget(name_inp)
        box.add_widget(name_row)

        popup_h = dp(200)
        popup = JosekiPopup(
            title="Save Filter State?",
            content=box,
            size_hint=(None, None),
            size=(dp(560), popup_h),
            background_color=Theme.BACKGROUND_COLOR,
        )

        if matching_existing:
            popup.height = dp(260)
            best_ex = matching_existing[0]
            resume_btn = AutoSizedRectangleButton(
                text=f"Resume Existing Save: '{best_ex.title}'",
                size_hint_y=None,
                height=dp(32),
                padding_x=dp(14),
                background_color=Theme.LIGHTER_BACKGROUND_COLOR,
                outline_color=Theme.PLAY_ANALYZE_TAB_COLOR,
            )

            def _do_resume(*_a):
                popup.dismiss()
                self.load_save_state(best_ex.path)
                if then_continue is not None and self.active_stage_tab != "tree":
                    # `load_save_state` already ran search; switch to tree if that was the clicked action!
                    then_continue()

            resume_btn.bind(on_left_release=_do_resume)
            box.add_widget(resume_btn)

        box.add_widget(Widget(size_hint_y=1))

        btn_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(34), spacing=dp(10))
        btn_row.add_widget(Widget(size_hint_x=1))
        skip_btn = AutoSizedRectangleButton(
            text="Skip Without Saving",
            size_hint_y=None,
            height=dp(32),
            padding_x=dp(14),
        )
        save_btn = AutoSizedRectangleButton(
            text="Create Save & Continue",
            size_hint_y=None,
            height=dp(32),
            padding_x=dp(16),
            background_color=Theme.PLAY_ANALYZE_TAB_COLOR,
            text_color=Theme.BOX_BACKGROUND_COLOR,
        )

        def _do_create(*_a):
            popup.dismiss()
            self.create_and_attach_save_state(title=name_inp.text.strip())
            then_continue()

        def _do_skip(*_a):
            popup.dismiss()
            self._declined_save_pattern_key = pat.key
            then_continue()

        save_btn.bind(on_left_release=_do_create)
        skip_btn.bind(on_left_release=_do_skip)
        name_inp.bind(on_text_validate=_do_create)
        box.on_submit = _do_create

        btn_row.add_widget(skip_btn)
        btn_row.add_widget(save_btn)
        box.add_widget(btn_row)
        popup.open()

    def open_save_states_popup(self) -> None:
        from datetime import datetime

        from kivy.uix.label import Label

        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))
        status_lbl = Label(
            text="",
            size_hint_y=None,
            height=dp(24),
            color=Theme.TEXT_COLOR,
            font_size=sp(12),
            halign="left",
            valign="middle",
        )
        status_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))

        # Top row: Create New Save for Current Pattern + Detach Active Save
        create_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(32), spacing=dp(6))
        pat_now = self._current_pattern_spec()
        default_name = (
            suggest_save_title(pat_now) if (pat_now is not None and pat_now.mask_bb != 0) else "Corner Filter"
        )
        new_name_inp = TextInput(
            text=default_name,
            multiline=False,
            size_hint_x=1,
            size_hint_y=None,
            height=dp(30),
            padding=[dp(6), dp(5), dp(6), dp(3)],
            font_size=sp(12),
            foreground_color=Theme.TEXT_COLOR,
            background_normal="",
            background_active="",
            background_color=Theme.BOX_BACKGROUND_COLOR,
            cursor_color=Theme.PLAY_ANALYZE_TAB_COLOR,
        )
        create_btn = AutoSizedRectangleButton(
            text="Save Current Filter",
            size_hint_y=None,
            height=dp(30),
            padding_x=dp(12),
            disabled=(pat_now is None or pat_now.mask_bb == 0),
        )
        detach_btn = AutoSizedRectangleButton(
            text="Detach Active",
            size_hint_y=None,
            height=dp(30),
            padding_x=dp(10),
        )
        create_row.add_widget(new_name_inp)
        create_row.add_widget(create_btn)
        create_row.add_widget(detach_btn)

        # Pack pinning row: which game packs the active save searches + opt-in for newer packs
        pin_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(30), spacing=dp(6))
        pin_lbl = Label(
            text="",
            size_hint_x=1,
            color=Theme.MENU_ITEM_SHORTCUT_COLOR,
            font_size=sp(11.5),
            halign="left",
            valign="middle",
            shorten=True,
            shorten_from="right",
        )
        pin_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
        pin_btn = AutoSizedRectangleButton(
            text="Include New Packs...",
            size_hint_y=None,
            height=dp(28),
            padding_x=dp(10),
        )
        pin_row.add_widget(pin_lbl)
        pin_row.add_widget(pin_btn)

        # Import custom `.jstate` path row
        imp_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(30), spacing=dp(6))
        imp_inp = TextInput(
            hint_text=f"Optional: paste external {SAVE_EXTENSION} file path to load...",
            multiline=False,
            size_hint_x=1,
            size_hint_y=None,
            height=dp(28),
            padding=[dp(6), dp(5), dp(6), dp(3)],
            font_size=sp(11.5),
            foreground_color=Theme.TEXT_COLOR,
            background_normal="",
            background_active="",
            background_color=Theme.BOX_BACKGROUND_COLOR,
            cursor_color=Theme.PLAY_ANALYZE_TAB_COLOR,
        )
        imp_btn = AutoSizedRectangleButton(
            text="Load Path",
            size_hint_y=None,
            height=dp(28),
            padding_x=dp(10),
        )
        imp_row.add_widget(imp_inp)
        imp_row.add_widget(imp_btn)

        scroll = ScrollView(size_hint=(1, 1))
        save_list = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        save_list.bind(minimum_height=save_list.setter("height"))
        scroll.add_widget(save_list)

        close_btn = AutoSizedRectangleButton(
            text="Close",
            size_hint_y=None,
            height=dp(34),
            padding_x=dp(20),
            pos_hint={"right": 1.0},
        )

        box.add_widget(status_lbl)
        box.add_widget(create_row)
        box.add_widget(pin_row)
        box.add_widget(imp_row)
        box.add_widget(scroll)
        box.add_widget(close_btn)

        popup = JosekiPopup(
            title=f"Joseki Save States ({default_saves_dir()})",
            content=box,
            size_hint=(None, None),
            size=(dp(800), dp(520)),
            background_color=Theme.BACKGROUND_COLOR,
        )

        def _refresh_list() -> None:
            if self.active_save_store is not None:
                self._sync_save_ui_settings()
                self.active_save_store.flush_sync()
                status_lbl.text = (
                    f"Active Save: '{self.active_save_store.title}' "
                    f"({self.active_save_store.approx_eval_count:,} cached evaluations — auto-saving continuously)"
                )
            else:
                status_lbl.text = "No active Save State attached. Load one below or save your current filter:"

            detach_btn.disabled = self.active_save_store is None
            # A save is already attached: detach it first before saving the current filter as a new one.
            create_btn.disabled = self.active_save_store is not None or pat_now is None or pat_now.mask_bb == 0
            new_name_inp.disabled = create_btn.disabled
            new_packs = self._unpinned_new_pack_ids()
            pin_btn.disabled = not new_packs
            if self.active_save_store is None:
                pin_lbl.text = ""
            elif self._pinned_packs is None:
                pin_lbl.text = "Game packs: none loaded yet."
            else:
                eff = self._effective_pack_ids()
                off = len(self._pinned_packs) - len(eff)
                pin_lbl.text = (
                    f"This save searches the {len(self._pinned_packs)} game packs it was explored with"
                    + (f" ({off} currently switched off)" if off else "")
                    + (f". {len(new_packs)} newer not included." if new_packs else ".")
                )
            save_list.clear_widgets()
            items: List[SaveStateSummary] = list_save_states()
            if not items:
                empty_l = Label(
                    text="No saved states yet. Define a pattern & highlight box and click 'Save Current Filter'.",
                    size_hint_y=None,
                    height=dp(44),
                    color=Theme.MENU_ITEM_SHORTCUT_COLOR,
                    font_size=sp(12),
                )
                save_list.add_widget(empty_l)
                return

            active_path = self.active_save_store.path if self.active_save_store is not None else None
            for item in items:
                is_act = active_path is not None and item.path == active_path
                card = BGBoxLayout(
                    orientation="horizontal",
                    size_hint_y=None,
                    height=dp(66),
                    padding=[dp(10), dp(5)],
                    spacing=dp(8),
                    background_color=Theme.LIGHTER_BACKGROUND_COLOR if is_act else Theme.BOX_BACKGROUND_COLOR,
                    outline_color=Theme.PLAY_ANALYZE_TAB_COLOR if is_act else Theme.BUTTON_INACTIVE_COLOR,
                    outline_width=1.3 if is_act else 1.0,
                )
                ib = BoxLayout(orientation="vertical", size_hint_x=1)
                tag = "  [ACTIVE]" if is_act else ("  [CORRUPT]" if item.corrupt_error else "")
                ts_str = (
                    datetime.fromtimestamp(item.updated_at).strftime("%Y-%m-%d %H:%M") if item.updated_at > 0 else ""
                )
                tl = Label(
                    text=f"{item.title}{tag}",
                    bold=True,
                    font_size=sp(13),
                    color=Theme.PLAY_ANALYZE_TAB_COLOR if is_act else Theme.TEXT_COLOR,
                    halign="left",
                    valign="bottom",
                    shorten=True,
                    shorten_from="right",
                )
                tl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
                sub_txt = (
                    f"Error: {item.corrupt_error}"
                    if item.corrupt_error
                    else (
                        f"Pattern: {item.pattern_desc}  |  {item.size_text}  |  "
                        f"{item.eval_node_count:,} evals  |  Updated {ts_str}"
                    )
                )
                dl = Label(
                    text=sub_txt,
                    font_size=sp(11),
                    color=Theme.MENU_ITEM_SHORTCUT_COLOR,
                    halign="left",
                    valign="top",
                    shorten=True,
                    shorten_from="right",
                )
                dl.bind(size=lambda inst, val: setattr(inst, "text_size", val))
                ib.add_widget(tl)
                ib.add_widget(dl)
                card.add_widget(ib)

                if not item.corrupt_error:
                    load_b = AutoSizedRectangleButton(
                        text="Loaded" if is_act else "Load",
                        size_hint_y=None,
                        height=dp(30),
                        padding_x=dp(14),
                        pos_hint={"center_y": 0.5},
                        disabled=is_act,
                    )

                    def _do_load(_btn, p=item.path):
                        popup.dismiss()
                        self.load_save_state(p)

                    load_b.bind(on_left_release=_do_load)
                    card.add_widget(load_b)

                del_b = AutoSizedRectangleButton(
                    text="Delete",
                    size_hint_y=None,
                    height=dp(30),
                    padding_x=dp(10),
                    pos_hint={"center_y": 0.5},
                )

                def _do_del(_btn, p=item.path):
                    if self.active_save_store is not None and self.active_save_store.path == p:
                        self.detach_save_state()
                    for suffix in ("", "-wal", "-shm"):
                        try:
                            Path(str(p) + suffix).unlink(missing_ok=True)
                        except OSError:
                            pass
                    _refresh_list()

                del_b.bind(on_left_release=_do_del)
                card.add_widget(del_b)
                save_list.add_widget(card)

        def _on_create(*_a):
            st = self.create_and_attach_save_state(title=new_name_inp.text.strip())
            if st is not None:
                st.flush_sync()
                _refresh_list()

        def _on_detach(*_a):
            self.detach_save_state()
            _refresh_list()

        pin_btn.bind(on_left_release=lambda *_a: self.confirm_include_new_packs(on_done=_refresh_list))

        def _on_import_path(*_a):
            raw_p = imp_inp.text.strip()
            if not raw_p:
                return
            p = Path(raw_p).expanduser()
            if not p.exists():
                status_lbl.text = f"File not found: {p}"
                return
            popup.dismiss()
            self.load_save_state(p)

        create_btn.bind(on_left_release=_on_create)
        detach_btn.bind(on_left_release=_on_detach)
        imp_btn.bind(on_left_release=_on_import_path)
        close_btn.bind(on_left_release=lambda *_a: popup.dismiss())
        _refresh_list()
        popup.open()

    def run_pattern_search(self) -> None:
        """Synchronous pattern search (used by unit tests & direct callers)."""
        self._pending_restore = None
        bw = self.board_widget
        if bw is None:
            return
        if bw.mask_bb == 0:
            self.search_status_text = i18n._("deepjoseki:err:empty_region")
            return
        if len(self.datasets.games) == 0:
            self.search_status_text = self._no_games_message()
            return

        self._search_gen += 1
        self._close_explorer_session()
        if bw.preview_active:
            bw.exit_preview()

        rf = self.current_rank_filter()
        excl_hc = not bool(self.allow_handicap)
        y_lo, y_hi = self.current_year_range()
        spans, stats = self.datasets.search_pattern(
            mask_bb=bw.mask_bb,
            user_black_bb=bw.user_black_bb,
            user_white_bb=bw.user_white_bb,
            rank_filter=rf,
            include_color_swap=True,
            exclude_handicap=excl_hc,
            games_subset=self._search_games_subset(),
            year_min=y_lo,
            year_max=y_hi,
        )
        self.current_matches = sort_pattern_spans(spans, self.current_sort_config(), mask_bb=bw.mask_bb)
        self._last_searched_sig = self._current_search_signature()
        self.filter_has_run = True
        self.selected_match_idx = -1
        self._refresh_matches_rv()
        self.pattern_progress_frac = 1.0
        self.pattern_searching = False
        self.search_status_text = f"{stats.matched_spans:,} spans in {stats.matched_games:,} games ({stats.elapsed_sec:.2f}s){self._pin_note()}"
        self._sync_save_ui_settings()

    def run_pattern_search_async(self, then_init_tree: bool = False, restore: Optional[Dict] = None) -> None:
        """Non-blocking background pattern search so 75k+ games never freeze Kivy's UI thread."""
        self._pending_restore = None
        bw = self.board_widget
        if bw is None:
            return
        if bw.mask_bb == 0:
            self.search_status_text = i18n._("deepjoseki:err:empty_region")
            self.tree_status_text = i18n._("deepjoseki:err:empty_region")
            return
        if len(self.datasets.games) == 0:
            self.search_status_text = self._no_games_message()
            self.tree_status_text = self._no_games_message()
            return

        # While a Save State restore waits on this search, saved settings must not be overwritten.
        self._pending_restore = restore
        self._search_gen += 1
        gen = self._search_gen
        self._close_explorer_session()
        if bw.preview_active:
            bw.exit_preview()

        mask_bb = bw.mask_bb
        u_b = bw.user_black_bb
        u_w = bw.user_white_bb
        rf = self.current_rank_filter()
        excl_hc = not bool(self.allow_handicap)
        sort_cfg = self.current_sort_config()
        target_sig = self._current_search_signature()
        subset = self._search_games_subset()
        pin_note = self._pin_note()
        y_lo, y_hi = self.current_year_range()

        self.pattern_searching = True
        self.pattern_progress_frac = 0.04
        n_games = len(subset) if subset is not None else len(self.datasets.games)
        if restore is not None:
            # Loading a save / previous filter: say so, and that it finishes by itself in a few seconds.
            then_init_tree = bool(restore.get("to_tree"))
            msg = f"{restore.get('status') or 'Loading'}: finding matching games in {n_games:,} games (about 3s)..."
            self.search_status_text = msg
        else:
            msg = f"Scanning {n_games:,} games for pattern matches..."
            self.search_status_text = f"Scanning {n_games:,} games..."
        if then_init_tree:
            self.tree_progress_frac = 0.04
            self.tree_status_text = msg

        def _prog(frac: float) -> bool:
            if gen != self._search_gen:
                return False
            scaled = 0.04 + 0.78 * frac
            Clock.schedule_once(
                lambda _dt, v=scaled: (
                    setattr(self, "pattern_progress_frac", v),
                    setattr(self, "tree_progress_frac", v * 0.5) if then_init_tree else None,
                ),
                0,
            )
            return True

        def _worker() -> None:
            spans, stats = self.datasets.search_pattern(
                mask_bb=mask_bb,
                user_black_bb=u_b,
                user_white_bb=u_w,
                rank_filter=rf,
                include_color_swap=True,
                exclude_handicap=excl_hc,
                progress_cb=_prog,
                games_subset=subset,
                year_min=y_lo,
                year_max=y_hi,
            )
            if gen != self._search_gen:
                return
            Clock.schedule_once(lambda _dt: setattr(self, "pattern_progress_frac", 0.88), 0)
            sorted_spans = sort_pattern_spans(spans, sort_cfg, mask_bb=mask_bb)
            if gen != self._search_gen:
                return

            def _finish_ui(_dt) -> None:
                if gen != self._search_gen:
                    return
                self.current_matches = sorted_spans
                self._last_searched_sig = target_sig
                self.filter_has_run = True
                self.selected_match_idx = -1
                self._refresh_matches_rv()
                self.pattern_progress_frac = 1.0
                self.pattern_searching = False
                self.search_status_text = f"{stats.matched_spans:,} spans in {stats.matched_games:,} games ({stats.elapsed_sec:.2f}s){pin_note}"
                restore_now = self._pending_restore
                self._pending_restore = None
                if restore_now is not None:
                    self._finish_save_restore(restore_now)
                elif then_init_tree or self.active_stage_tab == "tree":
                    self.init_explorer_session(force=True)
                self._sync_save_ui_settings()

            Clock.schedule_once(_finish_ui, 0)

        threading.Thread(target=_worker, name="JosekiPatternSearch", daemon=True).start()

    def _refresh_matches_rv(self) -> None:
        if self.matches_rv is None:
            return
        # Cap RecycleView row dicts at 1,000 for <1ms UI refresh while keeping all `current_matches` for Joseki Tree!
        shown = self.current_matches[:1000]
        self.matches_rv.data = [
            {
                "match_index": idx,
                "summary_text": f"{idx + 1}. {sp_obj.format_summary_line()}",
                "selected": idx == self.selected_match_idx,
                "row_kind": "pattern",
                "owner": self,
            }
            for idx, sp_obj in enumerate(shown)
        ]

    def select_match_index(self, idx: int) -> None:
        if not (0 <= idx < len(self.current_matches)) or self.board_widget is None:
            return
        self.selected_match_idx = idx
        self._refresh_matches_rv()
        span = self.current_matches[idx]
        preview = self.datasets.build_mapped_preview(span)
        init_t = best_turn_in_span(span, self.current_sort_config(), mask_bb=self._current_mask_bb())
        self.board_widget.show_match_preview(preview, initial_turn=init_t, ai_overlay=None)

    # --- Numeric Input Helpers & Game-Backed Joseki Line Explorer ---

    @staticmethod
    def _parse_int(widget, default: int, minimum: int = 1) -> int:
        if widget is None:
            return default
        try:
            return max(minimum, int(float(widget.text.strip())))
        except (ValueError, AttributeError):
            return default

    @staticmethod
    def _parse_float(widget, default: float, minimum: float = 0.0) -> float:
        if widget is None:
            return default
        try:
            return max(minimum, float(widget.text.strip()))
        except (ValueError, AttributeError):
            return default

    def _close_explorer_session(self) -> None:
        if self.explorer_session is not None:
            self.explorer_session.close()
            self.explorer_session = None

    def _ensure_explorer_ready(self) -> bool:
        """Ensure `self.explorer_session` exists and is resumed (preserving any displayed joseki line)."""
        eng = getattr(self.katrain, "engine", None) if self.katrain else None
        if self.explorer_session is not None:
            self.explorer_session.resume(engine=eng)
            return True
        self.init_explorer_session(force=False, preserve_line=True)
        return self.explorer_session is not None

    def init_explorer_session(
        self,
        force: bool = False,
        preserve_line: bool = False,
        explicit_seq: Optional[Tuple] = None,
        explicit_cursor: Optional[int] = None,
    ) -> None:
        bw = self.board_widget
        if bw is None or bw.mask_bb == 0:
            self.tree_status_text = i18n._("deepjoseki:err:empty_region")
            return

        if not self.current_matches:
            self.run_pattern_search()

        if not self.current_matches:
            self.tree_status_text = "No matching games found for this region."
            return

        if self.explorer_session is not None and not force:
            eng = getattr(self.katrain, "engine", None) if self.katrain else None
            self.explorer_session.resume(engine=eng)
            self._sync_explorer_board_display()
            return

        prior_seq: Tuple = ()
        prior_cursor: Optional[int] = None
        if explicit_seq is not None:
            prior_seq = explicit_seq
            prior_cursor = explicit_cursor
        elif preserve_line:
            if self.explorer_session is not None:
                prior_seq = tuple(self.explorer_session.full_seq)
                prior_cursor = self.explorer_session.cursor
            elif self.explorer_snapshot is not None:
                prior_seq = tuple(self.explorer_snapshot.full_seq)
                prior_cursor = self.explorer_snapshot.cursor

        self._close_explorer_session()
        max_loss = self._parse_float(self.inp_explorer_max_loss, 2.0, 0.0)
        min_out_g = self._parse_int(self.inp_min_outside_games, 5, 1)
        vis = self._parse_int(self.inp_rollout_visits, 24, 2)
        fast_vis = max(6, min(vis, max(10, (vis * 2) // 5)))
        cand_vis = max(4, min(fast_vis, max(6, vis // 4)))
        seed_vis = max(3, min(8, fast_vis // 3))
        max_g = self._parse_int(self.inp_explorer_max_games, 15, 1)
        bfs_d = self._parse_int(self.inp_bfs_depth, 1, 0)
        engine = getattr(self.katrain, "engine", None) if self.katrain else None

        def _on_snap(snap: ExplorerSnapshot) -> None:
            Clock.schedule_once(lambda _dt, s=snap: self._apply_explorer_snapshot(s), 0)

        sess = JosekiExplorerSession(
            mask_bb=bw.mask_bb,
            pattern_spans=self.current_matches,
            params=ExplorerParams(
                max_line_points_lost=max_loss,
                fast_eval_visits=fast_vis,
                eval_visits=vis,
                cand_eval_visits=cand_vis,
                child_seed_min_visits=seed_vis,
                uncertainty_margin=0.85,
                enable_depth1_prefetch=(bfs_d > 0),
                bfs_depth=bfs_d,
                max_games=max_g,
                max_scan_games=max(400, max_g * 12),
                min_outside_games=min_out_g,
            ),
            sort_config=self.current_sort_config(),
            eval_cache=self.eval_cache,
            first_player=self.explorer_first_player,
            initial_seq=prior_seq,
            initial_cursor=prior_cursor,
            engine=engine,
            on_update=_on_snap,
        )
        self.explorer_session = sess
        self._timeline_key = None  # a new session has not scanned any game yet
        self.explorer_first_player = sess.first_player
        self._apply_explorer_snapshot(sess.snapshot())
        self._sync_save_ui_settings()

    def set_explorer_first_player(self, player: str) -> None:
        self.explorer_first_player = player
        if self.explorer_session is not None:
            self.explorer_session.set_first_player(player)
        else:
            self.init_explorer_session(force=True)
        self._sync_save_ui_settings()

    def apply_explorer_eval_visits(self) -> None:
        """A changed EvalVis takes effect at once: the current line is re-evaluated with the new setting."""
        vis = self._parse_int(self.inp_rollout_visits, 24, 2)
        if self.inp_rollout_visits is not None and self.inp_rollout_visits.text.strip() != str(vis):
            self.inp_rollout_visits.text = str(vis)
        sess = self.explorer_session
        if sess is not None and int(sess.params.eval_visits) != vis:
            self.init_explorer_session(force=True, preserve_line=True)
        self._sync_save_ui_settings()

    def apply_explorer_max_loss(self) -> None:
        max_loss = self._parse_float(self.inp_explorer_max_loss, 2.0, 0.0)
        if self.explorer_session is not None:
            self.explorer_session.set_max_points_lost(max_loss)
        self._sync_save_ui_settings()

    def apply_explorer_min_outside(self) -> None:
        min_out = self._parse_int(self.inp_min_outside_games, 5, 1)
        if self.explorer_session is not None:
            self.explorer_session.set_min_outside_games(min_out)
        self._sync_save_ui_settings()

    def apply_explorer_max_games(self) -> None:
        max_g = self._parse_int(self.inp_explorer_max_games, 15, 1)
        if self.explorer_session is not None:
            self.explorer_session.set_max_games(max_g)
        self._sync_save_ui_settings()

    def apply_explorer_bfs_depth(self) -> None:
        bfs_d = self._parse_int(self.inp_bfs_depth, 1, 0)
        if self.explorer_session is not None:
            self.explorer_session.set_bfs_depth(bfs_d)
        self._sync_save_ui_settings()

    def apply_explorer_hover_len(self) -> None:
        hlen = self._parse_int(self.inp_hover_pv_len, 12, 1)
        self.explorer_hover_pv_len = hlen
        if self.board_widget is not None:
            self.board_widget.explorer_hover_pv_len = hlen
            if self.board_widget._hover_coord is not None:
                self._on_explorer_hover_coord(self.board_widget._hover_coord)
            self.board_widget._redraw_trigger()
        self._sync_save_ui_settings()

    def _current_anchor(self):
        """`(game entry, span, turn)` the joseki line is applied to: the slider's turn, else the listed one."""
        if not (0 <= self.selected_tree_game_idx < len(self.explorer_matched_games)):
            return None
        mg = self.explorer_matched_games[self.selected_tree_game_idx]
        ca = self._custom_anchor
        if ca is not None and ca[0] == mg.game.stable_id:
            return (mg, ca[1], ca[2])
        self._custom_anchor = None
        t_idx = max(0, min(len(mg.valid_turns) - 1, self.selected_game_turn_idx))
        vt = mg.valid_turns[t_idx]
        return (mg, vt.span, vt.turn)

    def _slider_turn_state(self) -> str:
        """`'ok'`, `'fail'` or `'pending'` for a turn chosen on the timeline; `'ok'` for a listed position."""
        ca, sess = self._custom_anchor, self.explorer_session
        if ca is None or sess is None:
            return "ok"
        return sess.span_status().get(ca[2], "pending")

    def explorer_seek_turn(self, turn: int, snap: bool = True) -> None:
        """Timeline click / drag (`snap`) or W / S (`snap=False`): show `turn` of the selected game.

        On a turn where the line can be applied (pattern fits and the first player is to move) the line
        is shown there; on any other turn the plain game position is shown.
        """
        anchor = self._current_anchor()
        sess = self.explorer_session
        if anchor is None or sess is None:
            return
        mg, span, a_turn = anchor
        turn = max(0, min(int(mg.game.num_turns), int(turn)))
        elig = self._timeline_turns
        if snap and elig and turn not in elig:
            # Inside the stretch where the pattern fits, snap to the nearest turn the joseki applies to
            # (the first player's turn) instead of showing the bare position after the opponent's move.
            near = min(elig, key=lambda t: (abs(t - turn), t))
            if abs(near - turn) <= 1 and min(elig) - 1 <= turn <= max(elig) + 1:
                turn = near
        new_span = sess.span_for_scan_turn(turn) if turn in elig else None
        if new_span is not None:
            self._custom_anchor = (mg.game.stable_id, new_span, turn)
            self.explorer_pre_offset = 0
            sess.set_span_focus(self._timeline_spans(mg, new_span), focus_turn=turn)
        else:
            self.explorer_pre_offset = turn - a_turn
        self._sync_explorer_board_display()

    def _timeline_spans(self, mg, span) -> List[MatchSpan]:
        sess = self.explorer_session
        spans = sess.spans_for_game(mg.game.uid) if sess is not None else []
        same = [sp for sp in spans if sp.transform == span.transform]
        return same or [span]

    def _update_timeline(self, mg, span, anchor_turn: int, shown_turn: int) -> None:
        tl = self.ids.get("timeline")
        sess = self.explorer_session
        if tl is None:
            return
        total = max(1, int(mg.game.num_turns))
        key = (mg.game.stable_id, span.transform, sess.first_player if sess is not None else "")
        if sess is not None and key != self._timeline_key:
            self._timeline_key = key
            self._timeline_turns = sess.set_span_focus(self._timeline_spans(mg, span), focus_turn=anchor_turn)
        tl.total_turns = total
        tl.value = shown_turn
        tl.set_status(sess.span_status() if sess is not None else {})
        self.timeline_label = f"Turn {shown_turn} / {total}"

    def _on_explorer_hover_coord(self, coord) -> None:
        if coord is None or self.active_stage_tab != "tree" or self.explorer_pre_offset != 0:
            return
        if self._slider_turn_state() != "ok":
            return
        sess = self.explorer_session
        snap = self.explorer_snapshot
        if sess is None or snap is None:
            return
        if not (0 <= self.selected_tree_game_idx < len(self.explorer_matched_games)):
            return
        # Trigger background PV extension up to `explorer_hover_pv_len` (default 10) if `coord` is a viable candidate!
        if not any(c.coord == coord for c in snap.candidates):
            return
        _mg, a_span, a_turn = self._current_anchor()
        hlen = self._parse_int(self.inp_hover_pv_len, 12, 1)
        self.explorer_hover_pv_len = hlen
        sess.request_hover_pv(
            span=a_span,
            turn=a_turn,
            seq=snap.active_seq,
            coord=coord,
            target_len=hlen,
        )

    def explorer_play_move(self, coord) -> None:
        if self.explorer_pre_offset != 0 or self._slider_turn_state() != "ok":
            # Ignore joseki clicks while a plain game position is on screen, or on a timeline turn
            # where the line does not work / has not been checked yet
            return
        if self._ensure_explorer_ready() and self.explorer_session is not None:
            self.explorer_session.play_move(coord)

    def _return_to_line_turn(self) -> None:
        """Left / Right act on the joseki line only: leave a plain game position for the line's turn."""
        if self.explorer_pre_offset != 0:
            self.explorer_pre_offset = 0
            self._sync_explorer_board_display()

    def explorer_step_left(self, step: int = 1) -> None:
        """Left: take back joseki moves. Never walks into the game itself (that is W / S)."""
        if not self._ensure_explorer_ready() or self.explorer_session is None:
            return
        self._return_to_line_turn()
        for _ in range(max(1, step)):
            if not self.explorer_session.step_left():
                break

    def explorer_step_right(self, step: int = 1) -> None:
        """Right: re-place joseki moves that were taken back. Does nothing at the end of the line."""
        if not self._ensure_explorer_ready() or self.explorer_session is None:
            return
        self._return_to_line_turn()
        for _ in range(max(1, step)):
            if not self.explorer_session.step_right():
                break

    def explorer_reset_line(self) -> None:
        self.explorer_pre_offset = 0
        if self._ensure_explorer_ready() and self.explorer_session is not None:
            self.explorer_session.reset_line()

    @staticmethod
    def _format_bfs_bar_tooltip(snap: ExplorerSnapshot) -> str:
        base = (
            "Precompute (BFS): background look-ahead from the line on screen.\n"
            "Local moves only, so the next clicks load instantly.\n"
        )
        if snap.bfs_depth <= 0:
            return base + "Off (BFS: 0)."
        if snap.busy:
            state = "Waiting for the current position to finish."
        elif snap.bfs_progress_frac >= 1.0:
            state = f"Done to depth {snap.bfs_depth}."
        elif snap.bfs_active_layer > 0:
            state = f"Working on depth {snap.bfs_active_layer} of {snap.bfs_depth}."
        else:
            state = f"Target depth {snap.bfs_depth}."
        return base + state + "\nThe bar is an estimate: the tree is discovered as it is searched."

    def _annotate_best_local_losses(self, snap: ExplorerSnapshot) -> None:
        """Give every listed moment the loss of its best local move, exactly as drawn on the stones.

        The list is ordered by this number, so it has to be the same one the board shows for that game.
        """
        sess = self.explorer_session
        coords = [c.coord for c in snap.candidates if c.in_region]
        if sess is None or not coords:
            return
        for mg in snap.matched_games:
            for vt in mg.valid_turns:
                det = sess.candidate_details_for_game_turn(
                    span=vt.span, turn=vt.turn, seq=snap.active_seq, candidate_coords=coords
                )
                vals = [d.step_loss for d in det.values() if d is not None and not math.isinf(d.step_loss)]
                vt.best_local_loss = (vt.line_loss + min(vals)) if vals else None

    def _apply_explorer_snapshot(self, snap: ExplorerSnapshot) -> None:
        # The game we want selected: one we are still waiting to reappear, else the one selected now.
        wanted_gid: Optional[str] = self._preferred_selected_game_id
        if not wanted_gid and 0 <= self.selected_tree_game_idx < len(self.explorer_matched_games):
            wanted_gid = self.explorer_matched_games[self.selected_tree_game_idx].game.stable_id

        self.explorer_snapshot = snap
        self.explorer_first_player = snap.first_player
        cfg = self.current_sort_config()
        self._annotate_best_local_losses(snap)
        self.explorer_matched_games = sort_explorer_games(
            snap.matched_games,
            cfg,
            mask_bb=self._current_mask_bb(),
        )
        self.tree_progress_frac = snap.progress_frac
        self.bfs_progress_frac = snap.bfs_progress_frac
        self.bfs_bar_tooltip = self._format_bfs_bar_tooltip(snap)
        self.tree_status_text = snap.status_text

        active = snap.active_seq
        if not active:
            self.explorer_seq_text = f"Line: Start ({snap.next_player} to play)"
        else:
            seq_str = " -> ".join(f"{p} {coord_to_gtp(c)}" for p, c in active)
            self.explorer_seq_text = f"Line ({len(active)}): {seq_str}"

        self.tree_games_header_text = (
            f"Matching Games (<= {snap.max_line_points_lost:.1f}pt loss): {len(self.explorer_matched_games)}"
        )

        # Keep preferred saved game_id or previous unique game selected if it still passes, otherwise Game #0!
        new_idx = 0
        found_sel = False
        if wanted_gid:
            for idx, mg in enumerate(self.explorer_matched_games):
                if mg.game.stable_id == wanted_gid:
                    new_idx = idx
                    found_sel = True
                    break
        # Right after a move is played the list only holds games whose evaluation is already cached, so
        # the selected game can be missing for a few frames. Keep waiting for it while loading is still
        # in progress; give up (and stay on Game #1) only once loading finishes without it.
        self._preferred_selected_game_id = wanted_gid if (not found_sel and snap.busy) else None
        if not self.explorer_matched_games:
            self.selected_tree_game_idx = -1
            self.selected_game_turn_idx = 0
            self.explorer_pre_offset = 0
        else:
            if new_idx != self.selected_tree_game_idx:
                self.selected_game_turn_idx = 0
                self.explorer_pre_offset = 0
            self.selected_tree_game_idx = new_idx
            mg_sel = self.explorer_matched_games[new_idx]
            if self.selected_game_turn_idx >= len(mg_sel.valid_turns):
                self.selected_game_turn_idx = 0
                self.explorer_pre_offset = 0

        self._refresh_tree_games_rv()
        if self.active_stage_tab == "tree":
            self._sync_explorer_board_display()
        self._sync_save_ui_settings()

    def _refresh_tree_games_rv(self) -> None:
        if self.tree_games_rv is None:
            return
        rows = []
        for idx, mg in enumerate(self.explorer_matched_games):
            t_idx = self.selected_game_turn_idx if idx == self.selected_tree_game_idx else 0
            rows.append(
                {
                    "match_index": idx,
                    "summary_text": f"{idx + 1}. {mg.format_summary_line(t_idx)}",
                    "selected": idx == self.selected_tree_game_idx,
                    "row_kind": "tree_game",
                    "owner": self,
                }
            )
        self.tree_games_rv.data = rows
        self._scroll_rv_to_index(
            self.tree_games_rv,
            max(0, self.selected_tree_game_idx),
            len(rows),
        )

    def select_tree_game_index(self, idx: int) -> None:
        if not (0 <= idx < len(self.explorer_matched_games)):
            return
        if idx != self.selected_tree_game_idx:
            self.selected_game_turn_idx = 0
        # Moving to a game always resets pre-joseki human offset back to the Joseki head!
        self._preferred_selected_game_id = None  # an explicit choice outranks the restored selection
        self.explorer_pre_offset = 0
        if idx != self.selected_tree_game_idx:
            self._custom_anchor = None
        self.selected_tree_game_idx = idx
        self._refresh_tree_games_rv()
        self._sync_explorer_board_display()
        self._sync_save_ui_settings()

    def _sync_explorer_board_display(self) -> None:
        bw = self.board_widget
        snap = self.explorer_snapshot
        if bw is None or snap is None:
            return

        active = snap.active_seq
        anchor = self._current_anchor()
        if anchor is not None:
            mg, a_span, a_turn = anchor
            preview = self.datasets.build_mapped_preview(a_span)
            total = int(mg.game.num_turns)
            if self.explorer_pre_offset != 0:
                disp_turn = max(0, min(total, a_turn + self.explorer_pre_offset))
                self._update_timeline(mg, a_span, a_turn, disp_turn)
                bw.show_explorer_state(
                    preview=preview,
                    turn=disp_turn,
                    seq=[],
                    candidates=[],
                    next_player=snap.next_player,
                )
            elif self._slider_turn_state() in ("fail", "pending"):
                # A turn picked on the timeline where the line does not work (red) or is not checked yet
                # (grey): no candidate moves are offered, and on a red turn the line is not drawn either.
                self._update_timeline(mg, a_span, a_turn, a_turn)
                bw.show_explorer_state(
                    preview=preview,
                    turn=a_turn,
                    seq=active if self._slider_turn_state() == "pending" else [],
                    candidates=[],
                    next_player=snap.next_player,
                )
            else:
                self._update_timeline(mg, a_span, a_turn, a_turn)
                cur_details = (
                    self.explorer_session.candidate_details_for_game_turn(
                        span=a_span,
                        turn=a_turn,
                        seq=active,
                        candidate_coords=[c.coord for c in snap.candidates],
                    )
                    if self.explorer_session is not None
                    else None
                )
                hlen = self._parse_int(self.inp_hover_pv_len, 12, 1)
                self.explorer_hover_pv_len = hlen
                bw.show_explorer_state(
                    preview=preview,
                    turn=a_turn,
                    seq=active,
                    candidates=snap.candidates,
                    next_player=snap.next_player,
                    current_game_details=cur_details,
                    max_loss=snap.max_line_points_lost,
                    hover_pv_len=hlen,
                )
                if bw._hover_coord is not None:
                    self._on_explorer_hover_coord(bw._hover_coord)
        else:
            self.timeline_label = ""
            bw.show_explorer_state(
                preview=bw.preview_data,
                turn=int(bw.preview_turn),
                seq=active,
                candidates=snap.candidates,
                next_player=snap.next_player,
            )

    # --- Preview Transport & Handoff to Main Analysis ---

    def jump_preview(self, target: str) -> None:
        bw = self.board_widget
        if bw is None or not bw.preview_active or bw.preview_data is None:
            return
        sp_obj = bw.preview_data.span
        if target == "game_start":
            bw.jump_preview_turn(0)
        elif target == "span_start":
            if bw.ai_overlay is not None:
                bw.jump_preview_turn(bw.ai_overlay.turn)
            else:
                bw.jump_preview_turn(sp_obj.start_turn)
        elif target == "span_end":
            bw.jump_preview_turn(sp_obj.end_turn)
        elif target == "game_end":
            bw.jump_preview_turn(sp_obj.game.num_turns)
