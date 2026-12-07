"""
High-visibility onroad HUD indicator when the driving model plans a non-lead stop.

Works regardless of whether openpilot longitudinal control is enabled or
disabled (manual driving, stock ACC, or alpha longitudinal) so drivers can see
in peripheral vision when the model plans to stop for a red light or stop sign.
No control-path code; reads only `ui_state.sm` already subscribed by the UI.
"""
import math
import time
import raylib_nb as rl

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.sunnypilot.onroad.model_stop_detector import (
  ModelStopDetector,
  extract_lead_distances,
  is_stop_prediction_alert_enabled,
)
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

CARD_BG_COLOR = rl.Color(125, 16, 22, 225)
CARD_BORDER_COLOR = rl.Color(255, 255, 255, 235)
OCTAGON_FILL_COLOR = rl.Color(218, 32, 38, 255)
OCTAGON_RIM_COLOR = rl.Color(255, 255, 255, 255)
TEXT_PRIMARY_COLOR = rl.Color(255, 255, 255, 255)
TEXT_SUBTITLE_COLOR = rl.Color(255, 215, 215, 235)


def build_octagon_fan_points(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
  """Return triangle-fan vertices for a flat-top STOP octagon with Raylib 2D CCW winding.

  In screen coordinates (+x right, +y down), Raylib 2D triangle fans require
  negative 2D cross products (decreasing angle) to avoid backface culling.
  """
  pts: list[tuple[float, float]] = [(cx, cy)]
  for k in range(9):
    theta = -math.pi / 8.0 - k * (math.pi / 4.0)
    pts.append((cx + radius * math.cos(theta), cy + radius * math.sin(theta)))
  return pts


class ModelStopIndicator:
  def __init__(self, compact: bool = False):
    self._compact = compact
    self._detector = ModelStopDetector()
    self._callback_registered = False
    self._font_bold = None
    self._font_semi = None
    self._error_logged = False
    self._enabled = True
    self._last_cfg_check = -1e9

  def _on_offroad_transition(self) -> None:
    self._detector.reset()
    self._error_logged = False
    self._last_cfg_check = -1e9

  def _is_enabled(self, now: float) -> bool:
    if (now - self._last_cfg_check) >= 1.0:
      self._enabled = is_stop_prediction_alert_enabled()
      self._last_cfg_check = now
    return self._enabled

  def _log_error_once(self, msg: str) -> None:
    if not self._error_logged:
      self._error_logged = True
      cloudlog.exception(msg)

  def _ensure_initialized(self) -> None:
    if not self._callback_registered:
      ui_state.add_offroad_transition_callback(self._on_offroad_transition)
      self._callback_registered = True
    if self._font_bold is None:
      self._font_bold = gui_app.font(FontWeight.BOLD)
    if self._font_semi is None:
      self._font_semi = gui_app.font(FontWeight.SEMI_BOLD)

  def render(self, rect: rl.Rectangle) -> None:
    """Update stop detector from ui_state.sm and draw a high-contrast STOP badge when active."""
    try:
      if not ui_state.started:
        return
      if not ui_state.received_since_started("modelV2") or not ui_state.received_since_started("carState"):
        return

      self._ensure_initialized()
      now = time.monotonic()
      if not self._is_enabled(now):
        self._detector.reset()
        return

      sm = ui_state.sm
      model = sm["modelV2"]
      radar_state = sm["radarState"] if sm.valid["radarState"] else None
      lead_distances = extract_lead_distances(model, radar_state)

      state = self._detector.update(
        vx=model.velocity.x,
        px=model.position.x,
        model_updated=sm.updated["modelV2"],
        v_ego=sm["carState"].vEgo,
        lead_distances=lead_distances,
        now=now,
      )
      if not state.visible:
        return

      self._draw_stop_card(rect, state.distance_m)
    except Exception:
      self._log_error_once("ModelStopIndicator render failed")
      return

  def _draw_stop_card(self, rect: rl.Rectangle, distance_m: float) -> None:
    if self._font_bold is None or self._font_semi is None:
      return

    dist_text = f"{distance_m:.0f}m" if ui_state.is_metric else f"{distance_m * 3.28084:.0f}ft"
    subtitle = "MODEL STOP"

    if self._compact:
      card_h = 84
      oct_r = 31.0
      stop_font_sz = 18
      dist_font_sz = 34
      sub_font_sz = 15
      pad_x = 14
      gap = 12
      top_y = rect.y + 48
      border_w = 3
    else:
      card_h = 136
      oct_r = 50.0
      stop_font_sz = 28
      dist_font_sz = 56
      sub_font_sz = 22
      pad_x = 24
      gap = 20
      top_y = rect.y + 44
      border_w = 4

    dist_sz = measure_text_cached(self._font_bold, dist_text, dist_font_sz, 0)
    sub_sz = measure_text_cached(self._font_semi, subtitle, sub_font_sz, 0)
    text_col_w = max(dist_sz.x, sub_sz.x)
    card_w = min(rect.width - 16, pad_x * 2 + oct_r * 2 + gap + text_col_w)
    card_x = rect.x + (rect.width - card_w) / 2.0
    card_rect = rl.Rectangle(card_x, top_y, card_w, card_h)

    rl.draw_rectangle_rounded(card_rect, 0.28, 10, CARD_BG_COLOR)
    rl.draw_rectangle_rounded_lines_ex(card_rect, 0.28, 10, border_w, CARD_BORDER_COLOR)

    # Bold red STOP octagon with crisp white border
    cx = card_x + pad_x + oct_r
    cy = top_y + card_h / 2.0
    outer_pts = [rl.Vector2(x, y) for x, y in build_octagon_fan_points(cx, cy, oct_r)]
    inner_pts = [rl.Vector2(x, y) for x, y in build_octagon_fan_points(cx, cy, oct_r - (3.0 if self._compact else 4.5))]
    rl.draw_triangle_fan(outer_pts, len(outer_pts), OCTAGON_RIM_COLOR)
    rl.draw_triangle_fan(inner_pts, len(inner_pts), OCTAGON_FILL_COLOR)

    stop_sz = measure_text_cached(self._font_bold, "STOP", stop_font_sz, 0)
    rl.draw_text_ex(
      self._font_bold,
      "STOP",
      rl.Vector2(cx - stop_sz.x / 2.0, cy - stop_sz.y / 2.0),
      stop_font_sz,
      0,
      TEXT_PRIMARY_COLOR,
    )

    # Distance + MODEL STOP label
    text_x = cx + oct_r + gap
    total_text_h = dist_sz.y + sub_sz.y + (2 if self._compact else 4)
    text_y = top_y + (card_h - total_text_h) / 2.0
    rl.draw_text_ex(self._font_bold, dist_text, rl.Vector2(text_x, text_y), dist_font_sz, 0, TEXT_PRIMARY_COLOR)
    rl.draw_text_ex(
      self._font_semi,
      subtitle,
      rl.Vector2(text_x, text_y + dist_sz.y + (2 if self._compact else 4)),
      sub_font_sz,
      0,
      TEXT_SUBTITLE_COLOR,
    )
