"""
Read-only HUD visualization for Hyundai CAN-FD front radar tracks (0x210-0x21F).

Subscribes directly to the read-only `can` cereal socket from the UI process so
radar detections can be observed onroad in every driving mode (manual, stock
ACC, or alpha longitudinal) with zero impact on radard, card, or vehicle control.
"""
import time
import numpy as np
import raylib_nb as rl

from openpilot.cereal import messaging
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.sunnypilot.onroad.hyundai_radar_210_parser import (
  HyundaiRadar210Tracker,
  MOTION_MOVING,
  MOTION_ONCOMING,
  MOTION_STATIONARY,
  MOTION_STOPPED,
  RADAR_210_END_ADDR,
  RADAR_210_START_ADDR,
  RadarTrack210,
)
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

try:
  from opendbc.car.hyundai.values import HyundaiFlags
except Exception:
  HyundaiFlags = None

MOVING_RGB = (190, 125, 255)
ONCOMING_RGB = (255, 95, 60)
STATIONARY_RGB = (255, 255, 255)
UNKNOWN_RGB = (154, 168, 184)
LEAD_RING_COLOR = rl.Color(255, 215, 0, 240)

MAX_CAN_PACKETS_PER_FRAME = 12


def _track_color_and_radius(track: RadarTrack210, base_radius: int) -> tuple[rl.Color, float]:
  alpha = 135 if track.is_coasted else 245
  if track.motion_state == MOTION_MOVING:
    return rl.Color(*MOVING_RGB, alpha), float(base_radius)
  if track.motion_state == MOTION_ONCOMING:
    return rl.Color(*ONCOMING_RGB, alpha), float(base_radius)
  if track.motion_state in (MOTION_STATIONARY, MOTION_STOPPED):
    return rl.Color(*STATIONARY_RGB, alpha), float(max(2, base_radius // 2))
  return rl.Color(*UNKNOWN_RGB, alpha), float(max(2, base_radius // 2))


def _preferred_bus_from_cp(cp) -> int | None:
  if cp is None or HyundaiFlags is None or cp.brand != "hyundai":
    return None
  if not (cp.flags & HyundaiFlags.CANFD):
    return None
  # On HDA II / LKA steering cars, A-CAN is bus 0; on LFA steering cars, A-CAN is bus 1.
  return 0 if (cp.flags & HyundaiFlags.CANFD_LKA_STEER_MSG) else 1


class ReadOnlyRadarTracksRenderer:
  def __init__(self, compact: bool = False):
    self._compact = compact
    self._tracker = HyundaiRadar210Tracker()
    self._can_sock = None
    self._was_started = False
    self._font = None

  def _ensure_initialized(self) -> None:
    if self._can_sock is None:
      self._can_sock = messaging.sub_sock('can', conflate=False)
    if self._font is None:
      self._font = gui_app.font(FontWeight.SEMI_BOLD)

  def _poll_can(self, now: float) -> None:
    if not ui_state.started:
      if self._was_started:
        self._tracker.reset()
        self._was_started = False
      return

    self._was_started = True
    self._ensure_initialized()
    self._tracker.set_preferred_bus(_preferred_bus_from_cp(ui_state.CP))

    # Drain bounded packets per frame before deserializing so UI frame rate can never stall.
    raw_packets = messaging.drain_sock_raw(self._can_sock, wait_for_one=False)
    if len(raw_packets) > MAX_CAN_PACKETS_PER_FRAME:
      raw_packets = raw_packets[-MAX_CAN_PACKETS_PER_FRAME:]

    for raw_pkt in raw_packets:
      pkt = messaging.log_from_bytes(raw_pkt)
      for msg in pkt.can:
        addr = msg.address
        if RADAR_210_START_ADDR <= addr <= RADAR_210_END_ADDR:
          self._tracker.update_message(addr, msg.dat, msg.src, now)

  def draw(self, rect: rl.Rectangle, map_to_screen, path_raw_points: np.ndarray,
           path_offset_z: float, camera_offset: float, draw_offset: np.ndarray) -> None:
    try:
      now = time.monotonic()
      self._poll_can(now)
      if not self._tracker.has_recent_stream(now):
        return

      tracks = self._tracker.active_tracks(now)
      closest = self._tracker.closest_in_lane_track(tracks)
      base_radius = 4 if self._compact else 8
      ox, oy = float(draw_offset[0]), float(draw_offset[1])

      path_x = path_raw_points[:, 0] if path_raw_points.size else np.empty((0,), dtype=np.float32)
      path_z = path_raw_points[:, 2] if path_raw_points.size else np.empty((0,), dtype=np.float32)

      for track in tracks:
        cam_x = track.d_rel + RADAR_TO_CAMERA
        z = float(np.interp(cam_x, path_x, path_z)) if path_x.size else 0.0
        pt = map_to_screen(cam_x, -track.y_rel + camera_offset, z + path_offset_z)
        if pt is None:
          continue

        sx, sy = pt[0] + ox, pt[1] + oy
        color, radius = _track_color_and_radius(track, base_radius)
        if closest is not None and track.track_id == closest.track_id:
          rl.draw_ring(rl.Vector2(sx, sy), radius + 2.0, radius + 5.0, 0, 360, 24, LEAD_RING_COLOR)
        rl.draw_circle(int(sx), int(sy), radius, color)

      self._draw_status_pill(rect, tracks, closest)
    except Exception:
      # Never allow read-only diagnostics visualization to disrupt the onroad UI.
      return

  def _draw_status_pill(self, rect: rl.Rectangle, tracks: list[RadarTrack210],
                        closest: RadarTrack210 | None) -> None:
    if self._font is None:
      return

    moving_cnt = sum(1 for t in tracks if t.is_moving)
    stat_cnt = sum(1 for t in tracks if t.motion_state in (MOTION_STATIONARY, MOTION_STOPPED))

    if closest is not None:
      dist_str = f"{closest.d_rel:.0f}m" if ui_state.is_metric else f"{closest.d_rel * 3.28084:.0f}ft"
      rel_spd = closest.v_rel * (CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH)
      spd_unit = "km/h" if ui_state.is_metric else "mph"
      lead_str = f"{dist_str} {rel_spd:+.0f}{spd_unit}"
    else:
      lead_str = "--"

    text = f"R210 {moving_cnt}M {stat_cnt}S | {lead_str}" if self._compact else f"RADAR 210  {moving_cnt}M {stat_cnt}S  |  {lead_str}"
    font_size = 20 if self._compact else 28
    pad_x = 10 if self._compact else 14
    pad_y = 6 if self._compact else 8
    margin = 10 if self._compact else 20

    text_size = measure_text_cached(self._font, text, font_size, 0)
    pill_w = text_size.x + pad_x * 2
    pill_h = text_size.y + pad_y * 2
    pill_rect = rl.Rectangle(rect.x + rect.width - pill_w - margin, rect.y + margin, pill_w, pill_h)

    rl.draw_rectangle_rounded(pill_rect, 0.45, 8, rl.Color(0, 0, 0, 170))
    rl.draw_text_ex(self._font, text, rl.Vector2(pill_rect.x + pad_x, pill_rect.y + pad_y),
                    font_size, 0, rl.Color(235, 240, 255, 245))
