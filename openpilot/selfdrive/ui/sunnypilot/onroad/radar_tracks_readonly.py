"""
Read-only HUD visualization for Hyundai CAN-FD front radar tracks (0x210-0x21F).

No control-path code; read-only `can` subscriber in the UI process. Subscribes
only after the live drive fingerprints a Hyundai CAN-FD vehicle, leaving zero
msgq/CPU footprint on other brands. Works during manual driving, stock ACC, and
openpilot longitudinal on HDA II cars (e.g. 2023 Ioniq 5, where openpilot long
disables the ADAS ECU 0x730 rather than radar 0x7d0; on HDA1 CANFD_RADAR_SCC
cars, openpilot long disables 0x7d0 so 0x210-0x21F stops broadcasting).
"""
import threading
import time
import numpy as np
import raylib_nb as rl

from openpilot.cereal import log, messaging
from openpilot.common.constants import CV
from openpilot.common.realtime import drop_realtime
from openpilot.common.swaglog import cloudlog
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
  from opendbc.car.hyundai.hyundaicanfd import CanBus as HyundaiCanFdBus
  from opendbc.car.hyundai.values import HyundaiFlags
except Exception:
  HyundaiCanFdBus = None
  HyundaiFlags = None

MOVING_RGB = (190, 125, 255)
ONCOMING_RGB = (255, 95, 60)
STATIONARY_RGB = (255, 255, 255)
UNKNOWN_RGB = (154, 168, 184)
LEAD_RING_COLOR = rl.Color(255, 215, 0, 240)

NO_TRAVERSAL_LIMIT = 2**64 - 1
_MAX_FUTURE_SKEW_S = 0.5
_SOCKET_RECV_TIMEOUT_MS = 100


def _boottime_s() -> float:
  """Return seconds on CLOCK_BOOTTIME (matching C++ nanos_since_boot / logMonoTime)."""
  if hasattr(time, "CLOCK_BOOTTIME"):
    return time.clock_gettime(time.CLOCK_BOOTTIME)
  return time.monotonic()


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
  if cp is None or HyundaiFlags is None or HyundaiCanFdBus is None or cp.brand != "hyundai":
    return None
  if not (cp.flags & HyundaiFlags.CANFD):
    return None
  if not cp.safetyConfigs:
    return None
  # Uses CanBusBase.offset = 4 * (len(safetyConfigs) - 1) for multi-panda rigs.
  return int(HyundaiCanFdBus(cp).ACAN)


class ReadOnlyRadarTracksRenderer:
  def __init__(self, compact: bool = False):
    self._compact = compact
    self._tracker = HyundaiRadar210Tracker()
    self._lock = threading.Lock()
    self._reader_thread: threading.Thread | None = None
    self._preferred_bus: int | None = None
    self._can_fields = None  # cached (address, dat, src) capnp schema fields
    self._font = None
    self._error_logged = False
    self._last_pill_state: tuple[float, list[RadarTrack210], RadarTrack210 | None] | None = None

  def _log_error_once(self, msg: str) -> None:
    if not self._error_logged:
      self._error_logged = True
      cloudlog.exception(msg)

  def _on_offroad_transition(self) -> None:
    with self._lock:
      self._tracker.reset()
      if not ui_state.started:
        self._preferred_bus = None
    self._last_pill_state = None
    self._error_logged = False

  def _maybe_start_reader(self) -> bool:
    """Gate CAN subscription to fingerprinted Hyundai CAN-FD drives only."""
    if not ui_state.started:
      return False

    # Prefer live sm["carParams"] once received; fall back to cached ui_state.CP
    # because card only re-publishes carParams every 50 s and a mid-drive UI
    # restart (or missed frame 0) would otherwise delay activation up to 50 s.
    cp = ui_state.sm["carParams"] if ui_state.received_since_started("carParams") else ui_state.CP
    preferred_bus = _preferred_bus_from_cp(cp)
    if preferred_bus is None:
      return False

    with self._lock:
      self._preferred_bus = preferred_bus
      self._tracker.set_preferred_bus(preferred_bus)

    if self._reader_thread is None:
      ui_state.add_offroad_transition_callback(self._on_offroad_transition)
      self._reader_thread = threading.Thread(
        target=self._reader_loop,
        name="readonly-radar-210",
        daemon=True,
      )
      self._reader_thread.start()

    return True

  def _process_raw_can_packet(self, raw_pkt: bytes, now: float) -> None:
    """Parse one serialized `can` Event, rejecting stale packets and non-target frames."""
    with self._lock:
      preferred_bus = self._preferred_bus
    if preferred_bus is None:
      return

    with log.Event.from_bytes(raw_pkt, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as event:
      mono_ns = event.logMonoTime
      if mono_ns == 0:
        return
      pkt_ts = mono_ns * 1e-9
      if (now - pkt_ts) > HyundaiRadar210Tracker.STREAM_TIMEOUT_S or pkt_ts > (now + _MAX_FUTURE_SKEW_S):
        return

      frames = event.can
      if len(frames) == 0:
        return

      if self._can_fields is None:
        fields = frames[0].schema.fields
        self._can_fields = (fields['address'], fields['dat'], fields['src'])

      addr_f, dat_f, src_f = self._can_fields
      matched: list[tuple[int, bytes, int]] = []
      for frame in frames:
        addr = frame._get_by_field(addr_f)
        if not (RADAR_210_START_ADDR <= addr <= RADAR_210_END_ADDR):
          continue
        src = frame._get_by_field(src_f)
        if src != preferred_bus:
          continue
        matched.append((addr, frame._get_by_field(dat_f), src))

    if matched:
      with self._lock:
        for addr, dat, src in matched:
          self._tracker.update_message(addr, dat, src, pkt_ts)

  def _reader_loop(self) -> None:
    """Continuously drain one persistent `can` socket off the UI render thread."""
    try:
      drop_realtime()
    except Exception:
      pass

    try:
      can_sock = messaging.sub_sock('can', conflate=False, timeout=_SOCKET_RECV_TIMEOUT_MS)
    except Exception:
      self._log_error_once("ReadOnlyRadarTracksRenderer failed to open can socket")
      return

    while True:
      try:
        raw_pkt = can_sock.receive()
        if raw_pkt is None:
          continue
        # Keep this single socket open across offroad pauses rather than closing
        # and reopening per drive (SubSocket::~SubSocket never decrements msgq's
        # NUM_READERS=25 counter, so reopening would eventually trigger evict-all).
        # The thread wakes at pandad's ~100 Hz can cadence while parked, but
        # discarding raw bytes without capnp deserialization is negligible CPU
        # and prevents any backlog from building in the 10 MB `can` queue.
        if not ui_state.started:
          continue
        self._process_raw_can_packet(raw_pkt, _boottime_s())
      except Exception:
        self._log_error_once("ReadOnlyRadarTracksRenderer reader loop failed")
        time.sleep(0.1)

  def draw_tracks(self, renderer) -> None:
    """Project and draw active 0x210-0x21F radar tracks onto the road view."""
    try:
      if not self._maybe_start_reader():
        self._last_pill_state = None
        return

      now = _boottime_s()
      with self._lock:
        if not self._tracker.has_recent_stream(now):
          self._last_pill_state = None
          return
        tracks = self._tracker.active_tracks(now)

      # Access renderer attributes inside the guarded block after stream check.
      map_to_screen = renderer._map_to_screen
      path_raw_points = renderer._path.raw_points
      path_offset_z = renderer._path_offset_z
      camera_offset = renderer._camera_offset
      draw_offset = renderer._draw_offset()

      path_x = path_raw_points[:, 0] if path_raw_points.size else np.empty((0,), dtype=np.float32)
      path_y = path_raw_points[:, 1] if path_raw_points.size else np.empty((0,), dtype=np.float32)
      path_z = path_raw_points[:, 2] if path_raw_points.size else np.empty((0,), dtype=np.float32)

      path_y_at_x = (lambda x: float(np.interp(x, path_x, path_y))) if path_x.size else None
      primary = self._tracker.primary_in_lane_track(
        tracks,
        path_y_at_x=path_y_at_x,
        camera_offset=camera_offset,
        radar_to_camera=RADAR_TO_CAMERA,
      )

      base_radius = 4 if self._compact else 8
      ox, oy = float(draw_offset[0]), float(draw_offset[1])

      for track in tracks:
        # Convert front-bumper radar distance into camera frame (matching mici
        # lead bars; intentionally ~1.52 m further than stock tici chevrons).
        cam_x = track.d_rel + RADAR_TO_CAMERA
        z = float(np.interp(cam_x, path_x, path_z)) if path_x.size else 0.0
        pt = map_to_screen(cam_x, -track.y_rel + camera_offset, z + path_offset_z)
        if pt is None:
          continue

        sx, sy = pt[0] + ox, pt[1] + oy
        color, radius = _track_color_and_radius(track, base_radius)
        if primary is not None and track.track_id == primary.track_id:
          rl.draw_ring(rl.Vector2(sx, sy), radius + 2.0, radius + 5.0, 0, 360, 24, LEAD_RING_COLOR)
        rl.draw_circle(int(sx), int(sy), radius, color)

      self._last_pill_state = (now, tracks, primary)
    except Exception:
      self._log_error_once("ReadOnlyRadarTracksRenderer draw_tracks failed")
      return

  def format_status_text(self, tracks: list[RadarTrack210], primary: RadarTrack210 | None) -> str:
    moving_cnt = sum(1 for t in tracks if t.is_moving)
    stat_cnt = sum(1 for t in tracks if t.motion_state in (MOTION_STATIONARY, MOTION_STOPPED))

    if primary is not None:
      dist_str = f"{primary.d_rel:.0f}m" if ui_state.is_metric else f"{primary.d_rel * 3.28084:.0f}ft"
      rel_spd = primary.v_rel * (CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH)
      spd_unit = "km/h" if ui_state.is_metric else "mph"
      lead_str = f"{primary.motion_tag} {dist_str} {rel_spd:+.0f}{spd_unit}"
    else:
      lead_str = "--"

    if self._compact:
      return f"RAW 210 {moving_cnt}M/{stat_cnt}S | {lead_str}"
    return f"RAW RADAR 0x210  {moving_cnt}M {stat_cnt}S  |  {lead_str}"

  def draw_status_pill(self, rect: rl.Rectangle, right_inset: int | None = None) -> None:
    """Draw the raw-radar status pill in the HUD overlay pass (above HudRenderer)."""
    try:
      if not ui_state.started or self._last_pill_state is None:
        return

      snap_ts, tracks, primary = self._last_pill_state
      if (_boottime_s() - snap_ts) > HyundaiRadar210Tracker.TRACK_TIMEOUT_S:
        return

      if self._font is None:
        self._font = gui_app.font(FontWeight.SEMI_BOLD)

      text = self.format_status_text(tracks, primary)
      font_size = 18 if self._compact else 28
      pad_x = 8 if self._compact else 14
      pad_y = 4 if self._compact else 8
      top_margin = 10 if self._compact else 30
      inset_x = right_inset if right_inset is not None else (52 if self._compact else 24)

      text_size = measure_text_cached(self._font, text, font_size, 0)
      pill_w = text_size.x + pad_x * 2
      pill_h = text_size.y + pad_y * 2
      pill_rect = rl.Rectangle(rect.x + rect.width - pill_w - inset_x, rect.y + top_margin, pill_w, pill_h)

      rl.draw_rectangle_rounded(pill_rect, 0.45, 8, rl.Color(0, 0, 0, 170))
      rl.draw_text_ex(self._font, text, rl.Vector2(pill_rect.x + pad_x, pill_rect.y + pad_y),
                      font_size, 0, rl.Color(235, 240, 255, 245))
    except Exception:
      self._log_error_once("ReadOnlyRadarTracksRenderer draw_status_pill failed")
      return
