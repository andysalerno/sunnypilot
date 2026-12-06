"""
Read-only parser for Hyundai/Kia/Genesis CAN-FD front radar tracks (0x210-0x21F).

Decodes the 16 x 32-byte CAN-FD messages (32 tracks total, 2 slots per message)
broadcast on A-CAN (bus 0 + offset on HDA II / LKA steering, bus 1 + offset on
LFA steering). This module is strictly for read-only HUD visualization and
diagnostics; it is never connected to radard, card, or vehicle control.

Provenance:
  Bundled staging opendbc (`_hyundai_canfd_common.dbc`) defines only CHECKSUM
  and COUNTER for RADAR_0x210-0x21f. Per-track bit offsets, endianness, and
  scales below come from a community reverse-engineered (non-OEM) layout
  published in `sunnypilot/opendbc@c662942dcbe`
  (`opendbc/dbc/generator/hyundai/hyundai_radar_210_21f.py`, pinned by
  `sunnypilot/sunnypilot` branch `ccnc-port-radar-tracks`, matching community
  `hyundai_radar_210_21f.dbc` definitions) and empirically validated across
  20 routes / 13.2M checksum-valid frames covering detailed and compact
  dialects.
"""
from collections.abc import Callable
from dataclasses import dataclass
import math

RADAR_210_START_ADDR = 0x210
RADAR_210_END_ADDR = 0x21F
RADAR_210_MSG_SIZE = 32
RADAR_210_MAX_VALID_DIST_M = 204.7  # 204.75 m is the empty-slot sentinel

# Track lifecycle states (detailed STATE or mapped from compact STATE_ALT)
STATE_EMPTY = 0
STATE_TENTATIVE_1 = 1
STATE_TENTATIVE_2 = 2
STATE_MEASURED = 3
STATE_COASTED = 4

# Ground-frame target motion classes (MOTION_STATE).
# Note: values 3 (STOPPED) and 4 (ONCOMING) are only observed on the compact
# 0x210 dialect (Tucson/Sportage/Santa Cruz). The detailed 0x210 dialect (e.g.
# 2023 Ioniq 5) only emits 0-2: stopped cars report STATIONARY, and oncoming
# targets report MOVING or UNKNOWN.
MOTION_UNKNOWN = 0
MOTION_STATIONARY = 1
MOTION_MOVING = 2
MOTION_STOPPED = 3
MOTION_ONCOMING = 4

_STATE_ALT_TO_STATE = (STATE_EMPTY, STATE_TENTATIVE_1, STATE_MEASURED, STATE_COASTED)
# Local panda bus indices for A-CAN / E-CAN (bus % 4 == 2 is CAN.CAM, the
# camera-side bus, which may carry forwarded radar copies).
_AUTO_DETECT_BUS_MODS = (0, 1)


def _gen_crc16_xmodem_table() -> tuple[int, ...]:
  table = []
  for i in range(256):
    crc = i << 8
    for _ in range(8):
      crc = (((crc << 1) ^ 0x1021) & 0xFFFF) if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    table.append(crc)
  return tuple(table)


_CRC16_XMODEM = _gen_crc16_xmodem_table()
_HKG_CANFD_CRC_XOR = {8: 0x5F29, 16: 0x041D, 24: 0x819D, 32: 0x9F5B}


def hkg_can_fd_checksum(address: int, data: bytes | bytearray) -> int:
  """16-bit HKG CAN-FD checksum matching opendbc/car/hyundai/hyundaicanfd.py.

  Kept stdlib-only so this parser and its unit tests run without importing
  numpy/pycapnp via opendbc.car.
  """
  crc = 0
  for i in range(2, len(data)):
    crc = ((crc << 8) ^ _CRC16_XMODEM[(crc >> 8) ^ data[i]]) & 0xFFFF
  crc = ((crc << 8) ^ _CRC16_XMODEM[(crc >> 8) ^ (address & 0xFF)]) & 0xFFFF
  crc = ((crc << 8) ^ _CRC16_XMODEM[(crc >> 8) ^ ((address >> 8) & 0xFF)]) & 0xFFFF
  return crc ^ _HKG_CANFD_CRC_XOR.get(len(data), 0)


def _sign_extend(value: int, bits: int) -> int:
  sign_bit = 1 << (bits - 1)
  return value - (1 << bits) if (value & sign_bit) else value


@dataclass(frozen=True)
class RadarTrack210:
  """Single active radar track slot from 0x210-0x21F.

  Dialect-divergent unused fields (REL_LAT_SPEED, whose sign flips between
  detailed and compact dialects, plus uncalibrated TRACK_QUALITY/RCS and
  unused AGE/COAST_AGE/REL_ACCEL) are intentionally omitted until a consumer
  needs normalized dialect handling.
  """
  address: int
  slot: int
  bus: int
  state: int
  motion_state: int
  d_rel: float
  y_rel: float
  v_rel: float

  @property
  def track_id(self) -> int:
    """CAN message slot index (0..31), NOT a persistent object ID across slot reuse.

    Future temporal/model consumers must handle slot handoffs (e.g. AGE resets
    on detailed 210 or compact OBJECT_ID bytes 16/17).
    """
    return (self.address - RADAR_210_START_ADDR) * 2 + self.slot

  @property
  def is_coasted(self) -> bool:
    return self.state == STATE_COASTED

  @property
  def is_moving(self) -> bool:
    return self.motion_state in (MOTION_MOVING, MOTION_ONCOMING)

  @property
  def motion_tag(self) -> str:
    if self.motion_state == MOTION_MOVING:
      return "M"
    if self.motion_state == MOTION_ONCOMING:
      return "O"
    if self.motion_state == MOTION_STOPPED:
      return "ST"
    if self.motion_state == MOTION_STATIONARY:
      return "S"
    return "?"


def decode_radar_210_frame(address: int, data: bytes | bytearray, bus: int = 0) -> tuple[RadarTrack210 | None, RadarTrack210 | None] | None:
  """
  Validate and decode one 32-byte Hyundai CAN-FD 0x210-0x21F radar message.

  Returns None if the message is out of range, wrong size, or fails CRC16.
  Otherwise returns a 2-tuple (slot_0_track, slot_1_track) where each entry is
  a RadarTrack210 if valid/active (MEASURED or COASTED) or None if inactive.
  """
  if not (RADAR_210_START_ADDR <= address <= RADAR_210_END_ADDR) or len(data) != RADAR_210_MSG_SIZE:
    return None

  expected_crc = int.from_bytes(data[0:2], "little")
  if hkg_can_fd_checksum(address, data) != expected_crc:
    return None

  decoded: list[RadarTrack210 | None] = []
  for slot in (0, 1):
    hdr = 3 + slot * 16
    state_alt = data[hdr] & 0x03
    motion_state = (data[hdr] >> 3) & 0x07
    state_raw = (data[hdr + 3] >> 4) & 0x07

    state = state_raw if state_raw != 0 else _STATE_ALT_TO_STATE[state_alt]
    if state not in (STATE_MEASURED, STATE_COASTED):
      decoded.append(None)
      continue

    kin = 8 + slot * 16
    word = int.from_bytes(data[kin:kin + 8], "little")
    d_rel = (word & 0xFFF) * 0.05
    # LAT_DIST is treated as left-positive (matching openpilot yRel, supported
    # by +0.991/+0.993 corner-radar correlation in
    # sunnypilot/sunnypilot@ccnc-port-radar-tracks:tools/radar/SIGNALS.md;
    # confirm visually on-car that targets in the left lane draw left of path).
    y_rel = _sign_extend((word >> 12) & 0xFFF, 12) * 0.05
    v_rel = _sign_extend((word >> 24) & 0x3FFF, 14) * 0.01

    if not (0.0 < d_rel < RADAR_210_MAX_VALID_DIST_M and math.isfinite(y_rel) and math.isfinite(v_rel)):
      decoded.append(None)
      continue

    decoded.append(RadarTrack210(
      address=address,
      slot=slot,
      bus=bus,
      state=state,
      motion_state=motion_state,
      d_rel=d_rel,
      y_rel=y_rel,
      v_rel=v_rel,
    ))

  return decoded[0], decoded[1]


class HyundaiRadar210Tracker:
  """Maintains the latest active 0x210-0x21F radar tracks from a single A-CAN bus.

  Hold timeouts and STATE_COASTED acceptance are tuned for flicker-free
  read-only HUD dots (unsuitable for longitudinal control or model training).
  """

  TRACK_TIMEOUT_S = 0.2   # ~4 radar cycles at 20 Hz; HUD-only hold window
  STREAM_TIMEOUT_S = 1.5

  def __init__(self, preferred_bus: int | None = None):
    self._preferred_bus: int | None = preferred_bus if (preferred_bus is not None and preferred_bus >= 0) else None
    self._locked_bus: int | None = None
    self._slots: dict[tuple[int, int], tuple[RadarTrack210, float]] = {}
    self._slot_ts: dict[tuple[int, int], float] = {}
    self._last_frame_ts: float = -1.0

  @property
  def active_bus(self) -> int | None:
    return self._locked_bus

  def set_preferred_bus(self, bus: int | None) -> None:
    normalized = bus if (bus is not None and bus >= 0) else None
    if normalized != self._preferred_bus:
      self._preferred_bus = normalized
      if self._preferred_bus is not None and self._locked_bus not in (None, self._preferred_bus):
        self._locked_bus = None
        self._slots.clear()
        self._slot_ts.clear()

  def reset(self) -> None:
    self._slots.clear()
    self._slot_ts.clear()
    self._locked_bus = None
    self._last_frame_ts = -1.0

  def update_message(self, address: int, data: bytes | bytearray, bus: int, pkt_ts: float) -> bool:
    if bus < 0:
      return False
    if self._preferred_bus is not None:
      if bus != self._preferred_bus:
        return False
    else:
      if (bus % 4) not in _AUTO_DETECT_BUS_MODS:
        return False
      if self._locked_bus is not None and bus != self._locked_bus:
        return False

    result = decode_radar_210_frame(address, data, bus=bus)
    if result is None:
      return False

    self._locked_bus = bus
    self._last_frame_ts = max(self._last_frame_ts, pkt_ts)
    for slot, track in enumerate(result):
      key = (address, slot)
      prev_ts = self._slot_ts.get(key)
      if prev_ts is not None and pkt_ts < prev_ts:
        continue
      self._slot_ts[key] = pkt_ts
      if track is None:
        self._slots.pop(key, None)
      else:
        self._slots[key] = (track, pkt_ts)
    return True

  def has_recent_stream(self, now: float) -> bool:
    return self._last_frame_ts >= 0.0 and (now - self._last_frame_ts) <= self.STREAM_TIMEOUT_S

  def active_tracks(self, now: float) -> list[RadarTrack210]:
    expired = [k for k, (_, ts) in self._slots.items() if (now - ts) > self.TRACK_TIMEOUT_S]
    for k in expired:
      del self._slots[k]
    tracks = [track for track, _ in self._slots.values()]
    tracks.sort(key=lambda t: t.d_rel)
    return tracks

  @staticmethod
  def primary_in_lane_track(
    tracks: list[RadarTrack210],
    max_abs_y: float = 1.8,
    path_y_at_x: Callable[[float], float] | None = None,
    camera_offset: float = 0.0,
    radar_to_camera: float = 1.52,
  ) -> RadarTrack210 | None:
    """Select the primary in-lane track for HUD highlighting and pill readout.

    When `path_y_at_x` is provided (returning right-positive model path Y
    already shifted by `+ camera_offset`, matching `ModelRenderer._path`),
    lateral distance is evaluated relative to the curved path with
    `camera_offset` cancelled cleanly; otherwise falls back to straight-line
    `|y_rel| <= max_abs_y`.

    Prioritizes same-direction moving/stopped tracks (`MOTION_MOVING`,
    `MOTION_STOPPED`) and closing stationary in-lane tracks (`MOTION_STATIONARY`
    with `v_rel < -0.5` m/s, since detailed 0x210 reports stopped cars as
    `STATIONARY` — excluding `MOTION_ONCOMING`), preferring measured over
    coasted tracks, and falls back to any remaining in-lane track otherwise.
    """
    if path_y_at_x is not None:
      in_lane = [
        t for t in tracks
        if abs((-t.y_rel + camera_offset) - path_y_at_x(t.d_rel + radar_to_camera)) <= max_abs_y
      ]
    else:
      in_lane = [t for t in tracks if abs(t.y_rel) <= max_abs_y]

    if not in_lane:
      return None

    priority = [
      t for t in in_lane
      if t.motion_state in (MOTION_MOVING, MOTION_STOPPED)
      or (t.motion_state == MOTION_STATIONARY and t.v_rel < -0.5)
    ]
    candidates = priority or in_lane
    measured = [t for t in candidates if not t.is_coasted]
    return min(measured or candidates, key=lambda t: t.d_rel)
