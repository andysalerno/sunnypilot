import unittest

from openpilot.selfdrive.ui.sunnypilot.onroad.hyundai_radar_210_parser import (
  HyundaiRadar210Tracker,
  MOTION_MOVING,
  MOTION_ONCOMING,
  MOTION_STATIONARY,
  MOTION_STOPPED,
  STATE_COASTED,
  STATE_EMPTY,
  STATE_MEASURED,
  STATE_TENTATIVE_1,
  decode_radar_210_frame,
  hkg_can_fd_checksum,
)

# Golden 32-byte raw-hex fixtures independently bit-packed from the community
# `hyundai_radar_210_21f.dbc` layout with CRCs computed via opendbc/car/crc.py.
# (Replace or supplement with real captured 2023 Ioniq 5 frames after first drive.)
GOLDEN_0x210_DETAILED = bytes.fromhex(
  "7dfd07125c2d300e4f33febb3e2ac0fb0000000b3d0c43f7724103283bf15f01"
)
GOLDEN_0x215_COMPACT_AND_SENTINEL = bytes.fromhex(
  "8800632200000000b064043c360000000000000a00000000ff0f000000000000"
)
GOLDEN_0x21F_TENTATIVE_AND_STOPPED = bytes.fromhex(
  "3f66ff11000010002c01009c3f0000000000001a00003000f190ffd13c000000"
)


def _pack_signed(value: int, bits: int) -> int:
  return value & ((1 << bits) - 1)


def _build_tracker_fixture(
  address: int,
  slot0: dict | None = None,
  slot1: dict | None = None,
  counter: int = 1,
  corrupt_crc: bool = False,
) -> bytes:
  """Helper used strictly for HyundaiRadar210Tracker state-machine tests."""
  buf = bytearray(32)
  buf[2] = counter & 0xFF

  for idx, slot in enumerate((slot0, slot1)):
    if not slot:
      continue
    hdr = 3 + idx * 16
    buf[hdr] = (slot.get("state_alt", 0) & 0x03) | ((slot.get("motion_state", 0) & 0x07) << 3)
    buf[hdr + 3] = (slot.get("state", 0) & 0x07) << 4

    d_raw = round(slot.get("d_rel", 0.0) / 0.05) & 0xFFF
    y_raw = _pack_signed(round(slot.get("y_rel", 0.0) / 0.05), 12)
    v_raw = _pack_signed(round(slot.get("v_rel", 0.0) / 0.01), 14)

    word = d_raw | (y_raw << 12) | (v_raw << 24)
    kin = 8 + idx * 16
    buf[kin:kin + 8] = word.to_bytes(8, "little")

  crc = hkg_can_fd_checksum(address, buf)
  if corrupt_crc:
    crc ^= 0x0001
  buf[0:2] = crc.to_bytes(2, "little")
  return bytes(buf)


class TestHyundaiRadar210Parser(unittest.TestCase):
  def test_golden_detailed_frame_both_slots(self):
    res = decode_radar_210_frame(0x210, GOLDEN_0x210_DETAILED, bus=0)
    self.assertIsNotNone(res)
    t0, t1 = res
    assert t0 is not None and t1 is not None

    self.assertEqual(t0.track_id, 0)
    self.assertEqual(t0.state, STATE_MEASURED)
    self.assertEqual(t0.motion_state, MOTION_MOVING)
    self.assertEqual(t0.motion_tag, "M")
    self.assertAlmostEqual(t0.d_rel, 42.35, places=2)
    self.assertAlmostEqual(t0.y_rel, -1.45, places=2)
    self.assertAlmostEqual(t0.v_rel, -3.25, places=2)
    self.assertFalse(t0.is_coasted)
    self.assertTrue(t0.is_moving)

    self.assertEqual(t1.track_id, 1)
    self.assertEqual(t1.state, STATE_COASTED)
    self.assertEqual(t1.motion_state, MOTION_STATIONARY)
    self.assertEqual(t1.motion_tag, "S")
    self.assertAlmostEqual(t1.d_rel, 18.50, places=2)
    self.assertAlmostEqual(t1.y_rel, 2.60, places=2)
    self.assertAlmostEqual(t1.v_rel, -12.40, places=2)
    self.assertTrue(t1.is_coasted)
    self.assertFalse(t1.is_moving)

  def test_golden_compact_state_alt_and_sentinel_filtering(self):
    res = decode_radar_210_frame(0x215, GOLDEN_0x215_COMPACT_AND_SENTINEL, bus=1)
    self.assertIsNotNone(res)
    t0, t1 = res
    assert t0 is not None
    self.assertEqual(t0.track_id, 10)
    self.assertEqual(t0.state, STATE_MEASURED)
    self.assertEqual(t0.motion_state, MOTION_ONCOMING)
    self.assertEqual(t0.motion_tag, "O")
    self.assertAlmostEqual(t0.d_rel, 60.0, places=2)
    self.assertAlmostEqual(t0.y_rel, 3.50, places=2)
    self.assertAlmostEqual(t0.v_rel, -25.0, places=2)
    # 204.75 m empty-slot sentinel must be filtered out
    self.assertIsNone(t1)

  def test_golden_tentative_filtered_and_stopped_decoded(self):
    res = decode_radar_210_frame(0x21F, GOLDEN_0x21F_TENTATIVE_AND_STOPPED, bus=0)
    self.assertIsNotNone(res)
    t0, t1 = res
    self.assertIsNone(t0)
    assert t1 is not None
    self.assertEqual(t1.track_id, 31)
    self.assertEqual(t1.state, STATE_MEASURED)
    self.assertEqual(t1.motion_state, MOTION_STOPPED)
    self.assertEqual(t1.motion_tag, "ST")
    self.assertAlmostEqual(t1.d_rel, 12.05, places=2)
    self.assertAlmostEqual(t1.y_rel, -0.35, places=2)
    self.assertAlmostEqual(t1.v_rel, -8.15, places=2)

  def test_crc_parity_with_upstream_opendbc_when_available(self):
    try:
      from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum as upstream_crc
    except ImportError:
      self.skipTest("opendbc dependencies not installed in bare test environment")

    for addr, raw in (
      (0x210, GOLDEN_0x210_DETAILED),
      (0x215, GOLDEN_0x215_COMPACT_AND_SENTINEL),
      (0x21F, GOLDEN_0x21F_TENTATIVE_AND_STOPPED),
    ):
      self.assertEqual(hkg_can_fd_checksum(addr, raw), upstream_crc(addr, None, bytearray(raw)))

  def test_rejects_bad_crc_wrong_size_and_out_of_range(self):
    corrupted = bytearray(GOLDEN_0x210_DETAILED)
    corrupted[0] ^= 0x01
    self.assertIsNone(decode_radar_210_frame(0x210, corrupted))
    self.assertIsNone(decode_radar_210_frame(0x20F, GOLDEN_0x210_DETAILED))
    self.assertIsNone(decode_radar_210_frame(0x220, GOLDEN_0x210_DETAILED))
    self.assertIsNone(decode_radar_210_frame(0x210, GOLDEN_0x210_DETAILED[:16]))

    inactive = _build_tracker_fixture(
      0x211,
      slot0=dict(state=STATE_TENTATIVE_1, d_rel=15.0),
      slot1=dict(state=STATE_EMPTY, d_rel=15.0),
    )
    self.assertEqual(decode_radar_210_frame(0x211, inactive), (None, None))

  def test_tracker_multi_panda_bus_and_auto_detect(self):
    # Dual-panda rig: A-CAN on bus 4, camera-side bus on bus 6
    tracker = HyundaiRadar210Tracker(preferred_bus=4)
    self.assertFalse(tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=0, pkt_ts=10.0))
    self.assertFalse(tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=6, pkt_ts=10.0))
    self.assertTrue(tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=4, pkt_ts=10.0))
    self.assertEqual(tracker.active_bus, 4)

    # Auto-detect rejects camera-side buses (2, 6) and locks onto first valid bus 0/1/4/5
    auto_tracker = HyundaiRadar210Tracker()
    self.assertFalse(auto_tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=2, pkt_ts=10.0))
    self.assertFalse(auto_tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=6, pkt_ts=10.0))
    self.assertTrue(auto_tracker.update_message(0x210, GOLDEN_0x210_DETAILED, bus=5, pkt_ts=10.0))
    self.assertEqual(auto_tracker.active_bus, 5)

  def test_tracker_non_regressing_timestamps_and_tightened_timeout(self):
    tracker = HyundaiRadar210Tracker(preferred_bus=0)
    f_near = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=30.0, y_rel=0.0, v_rel=-1.0),
    )
    f_old = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=99.0, y_rel=0.0, v_rel=-1.0),
    )

    self.assertTrue(tracker.update_message(0x210, f_near, bus=0, pkt_ts=100.0))
    # Out-of-order older packet must not overwrite slot0 or regress _last_frame_ts
    self.assertTrue(tracker.update_message(0x210, f_old, bus=0, pkt_ts=99.5))
    tracks = tracker.active_tracks(100.1)
    self.assertEqual(len(tracks), 1)
    self.assertAlmostEqual(tracks[0].d_rel, 30.0, places=2)

    # Tightened TRACK_TIMEOUT_S = 0.2s expires stale slots quickly
    self.assertEqual(tracker.active_tracks(100.25), [])
    self.assertTrue(tracker.has_recent_stream(101.0))
    self.assertFalse(tracker.has_recent_stream(101.6))

  def test_primary_in_lane_priority_and_stationary_fallback(self):
    tracker = HyundaiRadar210Tracker(preferred_bus=0)
    # Detailed 0x210 reports stopped cars as STATIONARY: a closer closing
    # in-lane stationary track (20m, v_rel=-15 m/s) beats a farther moving
    # track (35m), while oncoming (15m) and adjacent-lane (12m, y=3.6) are skipped.
    f_mixed = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=35.0, y_rel=0.5, v_rel=-2.0),
      slot1=dict(state=STATE_MEASURED, motion_state=MOTION_STATIONARY, d_rel=20.0, y_rel=0.2, v_rel=-15.0),
    )
    f_oncoming_and_adjacent = _build_tracker_fixture(
      0x211,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_ONCOMING, d_rel=15.0, y_rel=0.1, v_rel=-25.0),
      slot1=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=12.0, y_rel=3.6, v_rel=-1.0),
    )
    tracker.update_message(0x210, f_mixed, bus=0, pkt_ts=1.0)
    tracker.update_message(0x211, f_oncoming_and_adjacent, bus=0, pkt_ts=1.0)

    primary = tracker.primary_in_lane_track(tracker.active_tracks(1.05))
    assert primary is not None
    self.assertAlmostEqual(primary.d_rel, 20.0, places=2)
    self.assertEqual(primary.motion_tag, "S")

    # Non-closing stationary track (v_rel=0.0, e.g. ego stopped) still yields to
    # a moving same-direction track ahead, while MOTION_STOPPED is prioritized.
    t2 = HyundaiRadar210Tracker(preferred_bus=0)
    f_non_closing = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=35.0, y_rel=0.5, v_rel=2.0),
      slot1=dict(state=STATE_MEASURED, motion_state=MOTION_STATIONARY, d_rel=18.0, y_rel=0.1, v_rel=0.0),
    )
    t2.update_message(0x210, f_non_closing, bus=0, pkt_ts=1.0)
    primary = t2.primary_in_lane_track(t2.active_tracks(1.05))
    assert primary is not None
    self.assertAlmostEqual(primary.d_rel, 35.0, places=2)
    self.assertEqual(primary.motion_tag, "M")

    f_stopped = _build_tracker_fixture(
      0x212,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_STOPPED, d_rel=24.0, y_rel=0.0, v_rel=-10.0),
    )
    t2.update_message(0x212, f_stopped, bus=0, pkt_ts=1.06)
    primary = t2.primary_in_lane_track(t2.active_tracks(1.06))
    assert primary is not None
    self.assertAlmostEqual(primary.d_rel, 24.0, places=2)
    self.assertEqual(primary.motion_tag, "ST")

    # Non-closing stationary-only fallback still returns the closest in-lane track
    stat_tracker = HyundaiRadar210Tracker(preferred_bus=0)
    f_stat = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_STATIONARY, d_rel=22.0, y_rel=0.1, v_rel=0.0),
    )
    stat_tracker.update_message(0x210, f_stat, bus=0, pkt_ts=2.0)
    primary = stat_tracker.primary_in_lane_track(stat_tracker.active_tracks(2.05))
    assert primary is not None
    self.assertAlmostEqual(primary.d_rel, 22.0, places=2)
    self.assertEqual(primary.motion_tag, "S")

  def test_primary_in_lane_curved_path_with_camera_offset(self):
    # Right-hand 250 m radius curve: at cam_x=50 m, path curves right by +5.0 m
    # in right-positive model coordinates, plus a +0.15 m camera_offset.
    camera_offset = 0.15

    def path_y_at_x(cam_x: float) -> float:
      return (cam_x * cam_x) / (2.0 * 250.0) + camera_offset

    tracker = HyundaiRadar210Tracker(preferred_bus=0)
    # In-lane car around the right curve: d_rel=48.48 m (cam_x=50 m), y_rel=-5.0 m (5 m right)
    # Adjacent left-lane car straight ahead: d_rel=30.0 m (cam_x=31.52 m, path_y~2.0 m right), y_rel=0.0 m (2 m left of curved path)
    f_curve = _build_tracker_fixture(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=48.5, y_rel=-5.0, v_rel=-1.0),
      slot1=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=30.0, y_rel=0.0, v_rel=-1.0),
    )
    tracker.update_message(0x210, f_curve, bus=0, pkt_ts=5.0)
    tracks = tracker.active_tracks(5.05)

    primary = tracker.primary_in_lane_track(
      tracks,
      max_abs_y=1.8,
      path_y_at_x=path_y_at_x,
      camera_offset=camera_offset,
      radar_to_camera=1.52,
    )
    assert primary is not None
    self.assertAlmostEqual(primary.d_rel, 48.5, places=2)
    self.assertAlmostEqual(primary.y_rel, -5.0, places=2)


if __name__ == "__main__":
  unittest.main()
