import unittest

from openpilot.selfdrive.ui.sunnypilot.onroad.hyundai_radar_210_parser import (
  HyundaiRadar210Tracker,
  MOTION_MOVING,
  MOTION_ONCOMING,
  MOTION_STATIONARY,
  STATE_COASTED,
  STATE_EMPTY,
  STATE_MEASURED,
  STATE_TENTATIVE_1,
  decode_radar_210_frame,
  hkg_can_fd_checksum,
)


def _pack_signed(value: int, bits: int) -> int:
  return value & ((1 << bits) - 1)


def _build_radar_210_frame(
  address: int,
  slot0: dict | None = None,
  slot1: dict | None = None,
  counter: int = 1,
  corrupt_crc: bool = False,
) -> bytes:
  buf = bytearray(32)
  buf[2] = counter & 0xFF

  for idx, slot in enumerate((slot0, slot1)):
    if not slot:
      continue
    hdr = 3 + idx * 16
    buf[hdr] = (slot.get("state_alt", 0) & 0x03) | ((slot.get("motion_state", 0) & 0x07) << 3)
    buf[hdr + 1] = slot.get("track_quality", 0) & 0x7F
    buf[hdr + 2] = slot.get("age", 0) & 0xFF
    buf[hdr + 3] = (slot.get("coast_age", 0) & 0x0F) | ((slot.get("state", 0) & 0x07) << 4)
    buf[hdr + 4] = _pack_signed(slot.get("rcs", 0), 8)

    d_raw = round(slot.get("d_rel", 0.0) / 0.05) & 0xFFF
    y_raw = _pack_signed(round(slot.get("y_rel", 0.0) / 0.05), 12)
    v_raw = _pack_signed(round(slot.get("v_rel", 0.0) / 0.01), 14)
    v_lat_raw = _pack_signed(round(slot.get("v_lat_rel", 0.0) / 0.01), 13)
    a_raw = _pack_signed(round(slot.get("a_rel", 0.0) / 0.05), 10)

    word = (
      d_raw
      | (y_raw << 12)
      | (v_raw << 24)
      | (v_lat_raw << 40)
      | (a_raw << 54)
    )
    kin = 8 + idx * 16
    buf[kin:kin + 8] = word.to_bytes(8, "little")

  crc = hkg_can_fd_checksum(address, buf)
  if corrupt_crc:
    crc ^= 0x0001
  buf[0:2] = crc.to_bytes(2, "little")
  return bytes(buf)


class TestHyundaiRadar210Parser(unittest.TestCase):
  def test_decode_both_slots_detailed_dialect(self):
    frame = _build_radar_210_frame(
      0x210,
      slot0=dict(
        state=STATE_MEASURED,
        motion_state=MOTION_MOVING,
        track_quality=92,
        age=45,
        coast_age=0,
        rcs=14,
        d_rel=42.35,
        y_rel=-1.45,
        v_rel=-3.25,
        v_lat_rel=0.42,
        a_rel=-0.85,
      ),
      slot1=dict(
        state=STATE_COASTED,
        motion_state=MOTION_STATIONARY,
        track_quality=61,
        age=12,
        coast_age=3,
        rcs=-9,
        d_rel=18.50,
        y_rel=2.60,
        v_rel=-12.40,
        v_lat_rel=-0.15,
        a_rel=0.25,
      ),
    )

    res = decode_radar_210_frame(0x210, frame, bus=0)
    self.assertIsNotNone(res)
    t0, t1 = res
    assert t0 is not None and t1 is not None

    self.assertEqual(t0.track_id, 0)
    self.assertEqual(t0.state, STATE_MEASURED)
    self.assertEqual(t0.motion_state, MOTION_MOVING)
    self.assertEqual(t0.track_quality, 92)
    self.assertEqual(t0.age, 45)
    self.assertEqual(t0.rcs, 14)
    self.assertAlmostEqual(t0.d_rel, 42.35, places=2)
    self.assertAlmostEqual(t0.y_rel, -1.45, places=2)
    self.assertAlmostEqual(t0.v_rel, -3.25, places=2)
    self.assertAlmostEqual(t0.v_lat_rel, 0.42, places=2)
    self.assertAlmostEqual(t0.a_rel, -0.85, places=2)
    self.assertFalse(t0.is_coasted)
    self.assertTrue(t0.is_moving)

    self.assertEqual(t1.track_id, 1)
    self.assertEqual(t1.state, STATE_COASTED)
    self.assertEqual(t1.motion_state, MOTION_STATIONARY)
    self.assertEqual(t1.coast_age, 3)
    self.assertEqual(t1.rcs, -9)
    self.assertAlmostEqual(t1.d_rel, 18.50, places=2)
    self.assertAlmostEqual(t1.y_rel, 2.60, places=2)
    self.assertAlmostEqual(t1.v_rel, -12.40, places=2)
    self.assertTrue(t1.is_coasted)
    self.assertFalse(t1.is_moving)

  def test_compact_state_alt_fallback_and_sentinel_filtering(self):
    # Compact dialect leaves detailed STATE=0 and uses STATE_ALT (2=MEASURED, 3=COASTED)
    frame = _build_radar_210_frame(
      0x215,
      slot0=dict(state=0, state_alt=2, motion_state=MOTION_ONCOMING, d_rel=60.0, y_rel=3.5, v_rel=-25.0),
      slot1=dict(state=0, state_alt=2, motion_state=MOTION_STATIONARY, d_rel=204.75, y_rel=0.0, v_rel=0.0),
    )
    res = decode_radar_210_frame(0x215, frame, bus=1)
    self.assertIsNotNone(res)
    t0, t1 = res
    assert t0 is not None
    self.assertEqual(t0.state, STATE_MEASURED)
    self.assertEqual(t0.motion_state, MOTION_ONCOMING)
    self.assertEqual(t0.track_id, 10)
    # 204.75 m empty-slot sentinel must be filtered out
    self.assertIsNone(t1)

  def test_rejects_bad_crc_wrong_size_and_tentative_tracks(self):
    bad_crc = _build_radar_210_frame(0x210, slot0=dict(state=STATE_MEASURED, d_rel=20.0), corrupt_crc=True)
    self.assertIsNone(decode_radar_210_frame(0x210, bad_crc))
    self.assertIsNone(decode_radar_210_frame(0x20F, bad_crc))
    self.assertIsNone(decode_radar_210_frame(0x210, bad_crc[:16]))

    tentative = _build_radar_210_frame(
      0x211,
      slot0=dict(state=STATE_TENTATIVE_1, d_rel=15.0),
      slot1=dict(state=STATE_EMPTY, d_rel=15.0),
    )
    res = decode_radar_210_frame(0x211, tentative)
    self.assertEqual(res, (None, None))

  def test_tracker_bus_filtering_expiration_and_closest_in_lane(self):
    tracker = HyundaiRadar210Tracker(preferred_bus=0)
    f_moving = _build_radar_210_frame(
      0x210,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=35.0, y_rel=0.5, v_rel=-2.0),
      slot1=dict(state=STATE_MEASURED, motion_state=MOTION_STATIONARY, d_rel=20.0, y_rel=0.2, v_rel=-15.0),
    )
    f_adjacent = _build_radar_210_frame(
      0x211,
      slot0=dict(state=STATE_MEASURED, motion_state=MOTION_MOVING, d_rel=12.0, y_rel=3.6, v_rel=-1.0),
    )

    # Forwarded bus-2 echo and non-preferred bus-1 must be ignored
    self.assertFalse(tracker.update_message(0x210, f_moving, bus=2, now=1.0))
    self.assertFalse(tracker.update_message(0x210, f_moving, bus=1, now=1.0))
    self.assertFalse(tracker.has_recent_stream(1.0))

    # Preferred HDA II A-CAN bus 0 is accepted
    self.assertTrue(tracker.update_message(0x210, f_moving, bus=0, now=1.0))
    self.assertTrue(tracker.update_message(0x211, f_adjacent, bus=0, now=1.05))
    self.assertTrue(tracker.has_recent_stream(1.1))

    tracks = tracker.active_tracks(1.1)
    self.assertEqual(len(tracks), 3)
    # Closest in-lane prefers moving target inside |y_rel| <= 1.8m over closer stationary/adjacent tracks
    closest = tracker.closest_in_lane_track(tracks)
    assert closest is not None
    self.assertAlmostEqual(closest.d_rel, 35.0, places=2)

    # Stale tracks expire after TRACK_TIMEOUT_S
    self.assertEqual(tracker.active_tracks(2.0), [])
    self.assertFalse(tracker.has_recent_stream(3.0))


if __name__ == "__main__":
  unittest.main()
