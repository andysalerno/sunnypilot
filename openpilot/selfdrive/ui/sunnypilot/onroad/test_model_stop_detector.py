import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from openpilot.selfdrive.ui.sunnypilot.onroad.model_stop_detector import (
  CHIME_COOLDOWN_S,
  ModelStopDetector,
  extract_lead_distances,
  get_planned_stop_distance,
  is_stop_prediction_alert_enabled,
  set_stop_prediction_alert_enabled,
)


def _trajectory_stopping_at(stop_dist: float, v0: float = 12.0) -> tuple[list[float], list[float]]:
  """Build a simple 33-point trajectory decelerating linearly to 0 at stop_dist."""
  px = [stop_dist * i / 16.0 for i in range(33)]
  vx = [max(0.0, v0 * (1.0 - x / stop_dist)) if stop_dist > 0 else 0.0 for x in px]
  return vx, px


def _trajectory_cruising(v0: float = 12.0) -> tuple[list[float], list[float]]:
  px = [v0 * (i * 0.3) for i in range(33)]
  vx = [v0 for _ in range(33)]
  return vx, px


class TestModelStopDetector(unittest.TestCase):
  def test_get_planned_stop_distance_interpolation(self):
    vx = [10.0, 5.0, 2.0, 0.0, 0.0]
    px = [0.0, 10.0, 20.0, 30.0, 35.0]
    # Between (20.0, 2.0 m/s) and (30.0, 0.0 m/s), v=1.0 m/s is at x=25.0 m
    d = get_planned_stop_distance(vx, px)
    assert d is not None
    self.assertAlmostEqual(d, 25.0, places=3)

    self.assertIsNone(get_planned_stop_distance([10.0, 9.0, 8.0], [0.0, 10.0, 20.0]))
    self.assertEqual(get_planned_stop_distance([0.2, 0.0], [0.0, 1.0]), 0.0)

  def test_extract_lead_distances_combines_model_and_radar(self):
    model = SimpleNamespace(
      leadsV3=[
        SimpleNamespace(prob=0.8, x=[28.0]),
        SimpleNamespace(prob=0.2, x=[15.0]),  # below prob threshold
      ],
    )
    radar = SimpleNamespace(
      leadOne=SimpleNamespace(present=True, dRel=20.0),
      leadTwo=SimpleNamespace(present=False, dRel=5.0),
    )
    dists = extract_lead_distances(model, radar)
    self.assertEqual(len(dists), 2)
    self.assertAlmostEqual(dists[0], 28.0, places=2)
    self.assertAlmostEqual(dists[1], 21.52, places=2)  # 20.0 + RADAR_TO_CAMERA

  def test_appears_and_chimes_once_with_cooldown_at_20hz_and_60hz(self):
    for hz in (20, 60):
      det = ModelStopDetector(chime_cooldown_s=CHIME_COOLDOWN_S)
      vx, px = _trajectory_stopping_at(35.0, v0=12.0)
      dt = 1.0 / hz
      chimes = 0
      became_visible_at = None

      for step in range(int(1.2 * hz)):
        t = step * dt
        model_updated = (step % max(1, hz // 20)) == 0
        st = det.update(vx=vx, px=px, model_updated=model_updated, v_ego=12.0, lead_distances=[], now=t)
        if st.visible and became_visible_at is None:
          became_visible_at = t
        if st.should_chime:
          chimes += 1

      assert became_visible_at is not None, f"never became visible at {hz} Hz"
      # Consistent ~0.25-0.35s hysteresis activation regardless of 20 Hz vs 60 Hz
      self.assertGreater(became_visible_at, 0.15)
      self.assertLess(became_visible_at, 0.50)
      self.assertEqual(chimes, 1)

  def test_suppressed_behind_lead_and_when_creeping_below_min_arm_speed(self):
    det = ModelStopDetector()
    vx, px = _trajectory_stopping_at(30.0, v0=10.0)

    # Lead vehicle at 35m (within 30 + 1.52 + 15m margin) suppresses banner & chime
    for step in range(25):
      st = det.update(vx=vx, px=px, model_updated=True, v_ego=10.0, lead_distances=[35.0], now=step * 0.05)
      self.assertFalse(st.visible)
      self.assertFalse(st.should_chime)

    # Slow parking-lot creep (v_ego=1.5 < MIN_ARM_SPEED_MS=2.5) does not arm
    det.reset()
    for step in range(25):
      st = det.update(vx=vx, px=px, model_updated=True, v_ego=1.5, lead_distances=[], now=10.0 + step * 0.05)
      self.assertFalse(st.visible)
      self.assertFalse(st.should_chime)

  def test_stays_visible_while_slowing_to_stop_and_respects_chime_cooldown(self):
    det = ModelStopDetector(chime_cooldown_s=6.0)
    vx_stop, px_stop = _trajectory_stopping_at(30.0, v0=10.0)
    vx_go, px_go = _trajectory_cruising(10.0)

    # Trigger initially at t ~ 0.3s
    chimes = []
    t = 0.0
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
      if st.should_chime:
        chimes.append(t)
    self.assertEqual(len(chimes), 1)
    self.assertTrue(det.visible)

    # Remains visible even after decelerating below MIN_ARM_SPEED_MS (e.g. 1.0 m/s)
    t += 0.05
    st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=1.0, lead_distances=[], now=t)
    self.assertTrue(st.visible)
    self.assertFalse(st.should_chime)

    # Clear stop via cruising frames
    for _ in range(30):
      t += 0.05
      st = det.update(vx=vx_go, px=px_go, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
    self.assertFalse(st.visible)

    # Re-triggering within 6s cooldown shows banner but does NOT re-chime
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
      if st.should_chime:
        chimes.append(t)
    self.assertTrue(det.visible)
    self.assertEqual(len(chimes), 1)

    # Clear again and re-trigger after cooldown expires -> chimes again
    for _ in range(30):
      t += 0.05
      det.update(vx=vx_go, px=px_go, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
    t += 6.5
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
      if st.should_chime:
        chimes.append(t)
    self.assertEqual(len(chimes), 2)

  def test_stop_prediction_alert_toggle_defaults_true_and_persists(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = Path(tmpdir) / "nested" / "StopPredictionAlert"
      # Defaults to enabled when file does not exist
      self.assertTrue(is_stop_prediction_alert_enabled(cfg))

      set_stop_prediction_alert_enabled(False, cfg)
      self.assertFalse(is_stop_prediction_alert_enabled(cfg))
      self.assertEqual(cfg.read_text(encoding="utf-8"), "0")

      set_stop_prediction_alert_enabled(True, cfg)
      self.assertTrue(is_stop_prediction_alert_enabled(cfg))
      self.assertEqual(cfg.read_text(encoding="utf-8"), "1")

  def test_octagon_fan_winding_order(self):
    # Pure math check without importing raylib_nb
    pts = [(0.0, 0.0)]
    for k in range(9):
      theta = -math.pi / 8.0 - k * (math.pi / 4.0)
      pts.append((10.0 * math.cos(theta), 10.0 * math.sin(theta)))
    cx, cy = pts[0]
    for i in range(1, 9):
      x1, y1 = pts[i][0] - cx, pts[i][1] - cy
      x2, y2 = pts[i + 1][0] - cx, pts[i + 1][1] - cy
      cross = x1 * y2 - y1 * x2
      self.assertLess(cross, 0.0)


if __name__ == "__main__":
  unittest.main()
