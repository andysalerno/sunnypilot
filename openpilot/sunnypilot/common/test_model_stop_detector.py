import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from openpilot.sunnypilot.common import model_stop_detector as msd
from openpilot.sunnypilot.common.model_stop_detector import (
  CHIME_COOLDOWN_S,
  ModelStopDetector,
  build_octagon_fan_points,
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
  def test_module_top_level_imports_are_stdlib_only(self):
    """Guard against UI/raylib/heavy imports leaking into soundd via model_stop_detector."""
    src_path = Path(msd.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
      if isinstance(node, ast.Import):
        for alias in node.names:
          root = alias.name.split(".")[0]
          self.assertIn(root, sys.stdlib_module_names, f"Non-stdlib top-level import: {alias.name}")
      elif isinstance(node, ast.ImportFrom) and node.module:
        root = node.module.split(".")[0]
        self.assertIn(root, sys.stdlib_module_names, f"Non-stdlib top-level import: {node.module}")

  def test_get_planned_stop_distance_interpolation(self):
    vx = [10.0, 5.0, 2.0, 0.0, 0.0]
    px = [0.0, 10.0, 20.0, 30.0, 35.0]
    d = get_planned_stop_distance(vx, px)
    assert d is not None
    self.assertAlmostEqual(d, 25.0, places=3)

    self.assertIsNone(get_planned_stop_distance([10.0, 9.0, 8.0], [0.0, 10.0, 20.0]))
    self.assertEqual(get_planned_stop_distance([0.2, 0.0], [0.0, 1.0]), 0.0)

  def test_extract_lead_distances_combines_model_and_radar(self):
    model = SimpleNamespace(
      leadsV3=[
        SimpleNamespace(prob=0.8, x=[28.0]),
        SimpleNamespace(prob=0.2, x=[15.0]),
      ],
    )
    radar = SimpleNamespace(
      leadOne=SimpleNamespace(present=True, dRel=20.0),
      leadTwo=SimpleNamespace(present=False, dRel=5.0),
    )
    dists = extract_lead_distances(model, radar)
    self.assertEqual(len(dists), 2)
    self.assertAlmostEqual(dists[0], 28.0, places=2)
    self.assertAlmostEqual(dists[1], 21.52, places=2)

  def test_lead_suppression_uses_exact_15m_camera_frame_margin(self):
    # Linear deceleration from 10 m/s to 0 at 30 m crosses STOP_SPEED_MS=1.0 at x=27.0 m.
    vx, px = _trajectory_stopping_at(30.0, v0=10.0)
    self.assertAlmostEqual(get_planned_stop_distance(vx, px), 27.0, places=2)

    # Lead at 42.8 m (> 27.0 + 15.0 = 42.0 m, previously suppressed by double RADAR_TO_CAMERA_M = 43.52 m)
    det_far = ModelStopDetector()
    visible_far = False
    for step in range(20):
      st = det_far.update(vx=vx, px=px, model_updated=True, v_ego=10.0, lead_distances=[42.8], now=step * 0.05)
      visible_far |= st.visible
    self.assertTrue(visible_far)

    # Lead at 41.5 m (< 27.0 + 15.0 = 42.0 m) suppresses stop
    det_near = ModelStopDetector()
    for step in range(20):
      st = det_near.update(vx=vx, px=px, model_updated=True, v_ego=10.0, lead_distances=[41.5], now=step * 0.05)
      self.assertFalse(st.visible)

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
      self.assertGreater(became_visible_at, 0.15)
      self.assertLess(became_visible_at, 0.50)
      self.assertEqual(chimes, 1)

  def test_suppressed_when_creeping_below_min_arm_speed(self):
    det = ModelStopDetector()
    vx, px = _trajectory_stopping_at(30.0, v0=10.0)
    for step in range(25):
      st = det.update(vx=vx, px=px, model_updated=True, v_ego=1.5, lead_distances=[], now=10.0 + step * 0.05)
      self.assertFalse(st.visible)
      self.assertFalse(st.should_chime)

  def test_can_chime_false_preserves_cooldown_and_cooldown_enforced_when_played(self):
    det = ModelStopDetector(chime_cooldown_s=6.0)
    vx_stop, px_stop = _trajectory_stopping_at(30.0, v0=10.0)
    vx_go, px_go = _trajectory_cruising(10.0)

    # First rising edge suppressed via can_chime=False -> must NOT burn cooldown
    t = 0.0
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t, can_chime=False)
      self.assertFalse(st.should_chime)
    self.assertTrue(det.visible)

    # Clear stop
    for _ in range(30):
      t += 0.05
      det.update(vx=vx_go, px=px_go, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
    self.assertFalse(det.visible)

    # Next rising edge within 6s with can_chime=True SHOULD chime because cooldown wasn't consumed
    chimes = 0
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t, can_chime=True)
      chimes += int(st.should_chime)
    self.assertEqual(chimes, 1)

    # Clear and re-trigger within 6s -> blocked by cooldown
    for _ in range(30):
      t += 0.05
      det.update(vx=vx_go, px=px_go, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t, can_chime=True)
      chimes += int(st.should_chime)
    self.assertEqual(chimes, 1)

    # After cooldown expires -> chimes again
    for _ in range(30):
      t += 0.05
      det.update(vx=vx_go, px=px_go, model_updated=True, v_ego=10.0, lead_distances=[], now=t)
    t += 6.5
    for _ in range(15):
      t += 0.05
      st = det.update(vx=vx_stop, px=px_stop, model_updated=True, v_ego=10.0, lead_distances=[], now=t, can_chime=True)
      chimes += int(st.should_chime)
    self.assertEqual(chimes, 2)

  def test_toggle_defaults_true_persists_and_handles_corrupt_or_unwritable_paths(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = Path(tmpdir) / "nested" / "StopPredictionAlert"
      self.assertTrue(is_stop_prediction_alert_enabled(cfg))

      self.assertTrue(set_stop_prediction_alert_enabled(False, cfg))
      self.assertFalse(is_stop_prediction_alert_enabled(cfg))
      self.assertEqual(cfg.read_bytes(), b"0")

      self.assertTrue(set_stop_prediction_alert_enabled(True, cfg))
      self.assertTrue(is_stop_prediction_alert_enabled(cfg))

      # Corrupted non-UTF-8 bytes must not raise
      cfg.write_bytes(b"\xff\xfe\x00invalid")
      self.assertTrue(is_stop_prediction_alert_enabled(cfg))

      # Unwritable path (parent is a regular file -> NotADirectoryError) must not raise
      blocker = Path(tmpdir) / "file_not_dir"
      blocker.write_bytes(b"x")
      self.assertFalse(set_stop_prediction_alert_enabled(False, blocker / "StopPredictionAlert"))

  def test_build_octagon_fan_points_winding_order(self):
    pts = build_octagon_fan_points(100.0, 50.0, 30.0)
    self.assertEqual(len(pts), 10)
    cx, cy = pts[0]
    self.assertEqual((cx, cy), (100.0, 50.0))
    for i in range(1, 9):
      x1, y1 = pts[i][0] - cx, pts[i][1] - cy
      x2, y2 = pts[i + 1][0] - cx, pts[i + 1][1] - cy
      self.assertLess(x1 * y2 - y1 * x2, 0.0)
    # Closed loop
    self.assertAlmostEqual(pts[1][0], pts[9][0], places=6)
    self.assertAlmostEqual(pts[1][1], pts[9][1], places=6)


if __name__ == "__main__":
  unittest.main()
