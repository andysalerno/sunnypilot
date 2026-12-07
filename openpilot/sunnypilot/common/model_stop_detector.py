"""
Read-only detector for E2E driving-model planned stops (e.g. red lights, stop signs).

Kept in a neutral, UI-free stdlib-only module so both `soundd` (the safety-alert
audio daemon) and the onroad HUD can share it without pulling UI/raylib imports
into `soundd`.

Inspects `modelV2` trajectory velocity/position alongside lead detections from
`radarState` and `modelV2.leadsV3` to determine when the neural driving model
plans a non-lead stop ahead. Works identically regardless of whether openpilot
longitudinal control is enabled or disabled (manual, stock ACC, or alpha long)
and never touches any control-path code.

Note: The neural driving model does not output explicit "stop sign" or "red
light" labels—it outputs a planned trajectory. This heuristic signals only that
the model plans to stop ahead with no lead vehicle; it may appear late at
highway speed (e.g. 50 m at 20 m/s requires ~4 m/s^2 braking) or not at all.
"""
from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path

STOP_SPEED_MS = 1.0                   # m/s planned velocity threshold considered a stop
STOP_APPEAR_DISTANCE_M = (8.0, 50.0)  # m ahead to initially surface a planned stop
STOP_LEAD_MARGIN_M = 15.0             # m buffer (camera frame) so stopping behind a lead doesn't trigger
RADAR_TO_CAMERA_M = 1.52              # front-bumper radar to camera frame offset
MIN_ARM_SPEED_MS = 2.5                # m/s (~5.6 mph) minimum ego speed to initially trigger
CHIME_COOLDOWN_S = 6.0                # s minimum interval between stop chimes

_PLANNING_TAU_S = 0.3
_BEHIND_LEAD_TAU_S = 0.3
_MIN_DT_S = 0.005
_MAX_DT_S = 0.25


def stop_prediction_alert_path() -> Path:
  """Persistent file path for the Stop Prediction Alert toggle.

  Stored outside `libparams_c.so` so prebuilt `staging`/`ioniqpilot` branches
  require zero C++ / `params_keys.h` rebuilds.
  """
  try:
    from openpilot.common.hardware import PC
    from openpilot.common.hardware.hw import Paths
    if PC:
      return Path(Paths.comma_home()) / "StopPredictionAlert"
  except Exception:
    pass
  if os.path.exists("/data"):
    return Path("/data/community/StopPredictionAlert")
  return Path.home() / ".comma" / "StopPredictionAlert"


def is_stop_prediction_alert_enabled(path: Path | None = None) -> bool:
  """Return whether Stop Prediction Alert is enabled (defaults to True).

  Hardened against corrupted/non-UTF-8 files and filesystem errors so reading
  from UI startup or `soundd` can never crash either process.
  """
  cfg_path = path or stop_prediction_alert_path()
  try:
    return cfg_path.read_bytes().strip() != b"0"
  except Exception:
    return True


def set_stop_prediction_alert_enabled(enabled: bool, path: Path | None = None) -> bool:
  """Persist the Stop Prediction Alert toggle atomically without raising into UI callbacks."""
  cfg_path = path or stop_prediction_alert_path()
  tmp_path = cfg_path.with_name(f".{cfg_path.name}.tmp.{os.getpid()}")
  try:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_bytes(b"1" if enabled else b"0")
    os.replace(tmp_path, cfg_path)
    return True
  except Exception:
    try:
      tmp_path.unlink(missing_ok=True)
    except Exception:
      pass
    return False


def build_octagon_fan_points(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
  """Return triangle-fan vertices for a flat-top octagon with Raylib 2D CCW winding.

  In screen coordinates (+x right, +y down), Raylib 2D triangle fans require
  negative 2D cross products (decreasing angle) to avoid backface culling.
  """
  pts: list[tuple[float, float]] = [(cx, cy)]
  for k in range(9):
    theta = -math.pi / 8.0 - k * (math.pi / 4.0)
    pts.append((cx + radius * math.cos(theta), cy + radius * math.sin(theta)))
  return pts


def _hysteresis(x: float, state: bool, on: float, off: float) -> bool:
  return x > on or (state and x > off)


def _ema_update(prev: float, value: float, dt: float, tau: float) -> float:
  alpha = dt / (tau + dt)
  return prev + alpha * (value - prev)


def get_planned_stop_distance(vx: Sequence[float], px: Sequence[float],
                              stop_speed: float = STOP_SPEED_MS) -> float | None:
  """Return interpolated forward distance (m, camera frame) where planned velocity drops below stop_speed."""
  n = min(len(vx), len(px))
  if n == 0:
    return None

  for i in range(n):
    v = float(vx[i])
    x = float(px[i])
    if not (math.isfinite(v) and math.isfinite(x)):
      return None
    if v < stop_speed:
      if i == 0:
        return 0.0
      v_prev = float(vx[i - 1])
      x_prev = float(px[i - 1])
      if v_prev == v:
        return max(0.0, x)
      frac = (stop_speed - v) / (v_prev - v)
      return max(0.0, x + frac * (x_prev - x))
  return None


def extract_lead_distances(model_v2, radar_state=None) -> list[float]:
  """Collect camera-frame lead distances (m) from both modelV2.leadsV3 and live radarState."""
  distances: list[float] = []
  if model_v2 is not None:
    leads_v3 = getattr(model_v2, "leadsV3", None)
    if leads_v3 is not None:
      for lead in list(leads_v3)[:2]:
        if lead.prob > 0.5 and len(lead.x) > 0:
          x0 = float(lead.x[0])
          if math.isfinite(x0):
            distances.append(x0)

  if radar_state is not None:
    for lead in (radar_state.leadOne, radar_state.leadTwo):
      if lead is not None and lead.present:
        d = float(lead.dRel) + RADAR_TO_CAMERA_M
        if math.isfinite(d):
          distances.append(d)

  return distances


@dataclass(frozen=True)
class ModelStopState:
  visible: bool
  distance_m: float
  should_chime: bool


class ModelStopDetector:
  """Frame-rate-independent detector for non-lead planned stops in `modelV2`.

  Uses elapsed-time EMA filtering (`dt`) so 60 Hz (`mici` UI), 20 Hz (`tizi` UI),
  and 20 Hz (`soundd`) callers experience consistent hysteresis timing.
  """

  def __init__(self, chime_cooldown_s: float = CHIME_COOLDOWN_S):
    self._chime_cooldown_s = chime_cooldown_s
    self._last_ts: float | None = None
    self._last_chime_ts: float = -1e9
    self.reset()

  def reset(self) -> None:
    self.distance_m: float = 0.0
    self.planned_d: float | None = None
    self.visible: bool = False
    self._planning: bool = False
    self._planning_x: float = 0.0
    self._behind_lead: bool = False
    self._behind_lead_x: float = 0.0
    self._last_ts = None

  def update(
    self,
    *,
    vx: Sequence[float],
    px: Sequence[float],
    model_updated: bool,
    v_ego: float,
    lead_distances: Sequence[float],
    now: float,
    can_chime: bool = True,
  ) -> ModelStopState:
    if self._last_ts is None or now < self._last_ts:
      dt = 0.05
    else:
      dt = min(max(now - self._last_ts, _MIN_DT_S), _MAX_DT_S)
    self._last_ts = now

    v_ego = max(0.0, float(v_ego)) if math.isfinite(v_ego) else 0.0
    self.distance_m = max(self.distance_m - v_ego * dt, 0.0)

    if model_updated:
      self.planned_d = get_planned_stop_distance(vx, px)
      if self.planned_d is not None:
        if self.visible:
          self.distance_m = self.distance_m + 0.3 * (self.planned_d - self.distance_m)
        else:
          self.distance_m = self.planned_d

    self._planning_x = _ema_update(self._planning_x, 1.0 if self.planned_d is not None else 0.0, dt, _PLANNING_TAU_S)
    self._planning = _hysteresis(self._planning_x, self._planning, 0.6, 0.2)

    # Both lead_distances and self.distance_m are already in camera frame.
    behind_lead = any(d < self.distance_m + STOP_LEAD_MARGIN_M for d in lead_distances)
    self._behind_lead_x = _ema_update(self._behind_lead_x, 1.0 if behind_lead else 0.0, dt, _BEHIND_LEAD_TAU_S)
    self._behind_lead = _hysteresis(self._behind_lead_x, self._behind_lead, 0.6, 0.1)

    was_visible = self.visible
    appear = (
      STOP_APPEAR_DISTANCE_M[0] < self.distance_m < STOP_APPEAR_DISTANCE_M[1]
      and v_ego >= MIN_ARM_SPEED_MS
    )
    self.visible = self._planning and not self._behind_lead and (was_visible or appear)

    should_chime = False
    # Only consume the cooldown when playback is actually permitted (`can_chime`).
    if can_chime and self.visible and not was_visible and (now - self._last_chime_ts) >= self._chime_cooldown_s:
      self._last_chime_ts = now
      should_chime = True

    return ModelStopState(visible=self.visible, distance_m=self.distance_m, should_chime=should_chime)
