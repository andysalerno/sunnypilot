"""
Unit tests for soundd's model planned-stop chime integration:
- QuietMode does not latch current_alert or play a stale chime on disable.
- Silent safety alerts (e.g. full-screen BRAKE! with alertSound=none) gate and
  immediately cancel an in-progress MODEL_STOP_CHIME.
- Distinct MODEL_STOP_CHIME key does not collide with AudibleAlertSP.promptSingleLow.
- Stale radarState (alive=False, valid=True) does not suppress the chime.
"""
import importlib
import sys
import types
from types import SimpleNamespace
import unittest


def _load_soundd_with_mocks():
  saved = {}
  mocks = {}

  if "numpy" not in sys.modules:
    fake_np = types.ModuleType("numpy")
    fake_np.ndarray = object
    fake_np.float32 = float
    fake_np.zeros = lambda n, dtype=float: [0.0] * n
    mocks["numpy"] = fake_np

  AudibleAlert = SimpleNamespace(
    none=0, engage=1, disengage=2, refuse=3, prompt=4, promptRepeat=5,
    promptDistracted=6, preAlert=7, warningSoft=8, warningImmediateSystem=9,
    warningImmediateUser=10,
  )
  AudibleAlertSP = SimpleNamespace(promptSingleLow=100, promptSingleHigh=101)
  AlertSize = SimpleNamespace(none=0, small=1, mid=2, full=3)

  fake_cereal = types.ModuleType("openpilot.cereal")
  fake_cereal.log = SimpleNamespace(SelfdriveState=SimpleNamespace(AudibleAlert=AudibleAlert, AlertSize=AlertSize))
  fake_cereal.custom = SimpleNamespace(SelfdriveStateSP=SimpleNamespace(AudibleAlert=AudibleAlertSP))
  fake_cereal.messaging = SimpleNamespace(SubMaster=lambda *a, **kw: None)
  mocks["openpilot.cereal"] = fake_cereal
  mocks["openpilot.common.basedir"] = SimpleNamespace(BASEDIR="/tmp")
  mocks["openpilot.common.filter_simple"] = SimpleNamespace(FirstOrderFilter=lambda *a, **kw: SimpleNamespace(x=0.0))
  mocks["openpilot.common.realtime"] = SimpleNamespace(Ratekeeper=object)
  mocks["openpilot.common.utils"] = SimpleNamespace(retry=lambda **kw: (lambda fn: fn))
  mocks["openpilot.common.swaglog"] = SimpleNamespace(
    cloudlog=SimpleNamespace(exception=lambda *a: None, info=lambda *a: None, warning=lambda *a: None),
  )
  mocks["openpilot.system"] = SimpleNamespace(micd=SimpleNamespace(SAMPLE_RATE=48000, FFT_SAMPLES=1024))
  mocks["openpilot.common.hardware"] = SimpleNamespace(HARDWARE=SimpleNamespace(get_device_type=lambda: "mici"))

  class FakeQuietMode:
    def __init__(self):
      self.enabled = False

    def should_play_sound(self, current_alert: int) -> bool:
      if not self.enabled:
        return bool(current_alert != AudibleAlert.none)
      return current_alert in (
        AudibleAlert.warningSoft, AudibleAlert.warningImmediateSystem,
        AudibleAlert.warningImmediateUser, AudibleAlert.promptDistracted,
        AudibleAlert.promptRepeat,
      )

  mocks["openpilot.sunnypilot.selfdrive.ui.quiet_mode"] = SimpleNamespace(QuietMode=FakeQuietMode)

  for name, mod in mocks.items():
    saved[name] = sys.modules.get(name)
    sys.modules[name] = mod

  saved["openpilot.selfdrive.ui.soundd"] = sys.modules.pop("openpilot.selfdrive.ui.soundd", None)
  soundd_mod = importlib.import_module("openpilot.selfdrive.ui.soundd")
  return soundd_mod, AudibleAlert, AudibleAlertSP, AlertSize, saved


def _restore_modules(saved: dict):
  for name, orig in saved.items():
    if orig is None:
      sys.modules.pop(name, None)
    else:
      sys.modules[name] = orig


class _FakeSM(dict):
  def __init__(self, data, *, alive=None, valid=None, updated=None):
    super().__init__(data)
    self.alive = alive or {k: True for k in data}
    self.valid = valid or {k: True for k in data}
    self.updated = updated or {k: True for k in data}


class TestSounddModelStopChime(unittest.TestCase):
  def setUp(self):
    self.soundd, self.AudibleAlert, self.AudibleAlertSP, self.AlertSize, self._saved = _load_soundd_with_mocks()
    self._orig_mono = self.soundd.time.monotonic
    self._orig_enabled = self.soundd.is_stop_prediction_alert_enabled
    self.soundd.is_stop_prediction_alert_enabled = lambda: True

  def tearDown(self):
    self.soundd.time.monotonic = self._orig_mono
    self.soundd.is_stop_prediction_alert_enabled = self._orig_enabled
    _restore_modules(self._saved)

  def _make_soundd(self, quiet_mode: bool = False):
    s = self.soundd.Soundd.__new__(self.soundd.Soundd)
    s.enabled = quiet_mode
    s.loaded_sounds = {
      self.soundd.MODEL_STOP_CHIME: [0.05] * 4800,
      self.AudibleAlertSP.promptSingleLow: [0.1] * 4800,
      self.AudibleAlert.warningSoft: [0.2] * 4800,
    }
    s.current_alert = self.AudibleAlert.none
    s.current_sound_frame = 0
    s.pending_stop = False
    s._model_stop_detector = self.soundd.ModelStopDetector()
    s._model_stop_error_logged = False
    s._model_stop_enabled = True
    s._model_stop_cfg_ts = -1e9
    return s

  def _make_stopping_sm(self, *, alert_size=0, alert_sound=0, radar_alive=True, radar_lead_present=False, model_alive=True):
    px = [32.0 * i / 16.0 for i in range(33)]
    vx = [max(0.0, 12.0 * (1.0 - x / 32.0)) for x in px]
    return _FakeSM(
      {
        "selfdriveState": SimpleNamespace(
          alertSize=alert_size,
          alertSound=SimpleNamespace(raw=alert_sound),
        ),
        "modelV2": SimpleNamespace(velocity=SimpleNamespace(x=vx), position=SimpleNamespace(x=px), leadsV3=[]),
        "carState": SimpleNamespace(vEgo=12.0),
        "radarState": SimpleNamespace(
          leadOne=SimpleNamespace(present=radar_lead_present, dRel=15.0),
          leadTwo=SimpleNamespace(present=False, dRel=0.0),
        ),
      },
      alive={"selfdriveState": True, "modelV2": model_alive, "carState": True, "radarState": radar_alive},
      valid={"selfdriveState": True, "modelV2": True, "carState": True, "radarState": True},
      updated={"selfdriveState": True, "modelV2": True, "carState": True, "radarState": radar_alive},
    )

  def test_distinct_key_does_not_collide_with_sla_prompt_single_low(self):
    s = self._make_soundd()
    sm = self._make_stopping_sm()
    for step in range(25):
      self.soundd.time.monotonic = lambda t=step * 0.05: t
      s._update_model_stop_chime(sm)
      if s.current_alert == self.soundd.MODEL_STOP_CHIME:
        break
    self.assertEqual(s.current_alert, self.soundd.MODEL_STOP_CHIME)
    self.assertNotEqual(self.soundd.MODEL_STOP_CHIME, self.AudibleAlertSP.promptSingleLow)

    # Speed Limit Assist requesting promptSingleLow mid-chime replaces it cleanly
    s.current_sound_frame = 500
    s.update_alert(self.AudibleAlertSP.promptSingleLow)
    self.assertEqual(s.current_alert, self.AudibleAlertSP.promptSingleLow)
    self.assertEqual(s.current_sound_frame, 0)

  def test_quiet_mode_never_latches_current_alert(self):
    s = self._make_soundd(quiet_mode=True)
    sm = self._make_stopping_sm()
    for step in range(25):
      self.soundd.time.monotonic = lambda t=step * 0.05: t
      s._update_model_stop_chime(sm)
      self.assertEqual(s.current_alert, self.AudibleAlert.none)

    # Disabling QuietMode later must NOT play an obsolete chime
    s.enabled = False
    self.assertEqual(s.current_alert, self.AudibleAlert.none)

  def test_silent_safety_alert_gates_and_immediately_cancels_stop_chime(self):
    # 1. Silent full-screen BRAKE! alert (alertSize=full, alertSound=none) blocks triggering
    s = self._make_soundd()
    sm_silent_alert = self._make_stopping_sm(alert_size=self.AlertSize.full, alert_sound=self.AudibleAlert.none)
    for step in range(25):
      self.soundd.time.monotonic = lambda t=step * 0.05: t
      s._update_model_stop_chime(sm_silent_alert)
      self.assertEqual(s.current_alert, self.AudibleAlert.none)

    # 2. If MODEL_STOP_CHIME is mid-play when a silent safety alert arrives, cancel immediately
    s2 = self._make_soundd()
    sm_clear = self._make_stopping_sm()
    for step in range(25):
      self.soundd.time.monotonic = lambda t=step * 0.05: t
      s2._update_model_stop_chime(sm_clear)
      if s2.current_alert == self.soundd.MODEL_STOP_CHIME:
        break
    self.assertEqual(s2.current_alert, self.soundd.MODEL_STOP_CHIME)
    s2.current_sound_frame = 200

    self.soundd.time.monotonic = lambda: 5.0
    s2._update_model_stop_chime(sm_silent_alert)
    self.assertEqual(s2.current_alert, self.AudibleAlert.none)
    self.assertEqual(s2.current_sound_frame, 0)

  def test_stale_radar_state_ignored_and_stale_model_resets_detector(self):
    s = self._make_soundd()
    # Cached lead in dead radarState (alive=False, valid=True) must NOT suppress stop chime
    sm_dead_radar = self._make_stopping_sm(radar_alive=False, radar_lead_present=True)
    for step in range(25):
      self.soundd.time.monotonic = lambda t=step * 0.05: t
      s._update_model_stop_chime(sm_dead_radar)
      if s.current_alert == self.soundd.MODEL_STOP_CHIME:
        break
    self.assertEqual(s.current_alert, self.soundd.MODEL_STOP_CHIME)

    # Dead modelV2 resets detector
    sm_dead_model = self._make_stopping_sm(model_alive=False)
    self.soundd.time.monotonic = lambda: 2.0
    s._update_model_stop_chime(sm_dead_model)
    self.assertFalse(s._model_stop_detector.visible)


if __name__ == "__main__":
  unittest.main()
