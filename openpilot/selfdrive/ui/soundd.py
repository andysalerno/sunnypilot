import math
import numpy as np
import time
import wave


from openpilot.cereal import log, messaging, custom
from openpilot.common.basedir import BASEDIR
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import Ratekeeper
from openpilot.common.utils import retry
from openpilot.common.swaglog import cloudlog

from openpilot.system import micd
from openpilot.common.hardware import HARDWARE

from openpilot.sunnypilot.selfdrive.ui.quiet_mode import QuietMode
from openpilot.sunnypilot.common.model_stop_detector import (
  ModelStopDetector,
  extract_lead_distances,
  is_stop_prediction_alert_enabled,
)

SAMPLE_RATE = 48000
SAMPLE_BUFFER = 4096 # (approx 100ms)
MAX_VOLUME = 1.0
MIN_VOLUME = 0.1
ALERT_RAMP_TIME = 4 # seconds to ramp to max volume for immediate warnings
SELFDRIVE_STATE_TIMEOUT = 5 # 5 seconds
FILTER_DT = 1. / (micd.SAMPLE_RATE / micd.FFT_SAMPLES)

AMBIENT_DB = 26 # DB where MIN_VOLUME is applied
DB_SCALE = 30 # AMBIENT_DB + DB_SCALE is where MAX_VOLUME is applied

VOLUME_BASE = 20
if HARDWARE.get_device_type() == "tizi":
  AMBIENT_DB = 30
  VOLUME_BASE = 10

AudibleAlert = log.SelfdriveState.AudibleAlert
AudibleAlertSP = custom.SelfdriveStateSP.AudibleAlert
AlertSize = log.SelfdriveState.AlertSize

# soundd-private alert ID for model planned-stop chime (avoids capnp changes and
# keeps it distinct from Speed Limit Assist's AudibleAlertSP.promptSingleLow).
MODEL_STOP_CHIME = 1000


def _synthesize_model_stop_chime() -> np.ndarray:
  """Generate a distinct, genuinely soft ~240 ms two-harmonic bell ping (48 kHz mono)."""
  n = int(0.24 * SAMPLE_RATE)
  t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
  envelope = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / 0.08)
  tone = 0.7 * np.sin(2.0 * math.pi * 880.0 * t) + 0.3 * np.sin(2.0 * math.pi * 1320.0 * t)
  # Peak ~0.12 / RMS ~0.055 — genuinely quieter than engage.wav (~0.16) and warning.wav (~0.21).
  return (tone * envelope * 0.14).astype(np.float32)


sound_list_sp: dict[int, tuple[str, int | None, float]] = {
  # AudibleAlertSP, file name, play count (none for infinite)
  AudibleAlertSP.promptSingleLow: ("prompt_single_low.wav", 1, MAX_VOLUME),
  AudibleAlertSP.promptSingleHigh: ("prompt_single_high.wav", 1, MAX_VOLUME),
  MODEL_STOP_CHIME: ("", 1, MAX_VOLUME),
}

sound_list: dict[int, tuple[str, int | None, float]] = {
  # AudibleAlert, file name, play count (none for infinite)
  AudibleAlert.engage: ("engage.wav", 1, MAX_VOLUME),
  AudibleAlert.disengage: ("disengage.wav", 1, MAX_VOLUME),
  AudibleAlert.refuse: ("refuse.wav", 1, MAX_VOLUME),

  AudibleAlert.prompt: ("warning.wav", 1, MAX_VOLUME),
  AudibleAlert.promptRepeat: ("warning.wav", None, MAX_VOLUME),
  AudibleAlert.promptDistracted: ("dm_warning.wav", None, MAX_VOLUME),

  AudibleAlert.preAlert: ("pre_alert.wav", 1, MAX_VOLUME),

  AudibleAlert.warningSoft: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateSystem: ("critical.wav", None, MAX_VOLUME),
  AudibleAlert.warningImmediateUser: ("dm_critical.wav", None, MAX_VOLUME),

  **sound_list_sp,
}

# sunnypilot: immediate warnings ramp up in volume, without upstream's switch to a max sound
RAMP_ALERTS = (AudibleAlert.warningImmediateSystem, AudibleAlert.warningImmediateUser)


def check_selfdrive_timeout_alert(sm):
  ss_missing = time.monotonic() - sm.recv_time['selfdriveState']

  if ss_missing > SELFDRIVE_STATE_TIMEOUT:
    if (sm['selfdriveState'].enabled or sm['selfdriveStateSP'].mads.enabled) and (ss_missing - SELFDRIVE_STATE_TIMEOUT) < 10:
      return True

  return False


class Soundd(QuietMode):
  def __init__(self):
    super().__init__()

    self.load_sounds()

    self.current_alert = AudibleAlert.none
    self.current_volume = MIN_VOLUME
    self.current_sound_frame = 0

    self.ramp_start_volume = MIN_VOLUME
    self.ramp_start_time = 0.

    self.selfdrive_timeout_alert = False
    self.pending_stop = False

    self.spl_filter_weighted = FirstOrderFilter(0, 2.5, FILTER_DT, initialized=False)
    self._model_stop_detector = ModelStopDetector()
    self._model_stop_error_logged = False
    self._model_stop_enabled = True
    self._model_stop_cfg_ts = -1e9

  def load_sounds(self):
    self.loaded_sounds: dict[int, np.ndarray] = {}

    # Load all sounds
    for sound in sound_list:
      filename, play_count, volume = sound_list[sound]
      if sound == MODEL_STOP_CHIME and not filename:
        self.loaded_sounds[sound] = _synthesize_model_stop_chime()
        continue

      with wave.open(BASEDIR + "/openpilot/selfdrive/assets/sounds/" + filename, 'r') as wavefile:
        assert wavefile.getnchannels() == 1
        assert wavefile.getsampwidth() == 2
        assert wavefile.getframerate() == SAMPLE_RATE

        length = wavefile.getnframes()
        self.loaded_sounds[sound] = np.frombuffer(wavefile.readframes(length), dtype=np.int16).astype(np.float32) / (2**16/2)

  def get_sound_data(self, frames): # get "frames" worth of data from the current alert sound, looping when required

    ret = np.zeros(frames, dtype=np.float32)

    if self.should_play_sound(self.current_alert):
      num_loops = sound_list[self.current_alert][1]
      sound_data = self.loaded_sounds[self.current_alert]
      written_frames = 0

      current_sound_frame = self.current_sound_frame % len(sound_data)
      loops = self.current_sound_frame // len(sound_data)

      while written_frames < frames and (num_loops is None or loops < num_loops):
        available_frames = sound_data.shape[0] - current_sound_frame
        frames_to_write = min(available_frames, frames - written_frames)
        ret[written_frames:written_frames+frames_to_write] = sound_data[current_sound_frame:current_sound_frame+frames_to_write]
        written_frames += frames_to_write
        self.current_sound_frame += frames_to_write
        current_sound_frame = self.current_sound_frame % len(sound_data)
        loops = self.current_sound_frame // len(sound_data)
        if self.pending_stop and current_sound_frame == 0:
          self.current_alert = AudibleAlert.none
          self.pending_stop = False
          break

    return ret * self.current_volume

  def callback(self, data_out: np.ndarray, frames: int, time, status) -> None:
    if status:
      cloudlog.warning(f"soundd stream over/underflow: {status}")
    data_out[:frames, 0] = self.get_sound_data(frames)

  def update_alert(self, new_alert):
    current_alert_played_once = self.current_alert == AudibleAlert.none or self.current_sound_frame >= len(self.loaded_sounds[self.current_alert])
    # let looping sounds finish the current loop instead of cutting off mid tone
    if new_alert == AudibleAlert.none and self.current_alert != AudibleAlert.none and sound_list[self.current_alert][1] is None:
      if current_alert_played_once:
        self.pending_stop = True
      else:
        self.current_alert = AudibleAlert.none
        self.current_sound_frame = 0
      return
    self.pending_stop = False
    if self.current_alert != new_alert and (new_alert != AudibleAlert.none or current_alert_played_once):
      if new_alert in RAMP_ALERTS:
        self.ramp_start_volume = self.current_volume
        self.ramp_start_time = time.monotonic()
      self.current_alert = new_alert
      self.current_sound_frame = 0

  def get_audible_alert(self, sm):
    if sm.updated['selfdriveState']:
      new_alert = sm['selfdriveState'].alertSound.raw
      self.update_alert(new_alert)
    elif check_selfdrive_timeout_alert(sm):
      self.update_alert(AudibleAlert.warningImmediateSystem)
      self.selfdrive_timeout_alert = True
    elif self.selfdrive_timeout_alert:
      self.update_alert(AudibleAlert.none)
      self.selfdrive_timeout_alert = False

  def calculate_volume(self, weighted_db):
    volume = ((weighted_db - AMBIENT_DB) / DB_SCALE) * (MAX_VOLUME - MIN_VOLUME) + MIN_VOLUME
    return math.pow(VOLUME_BASE, (np.clip(volume, MIN_VOLUME, MAX_VOLUME) - 1))

  @retry(attempts=10, delay=3)
  def get_stream(self, sd):
    # reload sounddevice to reinitialize portaudio
    sd._terminate()
    sd._initialize()
    return sd.OutputStream(channels=1, samplerate=SAMPLE_RATE, callback=self.callback, blocksize=SAMPLE_BUFFER)

  def _update_model_stop_chime(self, sm) -> None:
    """Play a distinct soft chime when the driving model commits to a non-lead stop.

    Strictly lower priority than any selfdriveState alert (audible or silent):
    - Never queued when any alert is active or when QuietMode suppresses it
      (avoiding QuietMode latching `current_alert` and freezing ambient volume).
    - Immediately cancelled if a silent or audible safety alert activates mid-chime.
    """
    try:
      has_active_alert = sm.alive['selfdriveState'] and (
        sm['selfdriveState'].alertSize != AlertSize.none
        or sm['selfdriveState'].alertSound.raw != AudibleAlert.none
      )
      if has_active_alert and self.current_alert == MODEL_STOP_CHIME:
        self.current_alert = AudibleAlert.none
        self.current_sound_frame = 0
        self.pending_stop = False

      now = time.monotonic()
      if (now - self._model_stop_cfg_ts) >= 1.0:
        self._model_stop_cfg_ts = now
        self._model_stop_enabled = is_stop_prediction_alert_enabled()

      if (not self._model_stop_enabled
          or not sm.alive['modelV2'] or not sm.valid['modelV2']
          or not sm.alive['carState'] or not sm.valid['carState']):
        self._model_stop_detector.reset()
        return

      model = sm['modelV2']
      radar_state = sm['radarState'] if (sm.alive['radarState'] and sm.valid['radarState']) else None
      can_chime = (
        not has_active_alert
        and self.current_alert == AudibleAlert.none
        and self.should_play_sound(MODEL_STOP_CHIME)
      )
      state = self._model_stop_detector.update(
        vx=model.velocity.x,
        px=model.position.x,
        model_updated=sm.updated['modelV2'],
        v_ego=sm['carState'].vEgo,
        lead_distances=extract_lead_distances(model, radar_state),
        now=now,
        can_chime=can_chime,
      )
      if state.should_chime and can_chime:
        self.update_alert(MODEL_STOP_CHIME)
    except Exception:
      if not self._model_stop_error_logged:
        self._model_stop_error_logged = True
        cloudlog.exception("soundd model stop chime failed")

  def soundd_thread(self):
    # sounddevice must be imported after forking processes
    import sounddevice as sd
    micd.patch_sounddevice(sd)

    # Subscribes directly to modelV2/carState/radarState (1 extra reader/drive,
    # reset on publisher restart, well under msgq NUM_READERS=25) to avoid
    # adding a capnp IPC field and breaking prebuilt branch compatibility.
    sm = messaging.SubMaster(['selfdriveState', 'selfdriveStateSP', 'soundPressure', 'modelV2', 'carState', 'radarState'])

    with self.get_stream(sd) as stream:
      rk = Ratekeeper(20)

      cloudlog.info(f"soundd stream started: {stream.samplerate=} {stream.channels=} {stream.dtype=} {stream.device=}, {stream.blocksize=}")
      while True:
        sm.update(0)

        self.load_param()

        # freeze volume during alerts to avoid mic feedback increasing volume
        if sm.updated['soundPressure']:
          self.spl_filter_weighted.update(sm["soundPressure"].soundPressureWeightedDb)
          if self.current_alert == AudibleAlert.none:
            self.current_volume = self.calculate_volume(float(self.spl_filter_weighted.x))

        self.get_audible_alert(sm)
        self._update_model_stop_chime(sm)

        # Ramp up immediate warning sounds over 4s
        if self.current_alert in RAMP_ALERTS:
          elapsed = time.monotonic() - self.ramp_start_time
          ramp_vol = float(np.interp(elapsed, [0, ALERT_RAMP_TIME], [self.ramp_start_volume, MAX_VOLUME]))
          self.current_volume = max(self.current_volume, ramp_vol)

        rk.keep_time()

        assert stream.active


def main():
  s = Soundd()
  s.soundd_thread()


if __name__ == "__main__":
  main()
