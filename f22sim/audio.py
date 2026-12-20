"""Engine audio: idle/military crossfade, afterburner overlay, and a one-shot sonic boom.

Nothing here feeds back into the flight model. Loops follow ``throttle_pos`` and the
afterburner input. Missing files or a failed audio start log a warning and leave the
sim running silently.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, Optional

log = logging.getLogger("f22sim.audio")

SOUND_DIR = Path(__file__).resolve().parent.parent / "assets" / "sounds"

IDLE_FILE = "idle_loop.wav"
MILITARY_FILE = "military_loop.wav"
AFTERBURNER_FILE = "afterburner_loop.wav"
BOOM_FILE = "sonic_boom.wav"

IDLE_VOLUME = 0.52
MILITARY_VOLUME = 0.68
AFTERBURNER_VOLUME = 0.82
BOOM_VOLUME = 2.4
BOOM_DUCK = 0.10
BOOM_DUCK_S = 2.4
BOOM_FADE_S = 2.0

VOLUME_TAU_S = 0.14
PITCH_TAU_S = 0.18
STOP_VOLUME = 0.012

MACH_BOOM = 1.0
MACH_BOOM_RESET = 0.98


def _panda_audio_path(path: Path) -> str:
    """Panda3D audio expects a Unix-style filename, even on Windows."""
    try:
        from panda3d.core import Filename
        return Filename.from_os_specific(str(path)).get_fullpath()
    except Exception:  # noqa: BLE001
        return path.as_posix()


def audio_library_disabled() -> bool:
    """True when Panda3D audio is turned off (tests and offscreen runs)."""
    try:
        from panda3d.core import ConfigVariableString
        name = ConfigVariableString("audio-library-name", "").getValue().strip().lower()
    except Exception:  # noqa: BLE001 - missing Panda config must not kill the sim
        return False
    return name in {"null", "none"}


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _slew(current: float, target: float, dt: float, tau: float) -> float:
    if dt <= 0.0 or tau <= 1e-6:
        return target
    alpha = 1.0 - math.exp(-dt / tau)
    return current + (target - current) * alpha


def mix_targets(throttle_pos: float, afterburner: bool, *, silenced: bool = False) -> dict[str, float]:
    """Target volumes and play rates for the current thrust setting.

    ``throttle_pos`` is idle at 0 and full military power at 1. Afterburner is an
    overlay; it does not replace the dry-thrust mix.
    """
    if silenced:
        return {
            "idle_volume": 0.0,
            "military_volume": 0.0,
            "afterburner_volume": 0.0,
            "idle_rate": 1.0,
            "military_rate": 1.0,
            "afterburner_rate": 1.0,
        }
    t = _clamp(float(throttle_pos), 0.0, 1.0)
    fade = _smoothstep(t)
    # Crossfade idle -> military, and raise both pitch and loudness with thrust.
    idle_volume = IDLE_VOLUME * (1.0 - fade) * (0.88 + 0.12 * (1.0 - t))
    military_volume = MILITARY_VOLUME * fade * (0.72 + 0.28 * t)
    return {
        "idle_volume": idle_volume,
        "military_volume": military_volume,
        "afterburner_volume": AFTERBURNER_VOLUME if afterburner else 0.0,
        "idle_rate": 0.96 + 0.08 * t,
        "military_rate": 0.90 + 0.22 * t,
        "afterburner_rate": 1.0 + 0.04 * t,
    }


class SonicBoomTrigger:
    """Play once when Mach crosses 1.0 from below; re-arm only after Mach < 0.98."""

    def __init__(self) -> None:
        self.armed = True
        self.prev_mach = 0.0

    def reset(self, mach: float = 0.0) -> None:
        self.prev_mach = float(mach)
        self.armed = float(mach) < MACH_BOOM_RESET

    def update(self, mach: float) -> bool:
        mach = float(mach)
        fired = self.armed and self.prev_mach < MACH_BOOM <= mach
        if fired:
            self.armed = False
        elif mach < MACH_BOOM_RESET:
            self.armed = True
        self.prev_mach = mach
        return fired


class EngineAudio:
    """Looping engine layers plus a one-shot sonic boom."""

    def __init__(
        self,
        loader: Any,
        sound_dir: str | Path | None = None,
        *,
        enabled: Optional[bool] = None,
        load_sfx: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.sound_dir = Path(sound_dir) if sound_dir is not None else SOUND_DIR
        self.enabled = (not audio_library_disabled()) if enabled is None else bool(enabled)
        self._load_sfx = load_sfx
        self._loader = loader
        self.idle = None
        self.military = None
        self.afterburner = None
        self.boom = None
        self.boom_trigger = SonicBoomTrigger()
        self._idle_vol = 0.0
        self._mil_vol = 0.0
        self._ab_vol = 0.0
        self._idle_rate = 1.0
        self._mil_rate = 1.0
        self._ab_rate = 1.0
        self._loops_playing = False
        self._boom_duck_left = 0.0
        self.last_mix = mix_targets(0.0, False, silenced=True)
        self.boom_play_count = 0
        if not self.enabled:
            log.info("Engine audio disabled")
            return
        try:
            self.idle = self._load_loop(IDLE_FILE)
            self.military = self._load_loop(MILITARY_FILE)
            self.afterburner = self._load_loop(AFTERBURNER_FILE)
            self.boom = self._load_oneshot(BOOM_FILE)
        except Exception:  # noqa: BLE001 - audio must never take the sim down
            log.exception("Engine audio failed to start; continuing without sound")
            self.enabled = False
            self.stop()
            return
        if self.idle is None and self.military is None and self.afterburner is None and self.boom is None:
            log.warning("No engine sound files could be loaded from %s; sim continues without sound", self.sound_dir)
            self.enabled = False

    def _resolve(self, name: str) -> Path:
        return self.sound_dir / name

    def _load(self, name: str) -> Any:
        path = self._resolve(name)
        if not path.is_file():
            log.warning("Sound file missing: %s", path)
            return None
        loader = self._load_sfx if self._load_sfx is not None else getattr(self._loader, "loadSfx", None)
        if loader is None:
            log.warning("Audio loader unavailable; cannot load %s", path)
            return None
        try:
            sound = loader(_panda_audio_path(path) if self._load_sfx is None else str(path))
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to load sound %s (%s: %s)", path, type(exc).__name__, exc)
            return None
        if sound is None:
            log.warning("Audio loader returned no sound for %s", path)
            return None
        length = getattr(sound, "length", None)
        if callable(length):
            try:
                if float(length()) <= 0.0:
                    log.warning("Sound file failed to open: %s", path)
                    return None
            except Exception:  # noqa: BLE001
                log.warning("Sound file failed to open: %s", path)
                return None
        return sound

    def _load_loop(self, name: str) -> Any:
        sound = self._load(name)
        if sound is None:
            return None
        sound.setLoop(True)
        sound.setVolume(0.0)
        return sound

    def _load_oneshot(self, name: str) -> Any:
        sound = self._load(name)
        if sound is None:
            return None
        sound.setLoop(False)
        sound.setVolume(BOOM_VOLUME)
        return sound

    def snapshot(self) -> dict[str, float | bool | int]:
        """Current playback levels, for tests and verification."""
        return {
            "enabled": self.enabled,
            "idle_volume": self._idle_vol,
            "military_volume": self._mil_vol,
            "afterburner_volume": self._ab_vol,
            "idle_rate": self._idle_rate,
            "military_rate": self._mil_rate,
            "afterburner_rate": self._ab_rate,
            "loops_playing": self._loops_playing,
            "idle_playing": _is_playing(self.idle),
            "military_playing": _is_playing(self.military),
            "afterburner_playing": _is_playing(self.afterburner),
            "boom_playing": _is_playing(self.boom),
            "boom_play_count": self.boom_play_count,
            "boom_armed": self.boom_trigger.armed,
            "boom_duck": self._duck_gain(),
        }

    def update(
        self,
        dt: float,
        throttle_pos: float,
        mach: float,
        afterburner: bool,
        *,
        paused: bool = False,
        crashed: bool = False,
        muted: bool = False,
    ) -> None:
        if not self.enabled:
            return
        silenced = bool(paused or crashed or muted)
        targets = mix_targets(throttle_pos, afterburner and not silenced, silenced=silenced)
        self.last_mix = targets
        dt = max(0.0, float(dt))
        self._idle_vol = _slew(self._idle_vol, targets["idle_volume"], dt, VOLUME_TAU_S)
        self._mil_vol = _slew(self._mil_vol, targets["military_volume"], dt, VOLUME_TAU_S)
        self._ab_vol = _slew(self._ab_vol, targets["afterburner_volume"], dt, VOLUME_TAU_S)
        self._idle_rate = _slew(self._idle_rate, targets["idle_rate"], dt, PITCH_TAU_S)
        self._mil_rate = _slew(self._mil_rate, targets["military_rate"], dt, PITCH_TAU_S)
        self._ab_rate = _slew(self._ab_rate, targets["afterburner_rate"], dt, PITCH_TAU_S)

        if muted and not paused and not crashed:
            self.stop_loops()
            if self.boom is not None and _is_playing(self.boom):
                self.boom.stop()
            # Keep the Mach trigger alive while muted so the visual boom still fires.
            if self.boom_trigger.update(mach):
                self._play_boom(play_sound=False)
            return

        if silenced:
            self._boom_duck_left = 0.0
            self._apply_loops()
            if self._idle_vol <= STOP_VOLUME and self._mil_vol <= STOP_VOLUME and self._ab_vol <= STOP_VOLUME:
                self.stop_loops()
            if self.boom is not None and _is_playing(self.boom):
                self.boom.stop()
            return

        self._ensure_loops()
        if self.boom_trigger.update(mach):
            self._play_boom()
        self._fade_boom()
        if self._boom_duck_left > 0.0:
            self._boom_duck_left = max(0.0, self._boom_duck_left - dt)
        self._apply_loops()

    def reset(self, throttle_pos: float = 0.0, mach: float = 0.0) -> None:
        """Stop loops, then start again from the current throttle on the next update."""
        self.stop_loops()
        if self.boom is not None:
            self.boom.stop()
        self._idle_vol = 0.0
        self._mil_vol = 0.0
        self._ab_vol = 0.0
        targets = mix_targets(throttle_pos, False)
        self._idle_rate = targets["idle_rate"]
        self._mil_rate = targets["military_rate"]
        self._ab_rate = targets["afterburner_rate"]
        self.boom_trigger.reset(mach)
        self._boom_duck_left = 0.0
        self.last_mix = mix_targets(throttle_pos, False, silenced=True)

    def stop_loops(self) -> None:
        for sound in (self.idle, self.military, self.afterburner):
            if sound is not None:
                sound.stop()
                sound.setVolume(0.0)
        self._loops_playing = False
        self._idle_vol = 0.0
        self._mil_vol = 0.0
        self._ab_vol = 0.0
        self._boom_duck_left = 0.0

    def stop(self) -> None:
        self.stop_loops()
        if self.boom is not None:
            self.boom.stop()

    def _ensure_loops(self) -> None:
        if self._loops_playing:
            return
        for sound in (self.idle, self.military, self.afterburner):
            if sound is not None:
                sound.play()
        self._loops_playing = True

    def _duck_gain(self) -> float:
        return BOOM_DUCK if self._boom_duck_left > 0.0 else 1.0

    def _apply_loops(self) -> None:
        gain = self._duck_gain()
        _set_voice(self.idle, self._idle_vol * gain, self._idle_rate)
        _set_voice(self.military, self._mil_vol * gain, self._mil_rate)
        _set_voice(self.afterburner, self._ab_vol * gain, self._ab_rate)

    def _play_boom(self, *, play_sound: bool = True) -> None:
        self.boom_play_count += 1
        log.info("Sonic boom")
        if not play_sound:
            return
        if self.boom is None:
            log.warning("Sonic boom triggered, but the boom sound is not loaded")
            return
        self._boom_duck_left = BOOM_DUCK_S
        self.boom.stop()
        self.boom.setVolume(BOOM_VOLUME)
        self.boom.play()

    def _fade_boom(self) -> None:
        """Ease the boom out over its last seconds so it does not cut off."""
        if self.boom is None or not _is_playing(self.boom):
            return
        length_fn = getattr(self.boom, "length", None)
        time_fn = getattr(self.boom, "getTime", None)
        if not callable(length_fn) or not callable(time_fn):
            return
        try:
            length = float(length_fn())
            played = float(time_fn())
        except Exception:  # noqa: BLE001
            return
        remain = length - played
        if remain >= BOOM_FADE_S or length <= 0.0:
            self.boom.setVolume(BOOM_VOLUME)
            return
        self.boom.setVolume(BOOM_VOLUME * max(0.0, remain / BOOM_FADE_S))


def _is_playing(sound: Any) -> bool:
    if sound is None:
        return False
    status = getattr(sound, "status", None)
    if status is None:
        return False
    try:
        # Panda3D: PLAYING == 2
        return int(status()) == 2
    except Exception:  # noqa: BLE001
        return False


def _set_voice(sound: Any, volume: float, rate: float) -> None:
    if sound is None:
        return
    sound.setVolume(max(0.0, float(volume)))
    sound.setPlayRate(max(0.5, float(rate)))
