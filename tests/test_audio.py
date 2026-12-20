"""Engine-audio mix, boom hysteresis, and pause/reset loop handling. Audio stays off."""
from __future__ import annotations

from pathlib import Path

from panda3d.core import loadPrcFileData

loadPrcFileData("", "audio-library-name null")

from f22sim.audio import (  # noqa: E402
    AFTERBURNER_VOLUME,
    EngineAudio,
    MACH_BOOM_RESET,
    SonicBoomTrigger,
    mix_targets,
)
from tests.conftest import ROOT


class FakeSound:
    PLAYING = 2
    READY = 1

    def __init__(self) -> None:
        self.loop = False
        self.volume = 0.0
        self.rate = 1.0
        self._status = self.READY

    def setLoop(self, value: bool) -> None:
        self.loop = bool(value)

    def setVolume(self, value: float) -> None:
        self.volume = float(value)

    def setPlayRate(self, value: float) -> None:
        self.rate = float(value)

    def play(self) -> None:
        self._status = self.PLAYING

    def stop(self) -> None:
        self._status = self.READY

    def status(self) -> int:
        return self._status

    def length(self) -> float:
        return 9.0

    def getTime(self) -> float:
        return getattr(self, "time", 0.0)


def _engine(tmp_path: Path | None = None) -> tuple[EngineAudio, dict[str, FakeSound]]:
    sounds = {
        "idle_loop.wav": FakeSound(),
        "military_loop.wav": FakeSound(),
        "afterburner_loop.wav": FakeSound(),
        "sonic_boom.wav": FakeSound(),
    }
    sound_dir = ROOT / "assets" / "sounds" if tmp_path is None else tmp_path

    def load(path: str) -> FakeSound:
        return sounds[Path(path).name]

    audio = EngineAudio(loader=None, sound_dir=sound_dir, enabled=True, load_sfx=load)
    return audio, sounds


def _settle(audio: EngineAudio, throttle: float, afterburner: bool = False, seconds: float = 1.0) -> None:
    steps = int(round(seconds / 0.05))
    for _ in range(steps):
        audio.update(0.05, throttle, 0.4, afterburner)


def test_mix_crossfades_and_gets_louder_with_throttle():
    idle = mix_targets(0.0, False)
    half = mix_targets(0.5, False)
    mil = mix_targets(1.0, False)
    assert idle["idle_volume"] > 0.4
    assert idle["military_volume"] == 0.0
    assert half["idle_volume"] > 0.0 and half["military_volume"] > 0.0
    assert mil["idle_volume"] == 0.0
    assert mil["military_volume"] > idle["idle_volume"]
    assert mil["military_rate"] > half["military_rate"] > idle["idle_rate"]
    ab = mix_targets(1.0, True)
    assert ab["afterburner_volume"] == AFTERBURNER_VOLUME
    assert ab["military_volume"] == mil["military_volume"]


def test_afterburner_overlays_military_power():
    audio, sounds = _engine()
    _settle(audio, 1.0, afterburner=False)
    dry = audio.snapshot()
    _settle(audio, 1.0, afterburner=True)
    wet = audio.snapshot()
    assert dry["military_volume"] > 0.5
    assert dry["afterburner_volume"] < 0.02
    assert wet["afterburner_volume"] > 0.7
    assert wet["military_volume"] > 0.5
    assert sounds["afterburner_loop.wav"].volume > 0.7
    audio.stop()


def test_pause_and_reset_stop_engine_loops():
    audio, sounds = _engine()
    _settle(audio, 0.0)
    assert audio.snapshot()["idle_playing"]
    audio.update(0.05, 0.0, 0.4, False, paused=True)
    for _ in range(20):
        audio.update(0.05, 0.0, 0.4, False, paused=True)
    snap = audio.snapshot()
    assert not snap["loops_playing"]
    assert not snap["idle_playing"]
    assert sounds["idle_loop.wav"].status() != FakeSound.PLAYING

    audio.update(0.05, 0.6, 0.4, False, paused=False)
    _settle(audio, 0.6)
    assert audio.snapshot()["loops_playing"]
    audio.reset(throttle_pos=0.6, mach=0.4)
    snap = audio.snapshot()
    assert not snap["loops_playing"]
    assert not snap["idle_playing"]
    assert not snap["military_playing"]
    audio.update(0.05, 0.6, 0.4, False)
    assert audio.snapshot()["loops_playing"]
    audio.stop()


def test_crash_stops_engine_loops():
    audio, _sounds = _engine()
    _settle(audio, 0.8)
    for _ in range(20):
        audio.update(0.05, 0.8, 0.5, False, crashed=True)
    snap = audio.snapshot()
    assert not snap["loops_playing"]
    assert not snap["military_playing"]
    audio.stop()


def test_sonic_boom_fires_once_until_mach_resets():
    trigger = SonicBoomTrigger()
    assert not trigger.update(0.90)
    assert trigger.update(1.00)
    assert not trigger.update(1.05)
    assert not trigger.update(1.20)
    assert not trigger.update(0.99)
    assert trigger.armed is False
    assert not trigger.update(MACH_BOOM_RESET - 0.001)
    assert trigger.armed is True
    assert trigger.update(1.01)

    audio, sounds = _engine()
    audio.update(0.05, 1.0, 0.95, True)
    audio.update(0.05, 1.0, 1.00, True)
    audio.update(0.05, 1.0, 1.10, True)
    assert audio.boom_play_count == 1
    assert sounds["sonic_boom.wav"].loop is False
    assert sounds["sonic_boom.wav"].volume == 2.4
    assert sounds["military_loop.wav"].volume < 0.20
    assert sounds["afterburner_loop.wav"].volume < 0.25
    assert audio.snapshot()["boom_duck"] < 1.0
    audio.update(0.05, 1.0, 0.97, True)
    assert audio.boom_play_count == 1
    audio.update(0.05, 1.0, 1.02, True)
    assert audio.boom_play_count == 2
    sounds["sonic_boom.wav"].time = 8.0
    audio.update(0.05, 1.0, 1.10, True)
    assert 0.0 < sounds["sonic_boom.wav"].volume < 2.4
    sounds["sonic_boom.wav"].time = 8.9
    audio.update(0.05, 1.0, 1.10, True)
    assert sounds["sonic_boom.wav"].volume < 0.3
    audio.stop()


def test_sonic_boom_wav_blends_out_to_silence():
    import wave
    import numpy as np

    path = ROOT / "assets" / "sounds" / "sonic_boom.wav"
    with wave.open(str(path), "rb") as wav:
        sr = wav.getframerate()
        frames = wav.getnframes()
        samples = np.frombuffer(wav.readframes(frames), dtype=np.int16).astype(np.float32)
    tail = samples[-int(0.05 * sr):]
    assert frames / sr > 8.5
    assert float(np.sqrt(np.mean(tail * tail))) < 50.0


def test_mute_silences_audio_but_still_counts_sonic_boom():
    audio, sounds = _engine()
    _settle(audio, 0.8, afterburner=True)
    assert audio.snapshot()["loops_playing"]
    audio.update(0.05, 0.8, 0.95, True, muted=True)
    snap = audio.snapshot()
    assert not snap["loops_playing"]
    assert not snap["idle_playing"]
    assert not snap["military_playing"]
    assert not snap["afterburner_playing"]
    audio.update(0.05, 0.8, 1.00, True, muted=True)
    assert audio.boom_play_count == 1
    assert sounds["sonic_boom.wav"].status() != FakeSound.PLAYING
    audio.update(0.05, 0.8, 1.10, True, muted=True)
    assert audio.boom_play_count == 1
    audio.update(0.05, 0.8, 1.10, True, muted=False)
    assert audio.snapshot()["loops_playing"]
    audio.stop()


def test_missing_sound_file_warns_and_keeps_going(tmp_path, caplog):
    audio = EngineAudio(loader=None, sound_dir=tmp_path, enabled=True, load_sfx=lambda _p: FakeSound())
    assert audio.enabled is False
    audio.update(0.05, 0.0, 0.2, False)
    audio.reset()
    audio.stop()
