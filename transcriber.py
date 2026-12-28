"""Transcription wrappers — faster-whisper and TinyASR (native DLL).

TinyASR runs through the vendored native/tinyasr.dll (Rust engine from
github.com/dkaraush/tinyasr, Windows build via ctypes — same C API the
WinForms sample in github.com/sshnevis/TinyAsr-fa-Windows uses). It exposes
the same interface as Transcriber: transcribe_file() yields segments and
transcribe_buffer() returns word timestamps, so streaming.py and the file
worker work unchanged with either engine.
"""

import ctypes
import json
import os
from typing import Generator, List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel
from PySide6.QtCore import QThread, Signal


class Transcriber:
    """Wraps faster-whisper for both file and raw audio buffer transcription."""

    def __init__(self, model_size: str, models_dir: str):
        self.model = WhisperModel(
            model_size, device="cpu", compute_type="int8", download_root=models_dir
        )

    def transcribe_file(
        self, audio_path: str, language: str = "en"
    ) -> Generator[Tuple[int, float, float, str, float], None, None]:
        """Yield (segment_id, start, end, text, total_duration)."""
        segments, info = self.model.transcribe(
            audio_path, language=language, beam_size=5
        )
        duration = info.duration if info.duration else 0
        for i, seg in enumerate(segments):
            yield (i, seg.start, seg.end, seg.text.strip(), duration)

    def transcribe_buffer(
        self,
        audio: np.ndarray,
        language: str = "en",
        initial_prompt: Optional[str] = None,
    ) -> List[Tuple[float, float, str]]:
        """Transcribe a raw float32 16kHz mono buffer. Returns [(start, end, word), ...]."""
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=5,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
        )
        words = []
        for seg in segments:
            if seg.words:
                for w in seg.words:
                    words.append((w.start, w.end, w.word))
        return words

    def close(self) -> None:
        pass


# ── TinyASR native engine ───────────────────────────────────────────────

_dll = None


def _tinyasr_dll():
    """Load native/tinyasr.dll once and set the C API signatures we use."""
    global _dll
    if _dll is not None:
        return _dll
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "native", "tinyasr.dll"),
        os.path.join(getattr(__import__("sys"), "_MEIPASS", here), "native", "tinyasr.dll"),
    ]
    path = next((p for p in candidates if os.path.isfile(p)), candidates[0])
    dll = ctypes.CDLL(path)
    vp, cp, sz, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    dll.tinyasr_load_file.restype = vp
    dll.tinyasr_load_file.argtypes = [cp, cp, cp, sz]
    dll.tinyasr_free.argtypes = [vp]
    dll.tinyasr_set_threads.argtypes = [vp, u32]
    dll.tinyasr_session_new.restype = vp
    dll.tinyasr_session_new.argtypes = [vp, cp, vp, u32, ctypes.c_int, cp, sz]
    dll.tinyasr_session_push.restype = cp
    dll.tinyasr_session_push.argtypes = [vp, vp, sz]
    dll.tinyasr_session_finish.restype = cp
    dll.tinyasr_session_finish.argtypes = [vp]
    dll.tinyasr_session_free.argtypes = [vp]
    dll.tinyasr_file_new.restype = vp
    dll.tinyasr_file_new.argtypes = [vp, cp, u32, cp, sz]
    dll.tinyasr_file_push.argtypes = [vp, vp, sz]
    dll.tinyasr_file_next.restype = cp
    dll.tinyasr_file_next.argtypes = [vp]
    dll.tinyasr_file_finish.argtypes = [vp]
    dll.tinyasr_file_free.argtypes = [vp]
    _dll = dll
    return dll


def _join_words(words) -> str:
    """Join native word dicts into text, honoring the no-space `join` flag."""
    text = ""
    for w in words:
        t = w.get("text", "")
        if not t:
            continue
        if text and not w.get("join"):
            text += " "
        text += t
    return text


def _merge_words(events_words) -> List[Tuple[float, float, str]]:
    """Merge a flat word list by `join` into (start, end, text) tuples."""
    merged: List[list] = []
    for w in events_words:
        if w.get("join") and merged:
            merged[-1][1] = w.get("end", merged[-1][1])
            merged[-1][2] += w.get("text", "")
        else:
            merged.append([w.get("start", 0.0), w.get("end", 0.0), w.get("text", "")])
    return [(s, e, t) for s, e, t in merged if t]


class TinyASRTranscriber:
    """TinyASR pack transcriber with the same interface as Transcriber.

    One pack = one downloaded model; the language is fixed at construction
    (the engine recognizes exactly one language per session/file).
    """

    PUSH_SAMPLES = 4000  # 0.25 s — streaming sessions commit at pauses

    def __init__(self, model_name: str, models_dir: str, language: str):
        from model_manager import tinyasr_pack, tinyasr_vad_path

        self._dll = _tinyasr_dll()
        self.language = language
        pack = tinyasr_pack(model_name)
        pack_file = os.path.join(models_dir, "tinyasr", pack, f"{pack}.tzf")
        err = ctypes.create_string_buffer(512)
        self._models = self._dll.tinyasr_load_file(
            pack_file.encode(), tinyasr_vad_path().encode(), err, 512
        )
        if not self._models:
            raise RuntimeError(err.value.decode(errors="replace") or "tinyasr_load_file failed")
        threads = max(1, min(4, os.cpu_count() or 1))
        self._dll.tinyasr_set_threads(self._models, threads)

    def close(self) -> None:
        if getattr(self, "_models", None):
            try:
                self._dll.tinyasr_free(self._models)
            except Exception:
                pass
            self._models = None

    def __del__(self):
        self.close()

    def _new_session(self):
        err = ctypes.create_string_buffer(512)
        session = self._dll.tinyasr_session_new(
            self._models, self.language.encode(), None, 4, 0, err, 512
        )
        if not session:
            raise RuntimeError(
                err.value.decode(errors="replace") or "tinyasr_session_new failed"
            )
        return session

    @staticmethod
    def _pcm(audio: np.ndarray):
        return (ctypes.c_float * len(audio)).from_buffer_copy(
            np.ascontiguousarray(audio, dtype=np.float32).tobytes()
        )

    def transcribe_buffer(
        self,
        audio: np.ndarray,
        language: str = "en",
        initial_prompt: Optional[str] = None,
    ) -> List[Tuple[float, float, str]]:
        """Transcribe a raw float32 16kHz mono buffer via a streaming session."""
        if len(audio) == 0:
            return []
        session = self._new_session()
        words: list = []
        try:
            for i in range(0, len(audio), self.PUSH_SAMPLES):
                chunk = audio[i:i + self.PUSH_SAMPLES]
                out = self._dll.tinyasr_session_push(session, self._pcm(chunk), len(chunk))
                if out:
                    self._collect(json.loads(out.decode()), words)
            out = self._dll.tinyasr_session_finish(session)
            if out:
                self._collect(json.loads(out.decode()), words)
        finally:
            self._dll.tinyasr_session_free(session)
        return _merge_words(words)

    @staticmethod
    def _collect(events, words: list) -> None:
        for ev in events:
            kind = ev.get("type")
            if kind == "commit":
                words.extend(ev.get("words", []))
            elif kind == "replace":  # full-context rewrite replaces all committed words
                words.clear()
                words.extend(ev.get("words", []))

    def transcribe_file(
        self, audio_path: str, language: str = "en"
    ) -> Generator[Tuple[int, float, float, str, float], None, None]:
        """Yield (segment_id, start, end, text, total_duration) via the file API."""
        from faster_whisper.audio import decode_audio

        audio = decode_audio(audio_path, sampling_rate=16000)
        duration = len(audio) / 16000.0
        err = ctypes.create_string_buffer(512)
        f = self._dll.tinyasr_file_new(self._models, self.language.encode(), 4, err, 512)
        if not f:
            raise RuntimeError(err.value.decode(errors="replace") or "tinyasr_file_new failed")
        seg_id = 0
        try:
            step = 16000  # 1 s pushes; full-context pieces drain as they ready
            for i in range(0, len(audio), step):
                chunk = audio[i:i + step]
                self._dll.tinyasr_file_push(f, self._pcm(chunk), len(chunk))
                for piece in self._drain(f):
                    yield (seg_id, piece[0], piece[1], piece[2], duration)
                    seg_id += 1
            self._dll.tinyasr_file_finish(f)
            for piece in self._drain(f):
                yield (seg_id, piece[0], piece[1], piece[2], duration)
                seg_id += 1
        finally:
            self._dll.tinyasr_file_free(f)

    def _drain(self, f) -> List[Tuple[float, float, str]]:
        pieces = []
        while True:
            out = self._dll.tinyasr_file_next(f)
            if not out:
                break
            words = json.loads(out.decode())
            if words:
                pieces.append((words[0].get("start", 0.0), words[-1].get("end", 0.0), _join_words(words)))
        return pieces


class FileTranscribeWorker(QThread):
    """Run file transcription in a background thread."""

    segment = Signal(int, float, float, str)  # id, start, end, text
    progress = Signal(float)  # 0.0 - 1.0
    finished = Signal()  # noqa: F811 - shadows QThread.finished, existing API
    error = Signal(str)

    def __init__(self, transcriber, audio_path: str, language: str = "en"):
        super().__init__()
        self.transcriber = transcriber
        self.audio_path = audio_path
        self.language = language

    def run(self):
        try:
            for seg_id, start, end, text, duration in self.transcriber.transcribe_file(
                self.audio_path, self.language
            ):
                self.segment.emit(seg_id, start, end, text)
                if duration > 0:
                    self.progress.emit(min(end / duration, 1.0))
            self.progress.emit(1.0)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))
