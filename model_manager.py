"""Model download, status, and deletion manager.

Two engines: faster-whisper (.en models) and TinyASR, whose 38 Telegram
INT4 packs each cover one or more languages and are downloaded individually
from TelegramMessenger/TinyASR on Hugging Face. TinyASR packs ship gzipped
(<pack>.tzf.gz) plus one shared Silero VAD (silero_vad.onnx.gz); both are
gunzipped on disk after download because the native engine reads the raw
files.
"""

import gzip
import os
import shutil

from PySide6.QtCore import QThread, Signal

MODELS = {
    "tiny.en": "~75 MB",
    "base.en": "~142 MB",
    "small.en": "~466 MB",
    "medium.en": "~1.5 GB",
}

# pack name -> (language codes the pack accepts, approx. download size)
# Language codes are the ones tinyasr_lang() reports for each pack; bare
# codes ("zh", "uz", "no") select the pack's first variant.
TINYASR_PACKS = {
    "am": (["am"], "~37 MB"),
    "ar": (["ar"], "~31 MB"),
    "be": (["be"], "~37 MB"),
    "bg-sr-hr-bs-sl-mk": (["bg", "sr", "hr", "bs", "sl", "mk"], "~37 MB"),
    "bn": (["bn"], "~36 MB"),
    "el": (["el"], "~36 MB"),
    "en-es-it-pt": (["en", "es", "it", "pt"], "~32 MB"),
    "en-fa": (["en", "fa"], "~30 MB"),
    "en-km": (["en", "km"], "~30 MB"),
    "en-ru-uk": (["en", "ru", "uk"], "~33 MB"),
    "fa": (["fa"], "~36 MB"),
    "fr-de": (["fr", "de"], "~32 MB"),
    "gu-bn-pa-si-or-as": (["gu", "bn", "pa", "si", "or", "as"], "~38 MB"),
    "he": (["he"], "~38 MB"),
    "hi-mr-ur": (["hi", "mr", "ur"], "~32 MB"),
    "hu-fi-et": (["hu", "fi", "et"], "~38 MB"),
    "id-ms": (["id", "ms"], "~31 MB"),
    "ja": (["ja"], "~39 MB"),
    "ka-hy": (["ka", "hy"], "~37 MB"),
    "kk-ky": (["kk", "ky"], "~38 MB"),
    "ko": (["ko"], "~37 MB"),
    "ku": (["ku-Kurmanji", "ku-Sorani"], "~37 MB"),
    "lt-lv": (["lt", "lv"], "~37 MB"),
    "mn": (["mn"], "~37 MB"),
    "my": (["my"], "~36 MB"),
    "nl-sv-no-da-is-af": (["nl", "sv", "no", "da", "is", "af"], "~38 MB"),
    "pl-cs-sk": (["pl", "cs", "sk"], "~32 MB"),
    "ro-sq": (["ro", "sq"], "~37 MB"),
    "ta-te-kn-ml": (["ta", "te", "kn", "ml"], "~39 MB"),
    "tg": (["tg"], "~37 MB"),
    "th-lo": (["th", "lo"], "~37 MB"),
    "tk": (["tk"], "~37 MB"),
    "tr-az": (["tr", "az"], "~31 MB"),
    "tt-ba": (["tt", "ba"], "~38 MB"),
    "uz": (["en", "uz"], "~34 MB"),
    "vi": (["vi"], "~37 MB"),
    "yue": (["yue"], "~40 MB"),
    "zh": (["zh-Hans", "zh-Hant"], "~37 MB"),
}

TINYASR_REPO = "TelegramMessenger/TinyASR"
TINYASR_PREFIX = "tinyasr:"

MODELS_DIR = os.path.join(os.environ.get(
    "LOCALAPPDATA", os.path.expanduser("~")), "OpenCaptionsApp", "models")


def is_tinyasr(model_name: str) -> bool:
    return model_name.startswith(TINYASR_PREFIX)


def tinyasr_pack(model_name: str) -> str:
    return model_name[len(TINYASR_PREFIX):]


def tinyasr_key(pack: str) -> str:
    return f"{TINYASR_PREFIX}{pack}"


def tinyasr_languages(model_name: str) -> list:
    return TINYASR_PACKS[tinyasr_pack(model_name)][0]


def model_catalog() -> list:
    """All selectable models: [(key, display_label, size_str, engine), ...]."""
    items = [(name, name, size, "whisper") for name, size in MODELS.items()]
    items += [
        (tinyasr_key(pack), f"TinyASR · {pack}", size, "tinyasr")
        for pack, (_, size) in TINYASR_PACKS.items()
    ]
    return items


def tinyasr_dir(pack: str) -> str:
    return os.path.join(MODELS_DIR, "tinyasr", pack)


def tinyasr_vad_path() -> str:
    return os.path.join(MODELS_DIR, "tinyasr", "silero_vad.onnx")


def _all_model_dirs(model_name: str) -> list:
    """Return all possible cache directories for a model."""
    if is_tinyasr(model_name):
        return [tinyasr_dir(tinyasr_pack(model_name))]
    return [
        os.path.join(MODELS_DIR, model_name),  # faster-whisper expected location
        os.path.join(MODELS_DIR, f"models--Systran--faster-whisper-{model_name}"),
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", f"models--Systran--faster-whisper-{model_name}"),
    ]


def _find_model_dir(model_name: str):
    """Return the first existing model directory, or None."""
    for d in _all_model_dirs(model_name):
        if os.path.isdir(d):
            return d
    return None


def get_status(model_name: str) -> str:
    """Return 'ready' or 'not_downloaded'."""
    if is_tinyasr(model_name):
        pack = tinyasr_pack(model_name)
        pack_file = os.path.join(tinyasr_dir(pack), f"{pack}.tzf")
        # The shared VAD is fetched alongside the first pack downloaded.
        if os.path.isfile(pack_file) and os.path.isfile(tinyasr_vad_path()):
            return "ready"
        return "not_downloaded"
    d = _find_model_dir(model_name)
    if d is None:
        return "not_downloaded"
    # Check for model.bin directly in the directory (non-symlink download)
    if os.path.isfile(os.path.join(d, "model.bin")):
        return "ready"
    # Check snapshots dir (HuggingFace cache structure)
    snapshots = os.path.join(d, "snapshots")
    if os.path.isdir(snapshots):
        for snap in os.listdir(snapshots):
            snap_dir = os.path.join(snapshots, snap)
            if os.path.isdir(snap_dir) and any(f.endswith(".bin") for f in os.listdir(snap_dir)):
                return "ready"
    # Check blobs dir
    blobs = os.path.join(d, "blobs")
    if os.path.isdir(blobs) and len(os.listdir(blobs)) > 0:
        return "ready"
    return "not_downloaded"


def get_size(model_name: str) -> int:
    """Return total size in bytes of a downloaded model, or 0."""
    d = _find_model_dir(model_name)
    if d is None:
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(d):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def delete_model(model_name: str) -> None:
    """Delete a model's cache directory (all locations)."""
    for d in _all_model_dirs(model_name):
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)


def _gunzip(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with gzip.open(src, "rb") as f_in, open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


class DownloadWorker(QThread):
    """Download a model in a background thread."""

    progress = Signal(int)  # 0-100
    finished = Signal(str)  # model name
    error = Signal(str)

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name

    def run(self):
        try:
            from huggingface_hub import snapshot_download

            worker = self

            class QtTqdm:
                """Minimal tqdm stand-in for huggingface_hub snapshot downloads in a Qt GUI."""

                def __init__(self, *args, **kwargs):
                    self.total = kwargs.get("total") or 0
                    self.n = kwargs.get("initial", 0) or 0
                    self.desc = kwargs.get("desc", "")
                    self.format_dict = {"rate": None}

                def __enter__(self):
                    return self

                def __exit__(self, *args, **kwargs):
                    pass

                def _emit_progress(self):
                    if self.total and self.total > 0:
                        pct = int(self.n / self.total * 100)
                        worker.progress.emit(min(pct, 100))

                def update(self, n=1):
                    self.n += n
                    self._emit_progress()

                def refresh(self):
                    self._emit_progress()

                def close(self):
                    pass

                def set_description(self, desc=None, refresh=True):
                    if desc is not None:
                        self.desc = desc

                def set_description_str(self, desc=None):
                    if desc is not None:
                        self.desc = desc

                def set_postfix_str(self, postfix="", refresh=False):
                    pass

                def set_postfix(self, **kwargs):
                    pass

            os.makedirs(MODELS_DIR, exist_ok=True)
            if is_tinyasr(self.model_name):
                self._download_tinyasr(snapshot_download, QtTqdm)
            else:
                # Download directly to the location faster-whisper expects: MODELS_DIR/{model_name}/
                snapshot_download(
                    repo_id=f"Systran/faster-whisper-{self.model_name}",
                    local_dir=os.path.join(MODELS_DIR, self.model_name),
                    tqdm_class=QtTqdm,
                )
            self.progress.emit(100)
            self.finished.emit(self.model_name)
        except Exception as e:
            self.error.emit(str(e))

    def _download_tinyasr(self, snapshot_download, tqdm_class):
        """Fetch one TinyASR pack (+ shared VAD) and gunzip them into place."""
        pack = tinyasr_pack(self.model_name)
        base = os.path.join(MODELS_DIR, "tinyasr")
        staging = os.path.join(base, "models")
        snapshot_download(
            repo_id=TINYASR_REPO,
            local_dir=base,
            allow_patterns=[
                f"models/{pack}.tzf.gz",
                "models/silero_vad.onnx.gz",
            ],
            tqdm_class=tqdm_class,
        )
        _gunzip(
            os.path.join(staging, f"{pack}.tzf.gz"),
            os.path.join(tinyasr_dir(pack), f"{pack}.tzf"),
        )
        vad_gz = os.path.join(staging, "silero_vad.onnx.gz")
        if os.path.isfile(vad_gz):
            _gunzip(vad_gz, tinyasr_vad_path())
        shutil.rmtree(staging, ignore_errors=True)


class DeleteWorker(QThread):
    """Delete a model in a background thread."""

    finished = Signal(str)

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name

    def run(self):
        delete_model(self.model_name)
        self.finished.emit(self.model_name)
