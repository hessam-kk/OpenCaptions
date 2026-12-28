# OpenCaptions

A Python desktop app for audio transcription on Windows, using OpenAI's Whisper models.

<img width="1159" height="750" alt="image" src="https://github.com/user-attachments/assets/2618cb5d-184a-4e7c-a2af-8da1eb3dbb64" />


## Features

- **File transcription** — transcribe audio/video files with segment-by-segment progress bar
- **Live system audio transcription** — capture and transcribe whatever is playing through your speakers (YouTube, Spotify, Telegram calls, etc.) via WASAPI loopback
- **Microphone transcription** — transcribe live microphone input
- **Local-agreement streaming** — committed text appears only after 2 consecutive inference passes agree, keeping the transcript stable
- **Model manager** — download, view status, and delete Whisper models (tiny.en, base.en, small.en, medium.en) and all 38 TinyASR language packs (75 languages, each ~30–40 MB, downloaded individually) with radio button selection and a per-pack language picker
- **Dark/Light theme** — toggle between dark and light themes
- **Timestamp toggle** — show or hide timestamps in the transcript view (export always includes them)
- **SRT export** — save transcriptions as SRT subtitle files with timestamps
- **Drag and drop** — drag audio/video files onto the window to start transcription
- **Auto-save filenames** — exports default to the same name as the source file

## Prerequisites

- **Python 3.10+**
- **ffmpeg** on PATH (for file transcription of video formats)
- **Windows 10+** (WASAPI loopback requires Windows)

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Usage

1. **Select a model** using the radio buttons in the Models panel on the right
2. **Download it** by clicking the download button (arrow icon) next to the model
3. **Choose mode:**
   - **File** — drag & drop a file or click Browse to select an audio/video file
   - **Live System Audio** — select your output device and click Start to transcribe system audio in real-time
   - **Microphone** — select your microphone device and click Start
4. **Transcribe** — click Start, watch the progress bar, transcript appears in real-time
5. **Export** — use Save Transcript (.txt) or Save SRT (.srt) buttons below the transcript

## Keyboard Shortcuts

- Timestamps can be toggled with the stopwatch button in the save bar
- Clear button resets the transcript and disables save buttons

## Architecture

| Module | Purpose |
|---|---|
| `main.py` | Entry point |
| `main_window.py` | PySide6 GUI (dark/light themes, drag-and-drop, model panel) |
| `model_manager.py` | Model download/delete/status with global HuggingFace cache support |
| `transcriber.py` | faster-whisper wrapper + TinyASR native engine (`native/tinyasr.dll` via ctypes; Rust engine from dkaraush/tinyasr, Windows build following sshnevis/TinyAsr-fa-Windows) |
| `audio_capture.py` | WASAPI loopback and microphone capture via pyaudiowpatch |
| `streaming.py` | Local-agreement algorithm (pure Python, no Qt, testable independently) |

## Notes

- Models are stored in `%LOCALAPPDATA%\OpenCaptionsApp\models` and detected from global HuggingFace cache
- TinyASR packs are stored under `models\tinyasr\<pack>\` (gunzipped `.tzf`); the shared Silero VAD sits in `models\tinyasr\silero_vad.onnx` and is fetched with the first pack. TinyASR recognizes exactly one language per session — pick it in the Language dropdown
- Live mode transcribes a rolling 1-second window (~0.5s cadence) from a thread-safe ring buffer, with local agreement merging overlapping passes
- Local-agreement requires 2 consecutive matching passes before text is committed
- Loopback capture needs a WASAPI-compatible audio output device
- Microphone mode uses standard WASAPI input devices
- All heavy work (model loading, inference, audio capture) runs in background threads to keep the UI responsive
