import asyncio
import ctypes
import gc
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import mido
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

WORK_DIR = Path("/content/vocal_midi_studio")
UPLOAD_DIR = WORK_DIR / "uploads"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/vocal_midi_webui")
GAME_DIR = Path("/content/GAME")
GAME_MODEL_DIR = Path("/content/GAME_models")

for d in (UPLOAD_DIR, OUT_DIR, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Vocal + Beat + MIDI Studio (Demucs + GAME)")
app.mount("/files", StaticFiles(directory=str(OUT_DIR)), name="files")

HISTORY_FILE = OUT_DIR / "history.json"
JOBS: Dict[str, Dict[str, Any]] = {}


def load_history() -> List[Dict[str, Any]]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(items: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def free_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def find_game_checkpoint() -> Optional[Path]:
    if not GAME_MODEL_DIR.exists():
        return None
    for ext in ("*.pt", "*.ckpt"):
        found = sorted(GAME_MODEL_DIR.rglob(ext))
        if found:
            return found[0]
    return None


def get_supported_game_languages(ckpt: Optional[Path]) -> List[str]:
    if ckpt is None:
        return []
    lm = ckpt.parent / "lang_map.json"
    if lm.exists():
        try:
            data = json.loads(lm.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return sorted(data.keys())
        except Exception:
            pass
    return []


def detect_bpm_and_key(audio_path: Path) -> Tuple[float, str, float]:
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    duration = float(len(y) / sr) if sr > 0 else 0.0

    # BPM estimation
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        bpm = float(tempo.flat[0]) if tempo.size else 100.0
    else:
        bpm = float(tempo) if tempo else 100.0
    if bpm < 55:
        bpm *= 2.0
    elif bpm > 175:
        bpm /= 2.0
    bpm = round(bpm, 1)

    # Key estimation (Krumhansl-Schmuckler)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    best_score = -1e9
    best_key = "C major"
    for i in range(12):
        rot = np.roll(chroma, -i)
        s_maj = float(np.corrcoef(rot, major_profile)[0, 1])
        s_min = float(np.corrcoef(rot, minor_profile)[0, 1])
        if s_maj > best_score:
            best_score = s_maj
            best_key = f"{names[i]} major"
        if s_min > best_score:
            best_score = s_min
            best_key = f"{names[i]} minor"
    return bpm, best_key, round(duration, 1)


def parse_vietnamese_syllables(raw_lyrics: str) -> List[str]:
    syllables: List[str] = []
    for line in (raw_lyrics or "").splitlines():
        s = line.strip()
        if not s or re.fullmatch(r"\[[^\]]+\]", s):
            continue
        # Bỏ dấu câu thừa ở đầu/cuối từ, giữ nguyên dấu tiếng Việt
        for tok in s.split():
            cleaned = re.sub(r"^[\(\[\{\"',.;:!?…\-–—]+|[\)\]\}\"',.;:!?…\-–—]+$", "", tok)
            if cleaned:
                syllables.append(cleaned)
    return syllables


def extract_notes_from_midi(midi_path: Path) -> Tuple[List[Dict[str, Any]], float]:
    mid = mido.MidiFile(str(midi_path))
    tpb = mid.ticks_per_beat or 480
    tempo_us = 500000  # 120 BPM fallback
    notes: List[Dict[str, Any]] = []
    active: Dict[int, Tuple[float, int]] = {}
    cur_sec = 0.0

    for msg in mido.merge_tracks(mid.tracks):
        cur_sec += mido.tick2second(msg.time, tpb, tempo_us)
        if msg.type == "set_tempo":
            tempo_us = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (cur_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                start_sec, vel = active.pop(msg.note)
                if cur_sec > start_sec + 0.02:
                    notes.append({
                        "start": start_sec,
                        "end": cur_sec,
                        "pitch": int(msg.note),
                        "velocity": int(vel),
                    })
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    bpm = round(mido.tempo2bpm(tempo_us), 2)
    return notes, bpm


def write_midi_with_lyrics(
    notes: List[Dict[str, Any]],
    syllables: List[str],
    bpm: float,
    out_path: Path,
) -> int:
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    tempo_us = mido.bpm2tempo(max(40.0, min(240.0, bpm)))
    track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    track.append(mido.MetaMessage("track_name", name="Vocal Melody (VI)", time=0))

    events: List[Tuple[int, int, Any]] = []
    assigned = 0
    for idx, n in enumerate(notes):
        t0 = int(round(mido.second2tick(n["start"], 480, tempo_us)))
        t1 = int(round(mido.second2tick(n["end"], 480, tempo_us)))
        if t1 <= t0:
            t1 = t0 + 30
        if idx < len(syllables):
            # mido mã hóa MetaMessage('lyrics') bằng latin-1 -> chuyển byte UTF-8 qua latin-1 để lưu đúng UTF-8 tiếng Việt trong file .mid
            utf8_as_latin1 = syllables[idx].encode("utf-8").decode("latin-1")
            events.append((t0, 0, mido.MetaMessage("lyrics", text=utf8_as_latin1, time=0)))
            assigned += 1
        events.append((t0, 1, mido.Message("note_on", note=n["pitch"], velocity=min(127, max(40, n["velocity"])), time=0)))
        events.append((t1, 2, mido.Message("note_off", note=n["pitch"], velocity=0, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    prev_tick = 0
    for tick, _, msg in events:
        delta = max(0, tick - prev_tick)
        track.append(msg.copy(time=delta))
        prev_tick = tick

    mid.save(str(out_path))
    return assigned


def write_ust_file(
    notes: List[Dict[str, Any]],
    syllables: List[str],
    bpm: float,
    out_path: Path,
) -> None:
    # OpenUtau / DiffSinger chuẩn UST (480 ticks = 1 beat = 60/bpm giây)
    sec_to_tick = lambda s: max(0, int(round(s * (bpm / 60.0) * 480.0)))
    lines = [
        "[#SETTING]",
        f"Tempo={bpm:.2f}",
        "Tracks=1",
        "ProjectName=Vocal_MIDI_VI",
        "Mode2=True",
    ]
    idx_num = 0
    cur_tick = 0
    syl_i = 0

    for n in notes:
        t0 = sec_to_tick(n["start"])
        t1 = sec_to_tick(n["end"])
        if t1 <= t0:
            t1 = t0 + 60
        if t0 > cur_tick:
            rest_len = t0 - cur_tick
            if rest_len >= 15:
                lines += [
                    f"[#{idx_num:04d}]",
                    f"Length={rest_len}",
                    "Lyric=R",
                    "NoteNum=60",
                ]
                idx_num += 1
                cur_tick = t0
        note_len = max(30, t1 - cur_tick)
        lyric = syllables[syl_i] if syl_i < len(syllables) else "a"
        syl_i += 1
        lines += [
            f"[#{idx_num:04d}]",
            f"Length={note_len}",
            f"Lyric={lyric}",
            f"NoteNum={int(n['pitch'])}",
            "Intensity=100",
            "Modulation=0",
        ]
        idx_num += 1
        cur_tick += note_len

    lines.append("[#TRACKEND]")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_midi_preview_mp3(
    notes: List[Dict[str, Any]],
    beat_wav: Path,
    out_mp3: Path,
) -> None:
    beat, sr = sf.read(str(beat_wav), always_2d=True)
    n_samples = beat.shape[0]
    synth = np.zeros(n_samples, dtype=np.float32)

    for n in notes:
        i0 = max(0, int(n["start"] * sr))
        i1 = min(n_samples, int(n["end"] * sr))
        length = i1 - i0
        if length < 32:
            continue
        freq = 440.0 * (2.0 ** ((n["pitch"] - 69) / 12.0))
        t = np.arange(length, dtype=np.float32) / float(sr)
        # Âm điện-piano mềm (cơ bản + hài bậc 2,3) dễ nghe khớp cao độ
        wave = (
            0.65 * np.sin(2.0 * math.pi * freq * t)
            + 0.25 * np.sin(4.0 * math.pi * freq * t)
            + 0.10 * np.sin(6.0 * math.pi * freq * t)
        )
        # Envelope ADSR nhẹ chống tiếng tách
        fade_in = min(int(0.015 * sr), length // 3)
        fade_out = min(int(0.04 * sr), length // 2)
        env = np.ones(length, dtype=np.float32)
        if fade_in > 0:
            env[:fade_in] = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            env[-fade_out:] = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        synth[i0:i1] += 0.35 * wave * env

    # Trộn beat nhỏ (-6dB) + synth MIDI rõ để kiểm tra khớp giai điệu
    beat_mix = beat.astype(np.float32) * 0.45
    mixed = beat_mix + synth[:, None]
    peak = float(np.max(np.abs(mixed))) if mixed.size else 1.0
    if peak > 0.96:
        mixed = mixed * (0.96 / peak)

    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), mixed, sr)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_wav), "-b:a", "192k", str(out_mp3)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


async def run_extract_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    job_dir = OUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        src_path = Path(params["src_path"])
        demucs_model = params["demucs_model"]
        lang = params["language"]
        seg_th = float(params["seg_threshold"])
        nsteps = int(params["nsteps"])
        raw_lyrics = params["lyrics"]

        # 1. Phân tích BPM & Key
        job["stage"] = "1/4 Phân tích BPM & Tone bài gốc..."
        job["progress"] = 10
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Đang phân tích nhịp BPM & Tone...")
        bpm, keyscale, duration = await asyncio.to_thread(detect_bpm_and_key, src_path)
        if params.get("bpm_override", 0) > 0:
            bpm = float(params["bpm_override"])
        job["logs"].append(f"🎵 Phát hiện: BPM={bpm} | Tone={keyscale} | Thời lượng={duration}s")

        # 2. Tách Beat & Vocal bằng Demucs (subprocess riêng -> tự xả 100% VRAM khi xong)
        job["stage"] = f"2/4 Tách Beat & Vocal bằng Demucs ({demucs_model})..."
        job["progress"] = 28
        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] Chạy Demucs --two-stems=vocals ({demucs_model})...")
        sep_dir = job_dir / "demucs_tmp"
        demucs_cmd = [
            "python3", "-m", "demucs.separate",
            "-n", demucs_model,
            "--two-stems=vocals",
            "-o", str(sep_dir),
            str(src_path),
        ]
        p1 = await asyncio.create_subprocess_exec(
            *demucs_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out1, _ = await p1.communicate()
        if p1.returncode != 0:
            tail = (out1 or b"").decode("utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Demucs thất bại (code {p1.returncode}):\n{tail}")

        stem_dirs = list((sep_dir / demucs_model).glob("*"))
        if not stem_dirs:
            raise RuntimeError("Không tìm thấy thư mục output của Demucs.")
        vocals_wav = job_dir / "vocals.wav"
        beat_wav = job_dir / "beat.wav"
        shutil.move(str(stem_dirs[0] / "vocals.wav"), str(vocals_wav))
        shutil.move(str(stem_dirs[0] / "no_vocals.wav"), str(beat_wav))
        shutil.rmtree(sep_dir, ignore_errors=True)

        # Xuất thêm bản MP3 nhẹ để nghe trên điện thoại
        beat_mp3 = job_dir / "beat.mp3"
        vocals_mp3 = job_dir / "vocals.mp3"
        for src_w, dst_m in ((beat_wav, beat_mp3), (vocals_wav, vocals_mp3)):
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src_w), "-b:a", "256k", str(dst_m)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
        job["logs"].append("✅ Tách xong Beat gốc (100% phối khí) & Vocal gốc — đã xả VRAM Demucs!")

        # 3. Trích xuất MIDI giai điệu chuẩn bằng openvpi/GAME (subprocess riêng)
        job["stage"] = "3/4 Trích xuất MIDI giai điệu bằng GAME AI..."
        job["progress"] = 60
        ckpt = find_game_checkpoint()
        if ckpt is None:
            raise RuntimeError("Không tìm thấy model GAME trong /content/GAME_models.")

        supported_langs = get_supported_game_languages(ckpt)
        game_cmd = [
            "python3", str(GAME_DIR / "infer.py"), "extract",
            str(vocals_wav),
            "-m", str(ckpt),
            "--tempo", str(bpm),
            "--output-formats", "mid,csv",
            "--output-dir", str(job_dir),
            "--precision", "32-true",
            "--seg-threshold", str(seg_th),
            "--est-threshold", "0.2",
            "--nsteps", str(nsteps),
            "--batch-size", "4",
        ]
        if lang and lang != "auto" and (not supported_langs or lang in supported_langs):
            game_cmd += ["-l", lang]

        game_env = os.environ.copy()
        game_env["MPLBACKEND"] = "Agg"
        game_env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] Chạy GAME MIDI Extractor (lang={lang}, nsteps={nsteps}, th={seg_th})...")

        p2 = await asyncio.create_subprocess_exec(
            *game_cmd,
            cwd=str(GAME_DIR),
            env=game_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out2, _ = await p2.communicate()
        if p2.returncode != 0:
            tail = (out2 or b"").decode("utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"GAME thất bại (code {p2.returncode}):\n{tail}")

        raw_mid = job_dir / "vocals.mid"
        raw_csv = job_dir / "vocals.csv"
        if not raw_mid.exists():
            mids = list(job_dir.glob("*.mid"))
            if not mids:
                raise RuntimeError("GAME chạy xong nhưng không thấy file .mid.")
            raw_mid = mids[0]
        melody_mid = job_dir / "melody.mid"
        if raw_mid != melody_mid:
            shutil.move(str(raw_mid), str(melody_mid))
        melody_csv = job_dir / "melody_notes.csv"
        if raw_csv.exists() and raw_csv != melody_csv:
            shutil.move(str(raw_csv), str(melody_csv))

        job["logs"].append("✅ Đã trích xuất MIDI giai điệu gốc — đã xả VRAM GAME!")

        # 4. Gắn lời Việt vào MIDI + xuất UST (OpenUtau/DiffSinger) + tạo bản nghe thử Synth+Beat
        job["stage"] = "4/4 Gắn lời Việt vào MIDI/UST & dựng bản nghe thử..."
        job["progress"] = 85
        notes, mid_bpm = await asyncio.to_thread(extract_notes_from_midi, melody_mid)
        syllables = parse_vietnamese_syllables(raw_lyrics)

        vi_mid = job_dir / "melody_vi_lyrics.mid"
        vi_ust = job_dir / "melody_vi.ust"
        assigned = await asyncio.to_thread(write_midi_with_lyrics, notes, syllables, bpm, vi_mid)
        await asyncio.to_thread(write_ust_file, notes, syllables, bpm, vi_ust)

        preview_mp3 = job_dir / "midi_preview.mp3"
        await asyncio.to_thread(render_midi_preview_mp3, notes, beat_wav, preview_mp3)

        elapsed = round(time.time() - started, 1)
        job["logs"].append(
            f"🎹 Tổng cộng {len(notes)} nốt hát | Đã gắn {assigned}/{len(syllables)} âm tiết Việt vào MIDI & UST!"
        )
        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s!")

        entry = {
            "id": job_id,
            "kind": "extract",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": params.get("original_name", src_path.name),
            "bpm": bpm,
            "keyscale": keyscale,
            "duration": duration,
            "note_count": len(notes),
            "syllable_count": len(syllables),
            "assigned_count": assigned,
            "elapsed": elapsed,
            "beat_wav_path": str(beat_wav),
            "files": {
                "melody_mid": f"/files/{job_id}/melody.mid",
                "melody_vi_mid": f"/files/{job_id}/melody_vi_lyrics.mid",
                "melody_ust": f"/files/{job_id}/melody_vi.ust",
                "melody_csv": f"/files/{job_id}/melody_notes.csv" if melody_csv.exists() else "",
                "preview_mp3": f"/files/{job_id}/midi_preview.mp3",
                "beat_mp3": f"/files/{job_id}/beat.mp3",
                "beat_wav": f"/files/{job_id}/beat.wav",
                "vocals_mp3": f"/files/{job_id}/vocals.mp3",
                "vocals_wav": f"/files/{job_id}/vocals.wav",
            },
        }
        hist = load_history()
        hist.insert(0, entry)
        save_history(hist[:60])

        job["result"] = entry
        job["progress"] = 100
        job["elapsed"] = elapsed
        job["stage"] = "✅ Hoàn tất!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi: {e}")
    finally:
        free_memory()
        job["logs"].append("🧹 Đã xả sạch RAM & VRAM!")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    ckpt = find_game_checkpoint()
    return {
        "status": "ok",
        "game_ready": ckpt is not None and GAME_DIR.exists(),
        "game_model": ckpt.name if ckpt else None,
        "languages": get_supported_game_languages(ckpt),
    }


@app.post("/api/free")
async def api_free():
    free_memory()
    return {"ok": True}


def probe_audio_stream(path: Path) -> Tuple[bool, float, str]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name:format=duration",
                "-of", "json",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="ignore")
        data = json.loads(out or "{}")
        streams = data.get("streams") or []
        if not streams:
            return False, 0.0, ""
        codec = str(streams[0].get("codec_name") or "")
        dur = float((data.get("format") or {}).get("duration") or 0.0)
        return True, round(dur, 1), codec
    except Exception:
        return False, 0.0, ""


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    orig_name = file.filename or "song.mp3"
    ext = Path(orig_name).suffix.lower() or ".mp3"
    if ext in {".mid", ".midi", ".ust", ".csv", ".txt", ".zip"}:
        raise HTTPException(
            status_code=400,
            detail=f"File '{orig_name}' là file nốt nhạc/dữ liệu ({ext}), không phải file âm thanh (WAV/MP3/FLAC/M4A).",
        )
    safe = f"up_{int(time.time() * 1000)}{ext}"
    dst = UPLOAD_DIR / safe
    total_bytes = 0
    with dst.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total_bytes += len(chunk)

    if total_bytes == 0:
        dst.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Trình duyệt gửi file '{orig_name}' bị rỗng (0 byte) — lỗi sandbox thường gặp ở trình duyệt cài qua zcontainer/IPA. "
                "Hãy mở link Pinggy bằng Safari gốc của iPhone hoặc chép file vào thư mục nội bộ của trình duyệt rồi tải lại."
            ),
        )

    ok, dur, codec = probe_audio_stream(dst)
    if not ok:
        dst.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=(
                f"File '{orig_name}' ({round(total_bytes/1024, 1)} KB) không chứa âm thanh hợp lệ hoặc bị lỗi khi trình duyệt zcontainer đọc file. "
                "Thử mở link bằng Safari gốc trên iPhone."
            ),
        )

    return {
        "filename": safe,
        "path": str(dst),
        "original": orig_name,
        "size_kb": round(total_bytes / 1024, 1),
        "duration": dur,
        "codec": codec,
    }


@app.post("/api/extract")
async def start_extract(
    src_path: str = Form(...),
    original_name: str = Form("song"),
    demucs_model: str = Form("htdemucs"),
    language: str = Form("zh"),
    seg_threshold: float = Form(0.2),
    nsteps: int = Form(8),
    bpm_override: int = Form(0),
    lyrics: str = Form(""),
):
    p = Path(src_path.strip())
    if not p.exists():
        raise HTTPException(status_code=400, detail="Không tìm thấy file nhạc gốc đã tải lên.")
    job_id = f"midi_{uuid.uuid4().hex[:8]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi tạo...",
        "progress": 5,
        "logs": [],
        "result": None,
        "error": "",
    }
    params = {
        "src_path": str(p),
        "original_name": original_name,
        "demucs_model": demucs_model if demucs_model in {"htdemucs", "htdemucs_ft"} else "htdemucs",
        "language": language.strip(),
        "seg_threshold": seg_threshold,
        "nsteps": nsteps,
        "bpm_override": bpm_override,
        "lyrics": lyrics,
    }
    asyncio.create_task(run_extract_job(job_id, params))
    return {"job_id": job_id}


@app.post("/api/mix")
async def mix_final(
    beat_path: str = Form(...),
    vocal_path: str = Form(...),
    vocal_db: float = Form(1.5),
    beat_db: float = Form(-1.5),
    fx_preset: str = Form("warm"),
    offset_ms: int = Form(0),
    audio_format: str = Form("mp3"),
):
    bp = Path(beat_path.strip())
    vp = Path(vocal_path.strip())
    if not bp.exists() or not vp.exists():
        raise HTTPException(status_code=400, detail="Thiếu file Beat hoặc file Vocal tiếng Việt.")

    mix_id = f"mix_{uuid.uuid4().hex[:8]}"
    mix_dir = OUT_DIR / mix_id
    mix_dir.mkdir(parents=True, exist_ok=True)
    ext = audio_format.lower() if audio_format.lower() in {"mp3", "flac", "wav"} else "mp3"
    out_file = mix_dir / f"cover_final.{ext}"

    # Xử lý offset cho vocal
    v_filters = ["aformat=sample_rates=44100:channel_layouts=stereo"]
    if offset_ms > 0:
        v_filters.append(f"adelay={offset_ms}|{offset_ms}")
    elif offset_ms < 0:
        cut_s = abs(offset_ms) / 1000.0
        v_filters.append(f"atrim=start={cut_s:.3f},asetpts=PTS-STARTPTS")

    if fx_preset == "warm":
        v_filters += [
            "highpass=f=85",
            "equalizer=f=3200:t=q:w=1.2:g=1.8",
            "acompressor=threshold=-16dB:ratio=3:attack=10:release=120",
            "aecho=0.8:0.75:35|70:0.16|0.09",
        ]
    elif fx_preset == "ballad":
        v_filters += [
            "highpass=f=85",
            "equalizer=f=3500:t=q:w=1.2:g=2.2",
            "acompressor=threshold=-18dB:ratio=3.2:attack=8:release=140",
            "aecho=0.8:0.82:55|110|175:0.24|0.15|0.08",
        ]
    v_filters.append(f"volume={vocal_db}dB")

    b_filters = [
        "aformat=sample_rates=44100:channel_layouts=stereo",
        f"volume={beat_db}dB",
    ]
    filter_complex = (
        f"[0:a]{','.join(b_filters)}[b];"
        f"[1:a]{','.join(v_filters)}[v];"
        "[b][v]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[out]"
    )

    cmd = ["ffmpeg", "-y", "-i", str(bp), "-i", str(vp), "-filter_complex", filter_complex, "-map", "[out]"]
    if ext == "mp3":
        cmd += ["-b:a", "320k"]
    cmd.append(str(out_file))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        err = proc.stdout.decode("utf-8", errors="replace")[-800:]
        raise HTTPException(status_code=500, detail=f"ffmpeg mix lỗi: {err}")

    entry = {
        "id": mix_id,
        "kind": "mix",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "title": f"Cover Mix ({fx_preset}, {ext.upper()})",
        "url": f"/files/{mix_id}/cover_final.{ext}",
        "filename": out_file.name,
    }
    hist = load_history()
    hist.insert(0, entry)
    save_history(hist[:60])
    free_memory()
    return entry


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    return JOBS[job_id]


@app.get("/api/library")
async def get_library():
    return {"items": load_history()}


@app.delete("/api/library/{item_id}")
async def delete_item(item_id: str):
    items = load_history()
    kept = []
    for it in items:
        if it.get("id") == item_id:
            d = OUT_DIR / item_id
            if d.exists() and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}


@app.get("/api/download/{item_id}/{filename}")
def download_file(item_id: str, filename: str):
    safe_id = Path(item_id).name
    safe_name = Path(filename).name
    target = (OUT_DIR / safe_id / safe_name).resolve()
    if not str(target).startswith(str(OUT_DIR.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file để tải.")
    return FileResponse(
        path=str(target),
        media_type="application/octet-stream",
        filename=safe_name,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/download-zip/{item_id}")
def download_zip(item_id: str):
    safe_id = Path(item_id).name
    folder = (OUT_DIR / safe_id).resolve()
    if not str(folder).startswith(str(OUT_DIR.resolve())) or not folder.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy gói dữ liệu.")
    zip_path = folder / f"{safe_id}_pack.zip"
    if not zip_path.is_file():
        pack_files = [
            "melody.mid",
            "melody_vi_lyrics.mid",
            "melody_vi.ust",
            "melody_notes.csv",
            "midi_preview.mp3",
            "beat.mp3",
            "vocals.mp3",
        ]
        # ZIP_STORED đóng gói tức thì (<0.1s), không nghẽn CPU hay timeout Pinggy/iOS
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for fn in pack_files:
                fp = folder / fn
                if fp.is_file():
                    zf.write(fp, arcname=fn)
    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"{safe_id}_midi_beat_pack.zip",
        headers={"Cache-Control": "no-store"},
    )

