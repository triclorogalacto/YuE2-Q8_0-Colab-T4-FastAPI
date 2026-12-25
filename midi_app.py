import asyncio
import ctypes
import difflib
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
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

WORK_DIR = Path("/content/vocal_midi_studio")
UPLOAD_DIR = WORK_DIR / "uploads"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/vocal_midi_webui")
GAME_DIR = Path("/content/GAME")
GAME_MODEL_DIR = Path("/content/GAME_models")
WARBLE_BANKS_DIR = Path("/content/warble_banks")
WARBLE_VOCODERS_DIR = Path("/content/warble_vocoders")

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
    legato_gap_sec: float = 0.12,
    use_exact_120: bool = False,
) -> None:
    # Nếu use_exact_120=True (cho warble): dùng Tempo=120.00 cố định -> 960 ticks/giây chính xác tuyệt đối, 0% sai số trôi nhịp
    eff_bpm = 120.0 if use_exact_120 else float(bpm)
    ticks_per_sec = (eff_bpm / 60.0) * 480.0
    sec_to_tick = lambda s: max(0, int(round(s * ticks_per_sec)))
    legato_ticks = int(round(legato_gap_sec * ticks_per_sec))

    lines = [
        "[#VERSION]",
        "UST Version1.2",
        "[#SETTING]",
        "Charset=UTF-8",
        f"Tempo={eff_bpm:.2f}",
        "Tracks=1",
        "ProjectName=Vocal_MIDI_VI",
        "Mode2=True",
    ]

    # Tính danh sách [t0, t1, pitch, lyric] chính xác theo trục thời gian tuyệt đối, không bao giờ đẩy lùi/trôi nhịp
    scheduled: List[Tuple[int, int, int, str]] = []
    for i, n in enumerate(notes):
        t0 = sec_to_tick(n["start"])
        t1 = sec_to_tick(n["end"])
        if i + 1 < len(notes):
            next_t0 = sec_to_tick(notes[i + 1]["start"])
            if next_t0 > t0:
                gap = next_t0 - t1
                if gap < 0:
                    t1 = next_t0  # cắt chồng lấn để không bao giờ đẩy nốt sau trễ đi
                elif 0 < gap <= legato_ticks:
                    t1 = next_t0  # nối mượt micro-gap < 120ms để warble không ngắt thành 2 phrase rời rạc
        if t1 <= t0:
            t1 = t0 + 15
        lyric = syllables[i] if i < len(syllables) else (n.get("lyric") or "a")
        scheduled.append((t0, t1, int(n["pitch"]), lyric))

    idx_num = 0
    cur_tick = 0
    for i, (t0, t1, pitch, lyric) in enumerate(scheduled):
        # Đảm bảo không bao giờ âm nếu nốt trước bắt buộc dài 15 tick
        if t0 < cur_tick:
            t0 = cur_tick
        if i + 1 < len(scheduled):
            next_t0 = scheduled[i + 1][0]
            if next_t0 > t0 and t1 > next_t0:
                t1 = next_t0
        if t0 > cur_tick:
            rest_len = t0 - cur_tick
            lines += [
                f"[#{idx_num:04d}]",
                f"Length={rest_len}",
                "Lyric=R",
                "NoteNum=60",
            ]
            idx_num += 1
            cur_tick = t0
        note_len = max(1, t1 - cur_tick)
        # Nếu là nốt luyến '+' mà trước đó vừa có dấu lặng (không liền nốt trước), đổi thành 'a' để warble không lỗi
        if lyric == "+" and (idx_num == 0 or (i > 0 and scheduled[i - 1][1] < t0)):
            lyric = "a"
        lines += [
            f"[#{idx_num:04d}]",
            f"Length={note_len}",
            f"Lyric={lyric}",
            f"NoteNum={pitch}",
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
            "lyrics": raw_lyrics,
            "beat_wav_path": str(beat_wav),
            "melody_mid_path": str(melody_mid),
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


# ============================================================
# DiffSinger Vietnamese Singing (warble + LIEE MM2.8 + dsdict-vi)
# ============================================================
_VI_TONE_STRIP_MAP = str.maketrans(
    "áàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ",
    "aaaaaăăăăăâââââeeeeeêêêêêiiiiioooooôôôôôơơơơơuuuuuưưưưưyyyyy",
)
_VI_ALL_ASCII_MAP = str.maketrans(
    "áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ",
    "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd",
)


def find_warble_bank() -> Optional[Path]:
    if not WARBLE_BANKS_DIR.exists():
        return None
    submodel_names = {"dsdur", "dspitch", "dsvariance", "dsvocoder", "dsmain"}
    # 1. Ưu tiên thư mục có character.yaml khai báo singer_type: diffsinger (chuẩn OpenUtau/warble)
    for cy in sorted(WARBLE_BANKS_DIR.rglob("character.yaml")):
        try:
            txt = cy.read_text(encoding="utf-8", errors="ignore").lower()
            if "diffsinger" in txt:
                return cy.parent
        except Exception:
            pass
    # 2. Fallback: thư mục có dsconfig.yaml ở ngoài các thư mục submodel
    for cfg in sorted(WARBLE_BANKS_DIR.rglob("dsconfig.yaml")):
        if cfg.parent.name.lower() not in submodel_names:
            return cfg.parent
    # 3. Fallback cuối: nếu dsconfig.yaml nằm trong dsmain/ thì thư mục cha của dsmain là bank root
    for cfg in sorted(WARBLE_BANKS_DIR.rglob("dsconfig.yaml")):
        if cfg.parent.name.lower() == "dsmain":
            return cfg.parent.parent
    return None


def load_vi_dict_graphemes(bank_dir: Path) -> set:
    graphemes = set()
    for p in (
        bank_dir / "dsdur" / "dsdict-vi.yaml",
        bank_dir / "dsdict-vi.yaml",
        bank_dir / "dsdur" / "dsdict.yaml",
        bank_dir / "dsdict.yaml",
    ):
        if not p.is_file():
            continue
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8", errors="ignore")) or {}
            for entry in data.get("entries") or []:
                g = entry.get("grapheme")
                if g is not None:
                    graphemes.add(str(g).strip().lower())
            if graphemes:
                break
        except Exception:
            pass
    return graphemes


def normalize_vi_syllable(word: str, valid_graphemes: set) -> Tuple[str, str]:
    w = (word or "").strip().lower()
    if not w:
        return "a", "fallback"
    if not valid_graphemes:
        return w, "direct"
    if w in valid_graphemes:
        return w, "direct"

    # Thử bỏ thanh điệu nhưng giữ nguyên ă/â/ê/ô/ơ/ư/đ (đúng theo cấu trúc dsdict-vi)
    w_notone = w.translate(_VI_TONE_STRIP_MAP)
    if w_notone in valid_graphemes:
        return w_notone, "notone"

    # Thử đổi i <-> y
    alt_iy = w_notone.replace("y", "i") if "y" in w_notone else w_notone.replace("i", "y")
    if alt_iy in valid_graphemes:
        return alt_iy, "notone"

    # Thử bỏ toàn bộ dấu phụ
    w_ascii = w.translate(_VI_ALL_ASCII_MAP)
    if w_ascii in valid_graphemes:
        return w_ascii, "ascii"

    # Tìm âm tiết gần nhất trong từ điển
    close = difflib.get_close_matches(w_notone, valid_graphemes, n=1, cutoff=0.65)
    if close:
        return close[0], "fuzzy"
    close2 = difflib.get_close_matches(w_ascii, valid_graphemes, n=1, cutoff=0.65)
    if close2:
        return close2[0], "fuzzy"
    return "a", "fallback"


def clean_and_transpose_notes(
    notes: List[Dict[str, Any]],
    min_note_ms: int = 70,
    transpose_mode: str = "auto",
) -> Tuple[List[Dict[str, Any]], int]:
    if not notes:
        return [], 0
    min_sec = max(0.0, float(min_note_ms) / 1000.0)
    cleaned: List[Dict[str, Any]] = []
    for n in notes:
        dur = n["end"] - n["start"]
        if min_sec > 0 and dur < min_sec:
            if cleaned and (n["start"] - cleaned[-1]["end"]) <= 0.06:
                cleaned[-1]["end"] = max(cleaned[-1]["end"], n["end"])
            continue
        cleaned.append(dict(n))
    if not cleaned:
        cleaned = [dict(n) for n in notes]

    # Tính độ dịch cao độ (semitones) để khớp quãng giọng LIEE (C3=48 .. G5=79, đẹp nhất ~60-69)
    pitches = [n["pitch"] for n in cleaned]
    median_p = float(np.median(pitches))
    if transpose_mode == "auto":
        shift = 0
        if median_p < 54:
            shift = 12
        elif median_p > 74:
            shift = -12
    else:
        try:
            shift = int(transpose_mode)
        except Exception:
            shift = 0

    for n in cleaned:
        n["pitch"] = int(max(45, min(84, n["pitch"] + shift)))
    return cleaned, shift


def mix_audio_ffmpeg(
    beat_path: Path,
    vocal_path: Path,
    out_file: Path,
    vocal_db: float = 1.5,
    beat_db: float = -1.5,
    fx_preset: str = "warm",
    offset_ms: int = 0,
    ext: str = "mp3",
) -> None:
    v_filters = ["aformat=sample_rates=44100:channel_layouts=stereo"]
    if offset_ms > 0:
        v_filters.append(f"adelay={offset_ms}|{offset_ms}")
    elif offset_ms < 0:
        cut_s = abs(offset_ms) / 1000.0
        v_filters.append(f"atrim=start={cut_s:.3f},asetpts=PTS-STARTPTS")

    if fx_preset == "clear":
        v_filters += [
            "highpass=f=110",
            "equalizer=f=300:t=q:w=1.2:g=-2.5",
            "equalizer=f=3200:t=q:w=1.2:g=3.5",
            "equalizer=f=7500:t=q:w=1.0:g=2.0",
            "acompressor=threshold=-16dB:ratio=3:attack=8:release=110",
            "aecho=0.85:0.70:28|55:0.10|0.05",
        ]
    elif fx_preset == "warm":
        v_filters += [
            "highpass=f=100",
            "equalizer=f=300:t=q:w=1.2:g=-2.0",
            "equalizer=f=3200:t=q:w=1.2:g=2.8",
            "equalizer=f=7000:t=q:w=1.0:g=1.5",
            "acompressor=threshold=-16dB:ratio=3:attack=10:release=120",
            "aecho=0.82:0.74:35|70:0.14|0.08",
        ]
    elif fx_preset == "ballad":
        v_filters += [
            "highpass=f=100",
            "equalizer=f=300:t=q:w=1.2:g=-2.0",
            "equalizer=f=3400:t=q:w=1.2:g=3.0",
            "acompressor=threshold=-18dB:ratio=3.2:attack=8:release=140",
            "aecho=0.8:0.80:50|100|160:0.20|0.12|0.06",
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

    cmd = ["ffmpeg", "-y", "-i", str(beat_path), "-i", str(vocal_path), "-filter_complex", filter_complex, "-map", "[out]"]
    if ext == "mp3":
        cmd += ["-b:a", "320k"]
    cmd.append(str(out_file))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        err = proc.stdout.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"ffmpeg mix lỗi: {err}")


def parse_vietnamese_lines(raw_lyrics: str) -> List[List[str]]:
    lines_out: List[List[str]] = []
    for line in (raw_lyrics or "").splitlines():
        s = line.strip()
        if not s or re.fullmatch(r"\[[^\]]+\]", s):
            continue
        words = []
        for tok in s.split():
            cleaned = re.sub(r"^[\(\[\{\"',.;:!?…\-–—]+|[\)\]\}\"',.;:!?…\-–—]+$", "", tok)
            if cleaned:
                words.append(cleaned)
        if words:
            lines_out.append(words)
    return lines_out


def split_notes_into_phrases(notes: List[Dict[str, Any]], gap_sec: float = 0.35) -> List[List[Dict[str, Any]]]:
    if not notes:
        return []
    phrases_out: List[List[Dict[str, Any]]] = [[notes[0]]]
    for n in notes[1:]:
        if n["start"] - phrases_out[-1][-1]["end"] >= gap_sec:
            phrases_out.append([n])
        else:
            phrases_out[-1].append(n)
    return phrases_out


def partition_notes_to_lines_dp(
    notes: List[Dict[str, Any]],
    word_counts: List[int],
) -> List[List[Dict[str, Any]]]:
    """Chia danh sách nốt thành đúng L câu khớp với L dòng lời bằng quy hoạch động (ưu tiên ngắt tại khoảng lặng lớn & khớp số chữ)."""
    N = len(notes)
    L = len(word_counts)
    if L <= 0 or N == 0:
        return []
    if L == 1 or N <= L:
        # Nếu ít nốt hơn số dòng thì chia đều đơn giản
        out = []
        step = max(1, N // L)
        for i in range(L):
            s = i * step
            e = N if i == L - 1 else min(N, (i + 1) * step)
            if s < e:
                out.append(notes[s:e])
        return out

    # Gom các nốt quá sát thành nguyên tử nhỏ hoặc chạy DP trực tiếp trên N nốt (N ~ 300-700, L ~ 20-60 -> <0.05s)
    total_words = max(1, sum(word_counts))
    avg_ratio = float(N) / float(total_words)
    # Tỷ lệ kỳ vọng số nốt / số chữ cho mỗi dòng (thường 1.0 - 1.35 do luyến láy)
    ratio = max(0.8, min(1.8, avg_ratio))

    # Tính khoảng lặng (gap) sau mỗi nốt i (giữa note[i].end và note[i+1].start)
    gaps = [0.0] * N
    for i in range(N - 1):
        gaps[i] = max(0.0, notes[i + 1]["start"] - notes[i]["end"])

    INF = 1e18
    # dp[l][j] = chi phí nhỏ nhất để chia notes[0..j-1] thành l dòng đầu
    dp = [[INF] * (N + 1) for _ in range(L + 1)]
    parent = [[-1] * (N + 1) for _ in range(L + 1)]
    dp[0][0] = 0.0

    # Cộng dồn số từ kỳ vọng để thu hẹp cửa sổ tìm kiếm (nhanh & chính xác)
    cum_w = [0]
    for w in word_counts:
        cum_w.append(cum_w[-1] + w)

    for l in range(1, L + 1):
        w_cur = word_counts[l - 1]
        exp_len = max(1.0, w_cur * ratio)
        min_len = max(1, int(round(w_cur * 0.45)))
        max_len = max(min_len + 2, int(round(w_cur * max(2.2, ratio * 1.9))))

        # Giới hạn biên j để còn đủ ít nhất 1 nốt cho mỗi dòng còn lại
        j_min = l
        j_max = N - (L - l)
        if l == L:
            j_min = N
            j_max = N

        for j in range(j_min, j_max + 1):
            # Phạt nếu cắt giữa 2 nốt không có khoảng nghỉ (trừ dòng cuối)
            boundary_bonus = 0.0
            if l < L:
                g = gaps[j - 1]
                if g >= 0.60:
                    boundary_bonus = -5.5
                elif g >= 0.30:
                    boundary_bonus = -3.8
                elif g >= 0.15:
                    boundary_bonus = -1.6
                else:
                    boundary_bonus = +2.5  # tránh cắt ngang giữa 1 cụm liền nhau

            i_lo = max(l - 1, j - max_len)
            i_hi = min(j - min_len, j - 1)
            if i_lo > i_hi:
                i_lo = max(l - 1, j - max_len - 4)
                i_hi = j - 1

            best_val = INF
            best_i = -1
            for i in range(i_lo, i_hi + 1):
                prev = dp[l - 1][i]
                if prev >= INF * 0.5:
                    continue
                seg_len = j - i
                # Chi phí lệch số nốt so với số chữ dòng l
                len_cost = abs(seg_len - exp_len) * 1.15
                if seg_len < w_cur * 0.6:
                    len_cost += (w_cur * 0.6 - seg_len) * 2.5
                val = prev + len_cost + boundary_bonus
                if val < best_val:
                    best_val = val
                    best_i = i
            dp[l][j] = best_val
            parent[l][j] = best_i

    # Truy vết nếu DP tìm được nghiệm, ngược lại fallback chia theo khoảng lặng lớn nhất
    if parent[L][N] == -1:
        cut_idxs = sorted(
            sorted(range(N - 1), key=lambda k: gaps[k], reverse=True)[: L - 1]
        )
        bounds = [0] + [c + 1 for c in cut_idxs] + [N]
        return [notes[bounds[k] : bounds[k + 1]] for k in range(L) if bounds[k] < bounds[k + 1]]

    bounds = [N]
    cur = N
    for l in range(L, 0, -1):
        prev = parent[l][cur]
        bounds.append(prev)
        cur = prev
    bounds.reverse()
    return [notes[bounds[k] : bounds[k + 1]] for k in range(L)]


def align_lyrics_by_phrase(
    notes: List[Dict[str, Any]],
    raw_lyrics: str,
    valid_g: set,
    phrase_gap_sec: float = 0.35,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int], List[str]]:
    """Khớp từng dòng lời Việt vào đúng từng câu nhạc MIDI gốc bằng DP để không trôi nhịp và không ngân nga thừa."""
    lyric_lines = parse_vietnamese_lines(raw_lyrics)
    if not lyric_lines or not notes:
        return [], [], {"direct": 0, "notone": 0, "ascii": 0, "fuzzy": 0, "fallback": 0}, []

    word_counts = [len(w) for w in lyric_lines]
    phrases_list = partition_notes_to_lines_dp(notes, word_counts)
    stats = {"direct": 0, "notone": 0, "ascii": 0, "fuzzy": 0, "fallback": 0}
    out_notes: List[Dict[str, Any]] = []
    out_syllables: List[str] = []
    preview_logs: List[str] = []

    n_pairs = min(len(phrases_list), len(lyric_lines))
    for idx in range(n_pairs):
        ph = [dict(n) for n in phrases_list[idx]]
        words = lyric_lines[idx]
        mapped_words: List[str] = []
        for w in words:
            tok, how = normalize_vi_syllable(w, valid_g)
            stats[how] += 1
            mapped_words.append(tok)

        n_words = len(mapped_words)
        # Nếu câu có quá nhiều nốt vụn (> n_words + 2), gộp dần các nốt ngắn nhất vào nốt kế bên để tránh ngân nga ('+' quá nhiều)
        max_slurs = max(1, min(2, n_words // 3))
        while len(ph) > n_words + max_slurs and len(ph) > 1:
            # Tìm nốt ngắn nhất (trừ nốt đầu nếu có nốt khác) để gộp vào hàng xóm gần nhất
            short_i = min(range(len(ph)), key=lambda k: ph[k]["end"] - ph[k]["start"])
            if short_i > 0:
                ph[short_i - 1]["end"] = max(ph[short_i - 1]["end"], ph[short_i]["end"])
            else:
                ph[1]["start"] = min(ph[0]["start"], ph[1]["start"])
            ph.pop(short_i)

        # Nếu dòng lời nhiều chữ hơn số nốt trong câu -> tách đôi nốt dài nhất để mọi chữ nằm gọn trong câu
        while len(ph) < n_words:
            longest_i = max(range(len(ph)), key=lambda k: ph[k]["end"] - ph[k]["start"])
            target = ph[longest_i]
            dur = target["end"] - target["start"]
            if dur < 0.08:
                break
            mid = target["start"] + dur * 0.5
            n1 = dict(target, end=mid)
            n2 = dict(target, start=mid)
            ph[longest_i : longest_i + 1] = [n1, n2]

        # Gán chữ cho nốt chính, tối đa vài nốt luyến ngắn dùng '+' (nối liền với nốt trước)
        if len(ph) > n_words:
            if n_words == 1:
                chosen = {0}
            else:
                rest_indices = sorted(
                    range(1, len(ph)),
                    key=lambda k: ph[k]["end"] - ph[k]["start"],
                    reverse=True,
                )[: n_words - 1]
                chosen = {0} | set(rest_indices)
            wi = 0
            ph_syls: List[str] = []
            for k in range(len(ph)):
                if k in chosen and wi < n_words:
                    ph_syls.append(mapped_words[wi])
                    wi += 1
                else:
                    # Đảm bảo nốt luyến '+' chạm sát nốt trước để warble nối nguyên âm (không biến thành 'a')
                    if k > 0 and ph[k]["start"] - ph[k - 1]["end"] > 0.01:
                        ph[k - 1]["end"] = ph[k]["start"]
                    ph_syls.append("+")
        else:
            ph_syls = mapped_words[: len(ph)]

        out_notes.extend(ph)
        out_syllables.extend(ph_syls)
        if idx < 8:
            preview_logs.append(
                f"  Câu {idx+1} [{ph[0]['start']:.1f}s–{ph[-1]['end']:.1f}s · {len(ph)} nốt]: {' '.join(words)}"
            )

    preview_logs.insert(
        0,
        f"📐 Căn câu DP: {len(notes)} nốt → {len(phrases_list)} câu ↔ {len(lyric_lines)} dòng lời Việt (hát {len(out_notes)} nốt, chống ngân nga)",
    )
    return out_notes, out_syllables, stats, preview_logs


async def run_sing_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    job_dir = OUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        bank_dir = find_warble_bank()
        if bank_dir is None:
            raise RuntimeError("Chưa cài voicebank DiffSinger tiếng Việt trong /content/warble_banks.")

        src_id = params["source_id"]
        src_folder = OUT_DIR / Path(src_id).name
        melody_mid = src_folder / "melody.mid"
        beat_wav = src_folder / "beat.wav"
        if not melody_mid.is_file():
            raise RuntimeError(f"Không tìm thấy melody.mid trong gói '{src_id}'.")

        job["stage"] = "1/3 Chuẩn bị bản nhạc UST (căn câu DP & khóa nhịp)..."
        job["progress"] = 12
        raw_notes, bpm = await asyncio.to_thread(extract_notes_from_midi, melody_mid)
        notes, shift = clean_and_transpose_notes(
            raw_notes,
            min_note_ms=int(params["min_note_ms"]),
            transpose_mode=str(params["transpose"]),
        )
        valid_g = load_vi_dict_graphemes(bank_dir)
        sample_g = sorted(list(valid_g))[:8]
        job["logs"].append(f"📖 Từ điển VI nạp được {len(valid_g)} mục (vd: {', '.join(sample_g)})")
        align_mode = str(params.get("align_mode", "phrase"))

        if align_mode == "phrase":
            sing_notes, mapped_syllables, stats, align_logs = align_lyrics_by_phrase(
                notes, params["lyrics"], valid_g, phrase_gap_sec=0.35
            )
            if not sing_notes:
                raise RuntimeError("Vui lòng nhập lời tiếng Việt để AI hát!")
            for ln in align_logs:
                job["logs"].append(ln)
        else:
            raw_syllables = parse_vietnamese_syllables(params["lyrics"])
            if not raw_syllables:
                raise RuntimeError("Vui lòng nhập lời tiếng Việt để AI hát!")
            stats = {"direct": 0, "notone": 0, "ascii": 0, "fuzzy": 0, "fallback": 0}
            mapped_syllables = []
            for s in raw_syllables:
                tok, how = normalize_vi_syllable(s, valid_g)
                stats[how] += 1
                mapped_syllables.append(tok)
            sing_notes = notes[: len(mapped_syllables)] if len(mapped_syllables) < len(notes) else notes

        ust_path = job_dir / "sing_vi.ust"
        await asyncio.to_thread(
            write_ust_file, sing_notes, mapped_syllables, bpm, ust_path, 0.12, True
        )

        job["logs"].append(
            f"[{time.strftime('%H:%M:%S')}] Nốt gốc: {len(raw_notes)} → hát: {len(sing_notes)} "
            f"[{sing_notes[0]['start']:.2f}s .. {sing_notes[-1]['end']:.2f}s] | Dịch quãng: {shift:+d} st | "
            f"Từ điển VI: direct={stats['direct']}, notone={stats['notone']}, fuzzy={stats['fuzzy']}, fallback={stats['fallback']}"
        )

        # 2. Chạy warble sing (DiffSinger ONNX subprocess -> tự xả RAM 100%)
        job["stage"] = f"2/3 DiffSinger đang hát {len(sing_notes)} nốt tiếng Việt (steps={params['steps']})..."
        job["progress"] = 35
        vocal_wav = job_dir / "vocal_ai_vi.wav"

        cmd = [
            "warble", "sing", str(ust_path),
            "--bank", str(bank_dir),
            "--lang", "vi",
            "--engine", "ds",
            "--steps", str(int(params["steps"])),
            "--allow-unknown",
            "--provider", "cpu",
            "--no-cache",
            "--no-master",
            "-o", str(vocal_wav),
        ]
        if WARBLE_VOCODERS_DIR.exists():
            cmd += ["--vocoders", str(WARBLE_VOCODERS_DIR)]

        env = os.environ.copy()
        env["WARBLE_BANKS"] = str(WARBLE_BANKS_DIR)
        env["WARBLE_VOCODERS"] = str(WARBLE_VOCODERS_DIR)
        env["MPLBACKEND"] = "Agg"

        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] Khởi chạy DiffSinger ({bank_dir.name}, lang=vi)...")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        out_txt = (stdout_b or b"").decode("utf-8", errors="replace")
        err_txt = (stderr_b or b"").decode("utf-8", errors="replace")
        if proc.returncode != 0 or not vocal_wav.is_file():
            raise RuntimeError(f"DiffSinger (warble) lỗi (code {proc.returncode}):\n{(out_txt + err_txt)[-1600:]}")

        # Phân tích báo cáo JSON của warble để soi unknown_lyrics & phonemes thực tế
        score_offset_ms = 0.0
        try:
            rep = json.loads(out_txt)
            score_offset_ms = float(rep.get("score_offset_ms") or 0.0)
            unk = rep.get("unknown_lyrics") or []
            if unk:
                unk_words = [str(u.get("lyric", u)) for u in unk[:12]]
                job["logs"].append(f"⚠️ warble không nhận diện được {len(unk)} chữ: {', '.join(unk_words)}")
            else:
                job["logs"].append("✅ warble nhận diện 100% âm vị tiếng Việt (0 từ lạ)!")
            for ph_rep in (rep.get("phrases") or [])[:3]:
                job["logs"].append(
                    f"  🔊 Phrase {ph_rep.get('index')} [{ph_rep.get('start_ms',0)/1000:.1f}s]: "
                    f"{ph_rep.get('lyrics','')} → [{ph_rep.get('phonemes','')[:90]}]"
                )
        except Exception:
            sidecar = Path(str(vocal_wav) + ".render.json")
            if sidecar.is_file():
                try:
                    sc = json.loads(sidecar.read_text(encoding="utf-8"))
                    score_offset_ms = float(sc.get("score_offset_ms") or 0.0)
                except Exception:
                    pass

        comp_offset_ms = -int(round(score_offset_ms))
        job["logs"].append(f"⏱️ Đồng bộ nhịp warble: score_offset_ms={score_offset_ms:.1f}ms → bù {comp_offset_ms:+d}ms")

        # Xuất thêm MP3 nhẹ cho Vocal AI
        vocal_mp3 = job_dir / "vocal_ai_vi.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(vocal_wav), "-b:a", "256k", str(vocal_mp3)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        job["logs"].append("✅ DiffSinger đã hát xong Vocal tiếng Việt — đã xả RAM!")

        # 3. Tự động trộn với Beat gốc 100% nếu bật
        cover_mp3 = job_dir / "cover_ai_vi.mp3"
        has_cover = False
        if params.get("auto_mix", True) and beat_wav.is_file():
            job["stage"] = "3/3 Đang trộn Vocal AI vào Beat gốc 100%..."
            job["progress"] = 85
            await asyncio.to_thread(
                mix_audio_ffmpeg,
                beat_wav,
                vocal_wav,
                cover_mp3,
                float(params.get("vocal_db", 2.0)),
                float(params.get("beat_db", -1.5)),
                str(params.get("fx_preset", "clear")),
                comp_offset_ms,
                "mp3",
            )
            has_cover = True
            job["logs"].append("🎧 Đã trộn xong bản Cover AI hoàn chỉnh khớp Beat gốc!")

        elapsed = round(time.time() - started, 1)
        entry = {
            "id": job_id,
            "kind": "sing",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": f"🎤 AI Cover VI — {params.get('source_title', src_id)}",
            "source_id": src_id,
            "note_count": len(sing_notes),
            "shift": shift,
            "elapsed": elapsed,
            "vocal_wav_path": str(vocal_wav),
            "files": {
                "vocal_wav": f"/files/{job_id}/vocal_ai_vi.wav",
                "vocal_mp3": f"/files/{job_id}/vocal_ai_vi.mp3",
                "cover_mp3": f"/files/{job_id}/cover_ai_vi.mp3" if has_cover else "",
                "sing_ust": f"/files/{job_id}/sing_vi.ust",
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
        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s!")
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
    bank = find_warble_bank()
    return {
        "status": "ok",
        "game_ready": ckpt is not None and GAME_DIR.exists(),
        "game_model": ckpt.name if ckpt else None,
        "diffsinger_ready": bank is not None and shutil.which("warble") is not None,
        "diffsinger_bank": bank.name if bank else None,
        "languages": get_supported_game_languages(ckpt),
    }


@app.post("/api/sing")
async def start_sing(
    source_id: str = Form(...),
    source_title: str = Form(""),
    lyrics: str = Form(...),
    align_mode: str = Form("phrase"),
    transpose: str = Form("auto"),
    min_note_ms: int = Form(70),
    steps: int = Form(20),
    auto_mix: str = Form("1"),
    fx_preset: str = Form("warm"),
    vocal_db: float = Form(2.0),
    beat_db: float = Form(-1.5),
):
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lời tiếng Việt.")
    src_folder = OUT_DIR / Path(source_id.strip()).name
    if not (src_folder / "melody.mid").is_file():
        raise HTTPException(status_code=400, detail="Không tìm thấy gói MIDI đã chọn. Hãy chạy Bước 1 trước.")

    job_id = f"sing_{uuid.uuid4().hex[:8]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang chuẩn bị DiffSinger tiếng Việt...",
        "progress": 5,
        "logs": [],
        "result": None,
        "error": "",
    }
    params = {
        "source_id": Path(source_id.strip()).name,
        "source_title": source_title.strip() or source_id.strip(),
        "lyrics": lyrics,
        "align_mode": align_mode if align_mode in ("phrase", "linear") else "phrase",
        "transpose": transpose,
        "min_note_ms": min_note_ms,
        "steps": steps,
        "auto_mix": auto_mix in ("1", "true", "yes"),
        "fx_preset": fx_preset,
        "vocal_db": vocal_db,
        "beat_db": beat_db,
    }
    asyncio.create_task(run_sing_job(job_id, params))
    return {"job_id": job_id}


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

