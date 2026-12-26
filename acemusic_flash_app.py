import asyncio
import ctypes
import gc
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

WORK_DIR = Path("/content/acemusic_flash_studio")
UPLOAD_DIR = WORK_DIR / "uploads"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/acemusic_flash_webui")
REPO_DIR = Path("/content/ACE-Music-V1-Flash")
MODELS_DIR = Path("/content/acemusic_models")
SHEETSAGE_ROOT = MODELS_DIR / "sheetsage2"
HISSY_PATH = MODELS_DIR / "audio-encoder" / "hissyfilter" / "hissyfilter.safetensors"
ACEMUSIC_PYTHON = Path(os.environ.get("ACEMUSIC_VENV_PYTHON", "/content/acemusic_venv/bin/python"))
SHEETSAGE_PYTHON = Path(os.environ.get("SHEETSAGE_VENV_PYTHON", "/content/sheetsage2_venv/bin/python"))
RUNNER_SCRIPT = UI_DIR / "flash_runner.py"

for d in (UPLOAD_DIR, OUT_DIR, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ACE Music V1 Flash Studio (T4 + SheetSage2)")
app.mount("/files", StaticFiles(directory=str(OUT_DIR)), name="files")

HISTORY_FILE = OUT_DIR / "history.json"
JOBS: Dict[str, Dict[str, Any]] = {}


STYLE_PRESETS: Dict[str, str] = {
    "vi_ballad_male": (
        "Studio-quality emotional Vietnamese pop ballad, crystal-clear expressive male tenor-baritone lead vocal "
        "with natural breath and gentle vibrato, grand piano arpeggios, warm fingerpicked acoustic guitar, "
        "lush cinematic string orchestra swelling in chorus, warm deep bass, soft live ballad drums, "
        "clean modern mastering, rich stereo depth, sung in Vietnamese."
    ),
    "vi_husky_male": (
        "High-fidelity melancholic Vietnamese acoustic ballad, warm husky emotional male baritone voice "
        "close to microphone, rich steel-string acoustic guitar, resonant grand piano chords, soft cello, "
        "deep clean bass, subtle brush percussion, crisp studio vocal clarity, sung in Vietnamese."
    ),
    "vi_ballad_female": (
        "Studio-quality emotional Vietnamese pop ballad, clear sweet airy expressive female lead vocal "
        "with soulful dynamics, delicate grand piano, warm acoustic guitar, lush orchestral strings in chorus, "
        "soft warm bass and ballad drums, pristine vocal production, sung in Vietnamese."
    ),
    "vi_bolero_rock": (
        "Studio Vietnamese bolero power ballad, strong soaring emotional male vocals, "
        "clean electric guitar arpeggios in verses, rich soaring chorus with expressive strings and lead guitar, "
        "thick warm bass, punchy live ballad drums, clean studio mastering, sung in Vietnamese."
    ),
    "vi_acoustic_duet": (
        "Studio Vietnamese acoustic pop ballad duet, warm emotional male and female vocal harmony, "
        "nylon-string guitar, warm grand piano, expressive cello, gentle percussion, "
        "clean intimate studio recording, crisp Vietnamese pronunciation."
    ),
    "vi_lofi_chill": (
        "Studio Vietnamese indie pop ballad, soft smooth expressive vocals, "
        "warm Rhodes electric piano, mellow clean guitar, soft warm sub-bass, gentle groove drums, "
        "clean hi-fi late-night studio mix, sung in Vietnamese."
    ),
}


SAMPLING_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict": {
        "label": "Chặt chẽ · Bám lời & nhịp",
        "plan_temp": 0.35,
        "music_temp": 0.65,
        "music_top_k": 30,
        "music_top_p": 0.85,
        "music_penalty": 1.05,
        "music_window": 32,
    },
    "balanced": {
        "label": "Cân bằng · Tự nhiên",
        "plan_temp": 0.50,
        "music_temp": 0.78,
        "music_top_k": 50,
        "music_top_p": 0.90,
        "music_penalty": 1.08,
        "music_window": 40,
    },
    "creative": {
        "label": "Tự do · Mặc định gốc Flash",
        "plan_temp": 1.0,
        "music_temp": 1.0,
        "music_top_k": 100,
        "music_top_p": 0.95,
        "music_penalty": 1.20,
        "music_window": 50,
    },
}


FLASH_RUNNER_CODE = r'''"""Custom ACE Music V1 Flash runner exposing all studio quality & cover controls."""
import argparse
import json
import sys
from pathlib import Path

from acemusic.audio_output import committed_pcm, write_wav
from acemusic.backend import add_model_arguments, worker_commands
from acemusic.host.encoding import utf8_streams
from acemusic.host.logging_setup import configure, get_logger
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session
from acemusic.timeline import SAMPLE_RATE

log = get_logger("flash_runner")


def main():
    utf8_streams()
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--abc", action="store_true")
    parser.add_argument("--score", type=Path)
    parser.add_argument("--language", default="vi")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--sampler", default="ab3", choices=("ab3", "midpoint", "euler"))
    parser.add_argument("--hissyfilter", type=float, default=1.0)
    parser.add_argument("--score-semitones", type=int, default=0)
    parser.add_argument("--score-octaves", type=int, default=0)
    parser.add_argument("--lock-caption", action="store_true")
    parser.add_argument("--lm-dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument("--plan-temp", type=float, default=0.35)
    parser.add_argument("--music-temp", type=float, default=0.65)
    parser.add_argument("--music-top-k", type=int, default=30)
    parser.add_argument("--music-top-p", type=float, default=0.85)
    parser.add_argument("--music-penalty", type=float, default=1.05)
    parser.add_argument("--music-window", type=int, default=32)
    args = parser.parse_args()

    configure("cli")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    max_dur = args.max_duration
    if max_dur is None and args.duration is not None and args.duration > 0:
        max_dur = min(600.0, float(args.duration) + 2.0)

    opt_dict = dict(
        caption=args.caption,
        lyrics=args.lyrics,
        seed=args.seed,
        duration=args.duration,
        max_duration=max_dur,
        abc=args.abc,
        music=True,
        score=args.score.read_text(encoding="utf-8") if args.score else None,
        language=args.language or None,
        steps=args.steps,
        sampler=args.sampler,
        cfg_scale=1.0,
        fixed_window=True,
        streaming=True,
        hissyfilter=args.hissyfilter if args.hissyfilter > 0 else 0.0,
        score_semitones=args.score_semitones,
        score_octaves=args.score_octaves,
        sampling={
            "plan": {
                "temperature": args.plan_temp,
                "top_k": 20,
                "top_p": 0.85,
                "penalty": 1.0,
                "window": 0,
            },
            "music": {
                "temperature": args.music_temp,
                "top_k": args.music_top_k,
                "top_p": args.music_top_p,
                "penalty": args.music_penalty,
                "window": args.music_window,
            },
        },
    )
    if args.lock_caption:
        opt_dict["plan_caption"] = args.caption
        opt_dict["plan_caption_prompt"] = True

    options = validate_options(opt_dict)
    session = Session(root, options)
    ms = options["sampling"]["music"]
    log.info(
        "session {} | lang={} | sampler={} steps={} | hissyfilter={} | lm={} ({}) | music(T={} k={} p={} pen={}/w{})",
        session.id,
        options.get("language"),
        options.get("sampler"),
        options.get("steps"),
        options.get("hissyfilter", 0.0),
        args.lm_backend,
        args.lm_dtype,
        ms["temperature"],
        ms["top_k"],
        ms["top_p"],
        ms["penalty"],
        ms["window"],
    )

    cmds = worker_commands(args)
    # Truyền chính xác --dtype cho lm_transformers / lm_nanovllm
    lm_cmd = list(cmds["lm"])
    if any("lm_transformers" in x or "lm_nanovllm" in x for x in lm_cmd):
        if "--dtype" not in lm_cmd:
            lm_cmd.extend(["--dtype", args.lm_dtype])
        cmds["lm"] = lm_cmd

    pipeline = Pipeline(cmds, session.directory / "logs", staged=args.staged, quiet=False)
    try:
        pipeline.run(session)
    finally:
        pipeline.close()

    if session.status != "complete":
        error = next((ev["message"] for ev in reversed(session.events) if ev["event"] == "error"), "")
        raise RuntimeError(f"generation {session.status}: {error} (logs: {session.directory})")

    audio = committed_pcm(session.pcm)
    if not len(audio):
        raise ValueError("empty generated audio")
    gain = write_wav(audio, session.directory / "music.wav")
    log.success(
        "saved {} | {} tokens, {:.1f}s (48kHz stereo)",
        session.directory / "music.wav",
        len(session.state["music_tokens"]),
        len(audio) / SAMPLE_RATE,
    )
    print(
        json.dumps(
            dict(
                session=str(session.directory),
                music_tokens=len(session.state["music_tokens"]),
                samples=len(audio),
                wav_gain=gain,
                plan=session.state.get("plan") or {},
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def ensure_runner_script() -> Path:
    RUNNER_SCRIPT.write_text(FLASH_RUNNER_CODE, encoding="utf-8")
    return RUNNER_SCRIPT


def ensure_hissyfilter_installed(log_list: List[str]) -> bool:
    if HISSY_PATH.is_file() and HISSY_PATH.stat().st_size > 100_000:
        return True
    try:
        HISSY_PATH.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/resolve/main/hissyfilter.safetensors"
        log_list.append("⬇️ Đang tải bộ lọc khử rè chính chủ Hissyfilter (952 KB)...")
        r = subprocess.run(
            ["curl", "-fsSL", "-o", str(HISSY_PATH), url],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode == 0 and HISSY_PATH.is_file() and HISSY_PATH.stat().st_size > 100_000:
            # Vá autocast bfloat16 -> float16 cho T4 trong hissyfilter.py nếu chưa vá
            hf_py = REPO_DIR / "acemusic" / "backend" / "pytorch" / "hissyfilter.py"
            if hf_py.is_file():
                s = hf_py.read_text(encoding="utf-8")
                old = 'with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):'
                new = 'with torch.autocast("cuda", dtype=(torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16), enabled=x.is_cuda):'
                if old in s:
                    hf_py.write_text(s.replace(old, new, 1), encoding="utf-8")
            log_list.append("✅ Đã cài đặt xong Hissyfilter (khử rè & làm mượt giọng 48kHz)!")
            return True
    except Exception as e:
        log_list.append(f"⚠️ Không tải được Hissyfilter ({e}), chạy không lọc rè.")
    return False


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


def probe_audio_duration(path: Path) -> float:
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if r.returncode == 0 and r.stdout.strip():
            val = float(r.stdout.strip())
            if val > 0:
                return round(val, 1)
    except Exception:
        pass
    return 0.0


def validate_audio_file(path: Path) -> float:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("File tải lên bị rỗng (0 byte). Hãy chọn file âm thanh hợp lệ (.mp3, .wav, .m4a, .flac).")
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r.returncode != 0 or "audio" not in (r.stdout or "").lower():
        raise ValueError("File không chứa luồng âm thanh hợp lệ (hãy chọn .mp3, .wav, .m4a, .flac, .ogg).")
    return probe_audio_duration(path)


def _extract_voice_name(line: str) -> Optional[str]:
    s = line.strip()
    m = re.match(r"^\[?V:\s*([^\s\]]+)", s, re.I)
    return m.group(1).strip().lower() if m else None


def _abc_bar_rest_token(abc_text: str) -> str:
    """Tính ký hiệu nghỉ tròn ô nhịp (vd z8 cho M:4/4 L:1/8)."""
    m_m = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc_text, re.M)
    m_num, m_den = (int(m_m.group(1)), int(m_m.group(2))) if m_m else (4, 4)
    m_l = re.search(r"^L:\s*(\d+)/(\d+)\s*$", abc_text, re.M)
    l_num, l_den = (int(m_l.group(1)), int(m_l.group(2))) if m_l else (1, 8)
    units = int(round((m_num / max(1, m_den)) / (l_num / max(1, l_den))))
    units = max(1, units)
    return f"z{units}" if units > 1 else "z"


def parse_abc_info(abc_text: str) -> Dict[str, Any]:
    bpm = 100.0
    m_q = re.search(r"^Q:\s*(?:(\d+)/(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$", abc_text, re.M)
    if m_q:
        bpm = float(m_q.group(3)) * (4 * int(m_q.group(1)) / int(m_q.group(2)) if m_q.group(1) else 1.0)
    beats = 4.0
    m_m = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc_text, re.M)
    if m_m:
        beats = float(m_m.group(1)) * (4.0 / float(m_m.group(2)))
    key = ""
    m_k = re.search(r"^K:\s*([^\n]+)$", abc_text, re.M)
    if m_k:
        key = m_k.group(1).strip()
    sec_per_bar = beats * (60.0 / max(30.0, bpm))

    lines = abc_text.splitlines()
    v1_bars: List[str] = []
    cur_voice = "vocal"
    in_body = False
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("%"):
            continue
        vname = _extract_voice_name(s)
        if vname is not None:
            cur_voice = vname
            # Trường hợp inline [V:Vocal] note1 | note2 |
            if s.startswith("[V:") and "]" in s:
                rest = s.split("]", 1)[1].strip()
                if in_body and cur_voice in ("1", "vocal") and "|" in rest:
                    v1_bars.extend([b.strip() for b in rest.split("|") if b.strip()])
            continue
        if re.match(r"^[A-Za-z]:", s):
            if s.startswith("K:"):
                in_body = True
            continue
        if in_body and cur_voice in ("1", "vocal") and "|" in s:
            parts = [b.strip() for b in s.split("|") if b.strip()]
            v1_bars.extend(parts)

    leading_rest_bars = 0
    for bar in v1_bars:
        no_chords = re.sub(r'"[^"]*"', "", bar)
        if re.fullmatch(r"[\szZxX0-9/:\[\]\(\)\-\s]+", no_chords) and not re.search(r"[a-gA-G]", no_chords):
            leading_rest_bars += 1
        else:
            break

    return {
        "bpm": round(bpm, 1),
        "beats": beats,
        "key": key,
        "sec_per_bar": sec_per_bar,
        "v1_bars": len(v1_bars),
        "leading_rest_bars": leading_rest_bars,
        "intro_sec": round(leading_rest_bars * sec_per_bar, 1),
    }


def process_abc_for_cover(
    abc_text: str,
    *,
    strip_chords: bool = False,
    strip_ins: bool = False,
    target_duration: Optional[float] = None,
    source_duration: float = 0.0,
) -> Tuple[str, Dict[str, Any]]:
    """Cắt ABC khớp thời lượng, tùy chọn xóa bè nhạc cụ V:Ins (thay bằng nghỉ) và bỏ hợp âm để AI tuân style."""
    info = parse_abc_info(abc_text)
    out_text = abc_text
    rest_tok = _abc_bar_rest_token(abc_text)

    # 1. Cắt ABC đúng số ô nhịp nếu người dùng chọn test thời lượng ngắn hơn bài gốc (>= 15s ngắn hơn)
    if (
        target_duration is not None
        and target_duration >= 20
        and source_duration > target_duration + 15
        and info["sec_per_bar"] > 0
        and info["v1_bars"] > 8
    ):
        keep_bars = max(4, int(round(target_duration / info["sec_per_bar"])))
        if keep_bars < info["v1_bars"]:
            lines = out_text.splitlines()
            new_lines: List[str] = []
            bars_by_voice: Dict[str, int] = {}
            cur_voice = "vocal"
            in_body = False
            for ln in lines:
                s = ln.strip()
                vname = _extract_voice_name(s)
                if vname is not None and not (s.startswith("[V:") and "]" in s and "|" in s.split("]", 1)[1]):
                    cur_voice = vname
                    new_lines.append(ln)
                    continue
                if not s or (re.match(r"^[A-Za-z]:", s) and vname is None) or s.startswith("%"):
                    if s.startswith("K:"):
                        in_body = True
                    new_lines.append(ln)
                    continue
                prefix = ""
                body = ln
                if vname is not None and s.startswith("[V:") and "]" in s:
                    cur_voice = vname
                    idx_r = ln.index("]") + 1
                    prefix = ln[:idx_r] + " "
                    body = ln[idx_r:]
                if in_body and "|" in body:
                    seen = bars_by_voice.get(cur_voice, 0)
                    if seen >= keep_bars:
                        continue
                    segs = [seg for seg in body.split("|") if seg.strip()]
                    need = keep_bars - seen
                    if len(segs) <= need:
                        new_lines.append(ln)
                        bars_by_voice[cur_voice] = seen + len(segs)
                    else:
                        trimmed = prefix + "|".join(segs[:need]) + "|]"
                        new_lines.append(trimmed)
                        bars_by_voice[cur_voice] = keep_bars
                else:
                    new_lines.append(ln)
            out_text = "\n".join(new_lines)
            info["trimmed_bars"] = keep_bars

    # 2. Xóa nốt trong bè nhạc cụ V:Ins (thay bằng ô nghỉ z chuẩn nhịp) để V1 Flash tuân 100% style bạn chọn
    if strip_ins:
        cleaned_lines = []
        in_body = False
        cur_voice = "vocal"
        for ln in out_text.splitlines():
            s = ln.strip()
            vname = _extract_voice_name(s)
            if vname is not None and not (s.startswith("[V:") and "]" in s and "|" in s.split("]", 1)[1]):
                cur_voice = vname
                cleaned_lines.append(ln)
                continue
            if s.startswith("K:"):
                in_body = True
                cleaned_lines.append(ln)
                continue
            prefix = ""
            body = ln
            if vname is not None and s.startswith("[V:") and "]" in s:
                cur_voice = vname
                idx_r = ln.index("]") + 1
                prefix = ln[:idx_r] + " "
                body = ln[idx_r:]
            if in_body and cur_voice in ("ins", "2", "instrumental") and "|" in body:
                # Giữ nguyên số lượng ô nhịp & vạch nhịp cuối, thay nốt nhạc cụ bằng nghỉ z
                end_bar = "|]" if body.rstrip().endswith("|]") else "||" if body.rstrip().endswith("||") else "|"
                n_bars = len([seg for seg in body.replace("|]", "|").replace("||", "|").split("|") if seg.strip()])
                if n_bars > 0:
                    cleaned_lines.append(prefix + " | ".join([rest_tok] * n_bars) + " " + end_bar)
                else:
                    cleaned_lines.append(ln)
            else:
                cleaned_lines.append(ln)
        out_text = "\n".join(cleaned_lines)
        info["ins_stripped"] = True

    # 3. Bỏ ký hiệu hợp âm "..." nếu chọn phối mới tự do
    if strip_chords:
        cleaned_lines = []
        in_body = False
        for ln in out_text.splitlines():
            s = ln.strip()
            if s.startswith("K:"):
                in_body = True
                cleaned_lines.append(ln)
            elif in_body and not re.match(r"^[A-Za-z]:", s) and not s.startswith("%"):
                cleaned_lines.append(re.sub(r'"[^"]*"', "", ln))
            else:
                cleaned_lines.append(ln)
        out_text = "\n".join(cleaned_lines)
        info["chords_stripped"] = True

    return out_text.strip() + "\n", info


def format_caption(preset_key: str, custom_prompt: str, is_vietnamese: bool = True) -> str:
    custom = (custom_prompt or "").strip()
    base = STYLE_PRESETS.get(preset_key, STYLE_PRESETS["vi_ballad_male"])
    if custom:
        cap = custom if preset_key == "custom" else f"{base} {custom}"
    else:
        cap = base
    if is_vietnamese and "vietnam" not in cap.lower():
        cap = f"{cap} Sung in Vietnamese with clear natural pronunciation."
    return cap[:950]


def normalize_lyrics_text(
    raw_lyrics: str,
    add_intro_tag: bool = False,
    default_section_tag: str = "",
) -> str:
    lines = [ln.strip() for ln in (raw_lyrics or "").splitlines()]
    # Gọn các dòng trống thừa liên tiếp để LM đọc mạch câu rõ ràng hơn
    compact: List[str] = []
    for ln in lines:
        if not ln:
            if compact and compact[-1] != "":
                compact.append("")
        else:
            compact.append(ln)
    cleaned = "\n".join(compact).strip()
    if default_section_tag and cleaned and not re.match(r"^\[[^\]]+\]", cleaned):
        tag = default_section_tag.strip()
        if not tag.startswith("["):
            tag = f"[{tag}]"
        cleaned = f"{tag}\n{cleaned}"
    if add_intro_tag and cleaned and not re.match(r"^\[(?:intro|instrumental)\b", cleaned, re.I):
        cleaned = "[Intro]\n\n" + cleaned
    if len(cleaned) > 3300:
        cleaned = cleaned[:3300].rsplit("\n", 1)[0]
    return cleaned


def count_lyric_words(lyrics: str) -> int:
    """Đếm số âm tiết/từ hát thực tế (bỏ các thẻ [Verse], [Chorus]...)."""
    body = re.sub(r"\[[^\]]*\]", " ", lyrics or "")
    return len(re.findall(r"[^\W\d_]+", body, flags=re.UNICODE))


def convert_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-b:a", "320k", str(mp3_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


async def run_subprocess_streaming(
    cmd: List[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    log_list: List[str],
    progress_cb=None,
) -> Tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    lines: List[str] = []
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip()
        if not line:
            continue
        lines.append(line)
        if any(
            k in line.lower()
            for k in (
                "stage ",
                "prefilled",
                "window",
                "saved ",
                "plan",
                "abc",
                "music",
                "dit",
                "decoder",
                "hissy",
                "error",
                "traceback",
                "oom",
                "out of memory",
                "ace music",
                "session ",
                "loading",
                "releasing",
            )
        ):
            log_list.append(line[-260:])
            if len(log_list) > 140:
                del log_list[:-140]
        if progress_cb is not None:
            progress_cb(line)
    rc = await proc.wait()
    return rc, "\n".join(lines[-80:])


def parse_generate_json(output_tail: str) -> Optional[Dict[str, Any]]:
    for ln in reversed(output_tail.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}") and '"session"' in s:
            try:
                return json.loads(s)
            except Exception:
                pass
    return None


def make_acemusic_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # --staged đã xả hoàn toàn LM trước khi nạp DiT+Decoder -> dùng toàn bộ 14.5GB VRAM T4
    env["ACEMUSIC_LOW_VRAM"] = "0"
    env["ACEMUSIC_PARK_ENCODERS"] = "1"
    env["ACEMUSIC_AUDIO_VRAM_GIB"] = "12"
    env["ACEMUSIC_COMPILE"] = "0"
    env["ACEMUSIC_PIN_ENCODERS"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    return env


async def run_sheetsage2_transcribe(
    audio_path: Path,
    job_dir: Path,
    melody_only: bool,
    job: Dict[str, Any],
) -> Tuple[Path, str, float]:
    runner = REPO_DIR / "acemusic" / "cover" / "sheetsage2_runner.py"
    if not runner.is_file():
        raise RuntimeError(f"Không tìm thấy {runner}. Hãy chạy lại cell cài đặt.")
    if not SHEETSAGE_PYTHON.is_file():
        raise RuntimeError(f"Chưa cài môi trường SheetSage2 tại {SHEETSAGE_PYTHON}.")
    if not (SHEETSAGE_ROOT / "SheetSage2" / "model.safetensors").is_file():
        raise RuntimeError("Chưa tải model SheetSage2 trong /content/acemusic_models/sheetsage2.")

    ss_out = job_dir / "sheetsage2"
    ss_out.mkdir(parents=True, exist_ok=True)
    res_json = job_dir / "sheetsage2_result.json"

    cmd = [
        str(SHEETSAGE_PYTHON),
        str(runner),
        "--root",
        str(SHEETSAGE_ROOT),
        "--audio",
        str(audio_path),
        "--out",
        str(ss_out),
        "--result",
        str(res_json),
    ]
    if melody_only:
        cmd.append("--melody-only")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    job["logs"].append(
        f"▶️ [{time.strftime('%H:%M:%S')}] Chạy SheetSage2 chép giai điệu & hợp âm ABC "
        f"({'Chỉ giai điệu' if melody_only else 'Giai điệu + Hợp âm'})..."
    )

    def _cb(line: str):
        m = re.search(r"Window\s+(\d+)/(\d+)", line)
        if m:
            w, tot = int(m.group(1)), max(1, int(m.group(2)))
            job["progress"] = min(38, 10 + int(28 * w / tot))

    rc, tail = await run_subprocess_streaming(cmd, env=env, log_list=job["logs"], progress_cb=_cb)
    if rc != 0 or not res_json.is_file():
        raise RuntimeError(f"SheetSage2 lỗi (code {rc}):\n{tail[-1400:]}")

    data = json.loads(res_json.read_text(encoding="utf-8"))
    abc_text = (data.get("abc") or "").strip()
    if not abc_text:
        err = data.get("abc_error") or "SheetSage2 không xuất được bản nhạc ABC."
        raise RuntimeError(f"SheetSage2 lỗi: {err}")

    abc_path = job_dir / "score.abc"
    abc_path.write_text(abc_text + "\n", encoding="utf-8")
    sec = float(data.get("seconds") or probe_audio_duration(audio_path))
    job["logs"].append(
        f"✅ SheetSage2 xong trong {data.get('transcribe_seconds', '?')}s "
        f"(thời lượng={sec:.1f}s, độ dài ABC={len(abc_text)} ký tự) — đã xả VRAM!"
    )
    return abc_path, abc_text, sec


async def invoke_acemusic_generate(
    *,
    job_dir: Path,
    caption: str,
    lyrics: str,
    duration: Optional[float],
    seed: Optional[int],
    score_path: Optional[Path],
    use_abc: bool,
    lm_mode: str,
    dit_steps: int,
    sampler: str,
    hissy_strength: float,
    score_octaves: int,
    lock_caption: bool,
    sampling_preset: str = "strict",
    job: Dict[str, Any],
) -> Tuple[Path, Dict[str, Any]]:
    if not ACEMUSIC_PYTHON.is_file():
        raise RuntimeError(f"Chưa cài môi trường ACE Music V1 Flash tại {ACEMUSIC_PYTHON}.")
    if not (MODELS_DIR / "lm" / "config.json").is_file():
        raise RuntimeError("Chưa tải weights ACE-Music-V1-Flash trong /content/acemusic_models.")

    runner_path = ensure_runner_script()
    eff_hissy = 0.0
    if hissy_strength > 0:
        if await asyncio.to_thread(ensure_hissyfilter_installed, job["logs"]):
            eff_hissy = hissy_strength

    sp = SAMPLING_PRESETS.get(sampling_preset, SAMPLING_PRESETS["strict"])

    def build_cmd(backend_choice: str) -> List[str]:
        runs_dir = job_dir / "flash_runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ACEMUSIC_PYTHON),
            str(runner_path),
            "--models",
            str(MODELS_DIR),
            "--backend",
            "pytorch",
            "--staged",
            "--caption",
            caption,
            "--lyrics",
            lyrics,
            "--language",
            "vi",
            "--steps",
            str(dit_steps),
            "--sampler",
            sampler,
            "--hissyfilter",
            str(eff_hissy),
            "--score-octaves",
            str(score_octaves),
            "--plan-temp",
            str(sp["plan_temp"]),
            "--music-temp",
            str(sp["music_temp"]),
            "--music-top-k",
            str(sp["music_top_k"]),
            "--music-top-p",
            str(sp["music_top_p"]),
            "--music-penalty",
            str(sp["music_penalty"]),
            "--music-window",
            str(sp["music_window"]),
            "--out",
            str(runs_dir),
        ]
        if lock_caption:
            cmd.append("--lock-caption")

        if backend_choice == "transformers_bf16":
            cmd += ["--lm-backend", "transformers", "--lm-dtype", "bfloat16"]
        elif backend_choice == "transformers_fp16":
            cmd += ["--lm-backend", "transformers", "--lm-dtype", "float16"]
        elif backend_choice == "nanovllm_8":
            cmd += ["--lm-backend", "nanovllm", "--bits", "8", "--lm-dtype", "float16"]
        elif backend_choice == "nanovllm_4":
            cmd += ["--lm-backend", "nanovllm", "--bits", "4", "--lm-dtype", "float16"]
        else:
            cmd += ["--lm-backend", "transformers", "--lm-dtype", "bfloat16"]

        if duration is not None and duration >= 2.0:
            d_val = round(min(600.0, float(duration)), 1)
            cmd += ["--duration", str(d_val), "--max-duration", str(round(min(600.0, d_val + 2.0), 1))]
        if seed is not None and seed >= 0:
            cmd += ["--seed", str(seed)]
        if score_path is not None and score_path.is_file():
            cmd += ["--score", str(score_path)]
        elif use_abc:
            cmd.append("--abc")
        return cmd

    job["logs"].append(
        f"🎯 Chế độ bám lời/nhịp: {sp['label']} "
        f"(T={sp['music_temp']}, top_k={sp['music_top_k']}, top_p={sp['music_top_p']}, pen={sp['music_penalty']})"
    )
    if duration is not None and duration >= 2.0:
        max_toks = int(round((min(600.0, float(duration)) + 2.0) * 25))
        job["logs"].append(f"🔒 Khóa cứng thời lượng: {duration:.1f}s (trần tối đa ~{max_toks} token, không thể chạy tràn)")

    env = make_acemusic_env()

    def _progress_cb(line: str):
        lo = line.lower()
        if "stage plan" in lo:
            job["stage"] = "AI đang lập kế hoạch bài hát (BPM/Tone/Tiếng Việt)..."
            job["progress"] = max(job["progress"], 45)
        elif "stage abc" in lo:
            job["stage"] = "AI đang soạn bản nhạc ABC..."
            job["progress"] = max(job["progress"], 52)
        elif "stage music" in lo:
            job["stage"] = "AI đang sáng tác & hát giai điệu (LM 25 tok/s)..."
            job["progress"] = max(job["progress"], 60)
        elif "releasing the language model" in lo:
            job["stage"] = f"Xong LM → DiT ({dit_steps} bước) + Decoder 48kHz + Hissyfilter..."
            job["progress"] = max(job["progress"], 78)
        elif "saved " in lo and "music.wav" in lo:
            job["stage"] = "Đang hoàn tất file âm thanh 48kHz..."
            job["progress"] = max(job["progress"], 92)

    modes_to_try = [lm_mode]
    if lm_mode.startswith("nanovllm"):
        modes_to_try.append("transformers_bf16")

    last_tail = ""
    for attempt_idx, mode in enumerate(modes_to_try):
        label = {
            "transformers_bf16": "Transformers BF16 (Chuẩn gốc · Giọng & cấu trúc tốt nhất)",
            "transformers_fp16": "Transformers FP16",
            "nanovllm_8": "NanoVLLM 8-bit FP16",
            "nanovllm_4": "NanoVLLM 4-bit FP16",
        }.get(mode, mode)
        job["logs"].append(
            f"▶️ [{time.strftime('%H:%M:%S')}] Chạy ACE Music V1 Flash ({label} | DiT {sampler} {dit_steps} bước | Hissyfilter={eff_hissy})..."
        )
        cmd = build_cmd(mode)
        rc, tail = await run_subprocess_streaming(cmd, cwd=REPO_DIR, env=env, log_list=job["logs"], progress_cb=_progress_cb)
        last_tail = tail
        if rc == 0:
            meta = parse_generate_json(tail) or {}
            wav_path: Optional[Path] = None
            if meta.get("session"):
                cand = Path(meta["session"]) / "music.wav"
                if cand.is_file():
                    wav_path = cand
            if wav_path is None:
                found = sorted((job_dir / "flash_runs").rglob("music.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
                if found:
                    wav_path = found[0]
            if wav_path is not None:
                return wav_path, meta
        if attempt_idx + 1 < len(modes_to_try):
            reason = " | ".join(ln.strip() for ln in tail.splitlines()[-4:] if ln.strip())[-260:]
            job["logs"].append(
                f"⚠️ {label} lỗi (code {rc}: {reason}) → tự động chuyển sang Transformers BF16 chuẩn gốc..."
            )
            free_memory()

    raise RuntimeError(f"ACE Music V1 Flash thất bại:\n{last_tail[-1800:]}")


async def run_music_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    job_dir = OUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        mode = params["mode"]
        caption = format_caption(params["style_preset"], params.get("custom_prompt", ""), is_vietnamese=True)
        raw_lyrics = (params.get("lyrics") or "").strip()
        if not raw_lyrics:
            raise RuntimeError("Vui lòng nhập lời tiếng Việt!")

        score_path: Optional[Path] = None
        abc_text = ""
        detected_dur = 0.0
        title = params.get("title") or ("Cover tiếng Việt" if mode == "cover" else "Bài hát mới (V1 Flash)")
        melody_only = bool(params.get("melody_only", False))

        if mode == "cover":
            reuse_id = (params.get("reuse_abc_id") or "").strip()
            custom_abc = (params.get("custom_abc") or "").strip()
            if custom_abc:
                abc_text = custom_abc
                detected_dur = float(params.get("source_duration") or 0.0)
                job["logs"].append(f"🎼 Dùng bản nhạc ABC thủ công ({len(abc_text)} ký tự)!")
                job["progress"] = 38
            elif reuse_id:
                src_abc = OUT_DIR / Path(reuse_id).name / "score.abc"
                if not src_abc.is_file():
                    raise RuntimeError(f"Không tìm thấy bản nhạc score.abc trong gói '{reuse_id}'.")
                abc_text = src_abc.read_text(encoding="utf-8")
                detected_dur = float(params.get("source_duration") or 0.0)
                job["logs"].append(f"♻️ Tái sử dụng bản nhạc ABC từ gói {reuse_id} ({len(abc_text)} ký tự) — 0s chờ!")
                job["progress"] = 38
            else:
                src_audio = Path(params["src_path"])
                job["stage"] = "1/3 SheetSage2 đang chép giai điệu & hợp âm bài gốc..."
                job["progress"] = 10
                _, abc_text, detected_dur = await run_sheetsage2_transcribe(
                    src_audio, job_dir, melody_only, job
                )
        else:
            job["progress"] = 20

        # Resolve target duration
        dur_choice = str(params.get("duration_choice", "auto"))
        target_dur: Optional[float] = None
        if dur_choice == "auto":
            if detected_dur > 10:
                target_dur = detected_dur
        elif dur_choice == "model":
            target_dur = None
        else:
            try:
                v = float(dur_choice)
                if v >= 15:
                    target_dur = v
            except Exception:
                target_dur = detected_dur if detected_dur > 10 else None

        # Xử lý thông minh bản nhạc ABC: chẩn đoán cấu trúc, cắt khớp thời lượng, tùy chọn bỏ hợp âm & tự thêm [Intro]
        add_intro = False
        if mode == "cover" and abc_text:
            proc_abc, abc_info = process_abc_for_cover(
                abc_text,
                strip_chords=melody_only,
                strip_ins=melody_only,
                target_duration=target_dur,
                source_duration=detected_dur,
            )
            score_path = job_dir / "score.abc"
            score_path.write_text(proc_abc, encoding="utf-8")
            abc_text = proc_abc
            if abc_info["leading_rest_bars"] >= 3:
                add_intro = True
            notes_str = (
                f"🎼 Phân tích ABC: Tone={abc_info['key'] or '?'} · BPM={abc_info['bpm']} · "
                f"{abc_info['v1_bars']} ô nhịp vocal · Intro không lời={abc_info['intro_sec']}s ({abc_info['leading_rest_bars']} ô)"
            )
            if abc_info.get("trimmed_bars"):
                notes_str += f" → đã cắt gọn còn {abc_info['trimmed_bars']} ô nhịp khớp {int(target_dur or 0)}s"
            if abc_info.get("ins_stripped"):
                notes_str += " · đã xóa bè nhạc cụ V:Ins"
            if abc_info.get("chords_stripped"):
                notes_str += " · bỏ hợp âm cứng để AI tuân style hơn"
            job["logs"].append(notes_str)
            if add_intro:
                job["logs"].append("💡 Tự động chèn thẻ [Intro] đầu lời để không hát đè lên đoạn nhạc dạo đầu!")

        lyrics = normalize_lyrics_text(raw_lyrics, add_intro_tag=add_intro)

        seed_raw = str(params.get("seed_choice", "random"))
        seed_val: Optional[int] = None
        if seed_raw != "random":
            try:
                seed_val = int(seed_raw)
            except Exception:
                seed_val = None

        job["stage"] = "2/3 ACE Music V1 Flash đang hát & phối khí 48kHz..."
        job["progress"] = max(job["progress"], 42)
        job["logs"].append(
            f"📝 Khóa ngôn ngữ: vi | Thời lượng: {f'{target_dur:.0f}s' if target_dur else 'AI tự tính theo lời'}"
        )

        wav_src, meta = await invoke_acemusic_generate(
            job_dir=job_dir,
            caption=caption,
            lyrics=lyrics,
            duration=target_dur,
            seed=seed_val,
            score_path=score_path,
            use_abc=bool(params.get("use_abc", True)),
            lm_mode=str(params.get("lm_mode", "transformers_bf16")),
            dit_steps=int(params.get("dit_steps", 32)),
            sampler=str(params.get("sampler", "ab3")),
            hissy_strength=float(params.get("hissyfilter", 1.0)),
            score_octaves=int(params.get("score_octaves", 0)),
            lock_caption=True,
            sampling_preset=str(params.get("sampling_preset", "strict")),
            job=job,
        )

        if meta.get("plan"):
            p = meta["plan"]
            if isinstance(p, dict):
                job["logs"].append(
                    f"📋 Kế hoạch AI: lang={p.get('language')} · BPM={p.get('bpm')} · key={p.get('keyscale')} · dur={p.get('duration')}s"
                )
            elif isinstance(p, str):
                def _grab(k: str) -> str:
                    m = re.search(rf"^{k}:\s*([^\n]+)", p, re.M)
                    return m.group(1).strip() if m else "?"
                job["logs"].append(
                    f"📋 Kế hoạch AI: lang={_grab('language')} · BPM={_grab('bpm')} · key={_grab('keyscale')} · dur={_grab('duration')}s"
                )

        job["stage"] = "3/3 Xuất file WAV 48kHz & MP3 320kbps..."
        job["progress"] = 94
        out_wav = job_dir / "cover_48k.wav"
        out_mp3 = job_dir / "cover_320k.mp3"
        shutil.copy2(wav_src, out_wav)
        await asyncio.to_thread(convert_wav_to_mp3, out_wav, out_mp3)

        if score_path is None:
            session_dir = wav_src.parent
            ev_file = session_dir / "events.jsonl"
            if ev_file.is_file():
                try:
                    for ln in ev_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                        ev = json.loads(ln)
                        if ev.get("stage") == "abc" and ev.get("text"):
                            abc_text = str(ev["text"])
                    if abc_text.strip():
                        score_path = job_dir / "score.abc"
                        score_path.write_text(abc_text.strip() + "\n", encoding="utf-8")
                except Exception:
                    pass

        shutil.rmtree(job_dir / "flash_runs", ignore_errors=True)
        out_dur = probe_audio_duration(out_mp3)
        elapsed = round(time.time() - started, 1)

        entry = {
            "id": job_id,
            "kind": mode,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": title,
            "duration": out_dur,
            "source_duration": detected_dur or out_dur,
            "elapsed": elapsed,
            "caption": caption,
            "lyrics": raw_lyrics,
            "has_abc": bool(score_path and score_path.is_file()),
            "abc_preview": abc_text[:1500] if abc_text else "",
            "files": {
                "mp3": f"/files/{job_id}/cover_320k.mp3",
                "wav": f"/files/{job_id}/cover_48k.wav",
                "abc": f"/files/{job_id}/score.abc" if (score_path and score_path.is_file()) else "",
            },
        }
        hist = load_history()
        hist.insert(0, entry)
        save_history(hist[:50])

        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s! Thời lượng bài hát: {out_dur:.1f}s (48kHz Stereo)")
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
def index() -> HTMLResponse:
    html_path = UI_DIR / "index.html"
    if not html_path.is_file():
        return HTMLResponse("<h3>Missing index.html</h3>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> JSONResponse:
    gpu_name = "CPU"
    vram_free = 0.0
    vram_total = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            vram_free = round(free_b / 1024**3, 2)
            vram_total = round(total_b / 1024**3, 2)
    except Exception:
        pass
    return JSONResponse(
        {
            "ok": True,
            "gpu": gpu_name,
            "vram_free_gb": vram_free,
            "vram_total_gb": vram_total,
            "flash_ready": (MODELS_DIR / "lm" / "config.json").is_file() and (MODELS_DIR / "dit" / "config.json").is_file(),
            "sheetsage2_ready": (SHEETSAGE_ROOT / "SheetSage2" / "model.safetensors").is_file(),
            "hissyfilter_ready": HISSY_PATH.is_file(),
        }
    )


@app.post("/api/free")
def api_free() -> JSONResponse:
    free_memory()
    return JSONResponse({"ok": True, "message": "Đã xả RAM & VRAM!"})


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> JSONResponse:
    orig = file.filename or "audio.mp3"
    ext = Path(orig).suffix.lower() or ".mp3"
    if ext in (".mid", ".midi", ".ust", ".txt", ".abc"):
        raise HTTPException(status_code=400, detail="Vui lòng chọn file âm thanh (.mp3, .wav, .m4a, .flac), không chọn file MIDI/text.")
    uid = uuid.uuid4().hex[:10]
    dst = UPLOAD_DIR / f"{uid}{ext}"
    total = 0
    with dst.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    try:
        dur = await asyncio.to_thread(validate_audio_file, dst)
    except ValueError as e:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    return JSONResponse({"ok": True, "path": str(dst), "name": orig, "size_bytes": total, "duration": dur})


@app.post("/api/generate")
async def api_generate(
    mode: str = Form("cover"),
    src_path: str = Form(""),
    title: str = Form(""),
    reuse_abc_id: str = Form(""),
    custom_abc: str = Form(""),
    source_duration: float = Form(0.0),
    melody_only: str = Form("false"),
    style_preset: str = Form("vi_ballad_male"),
    custom_prompt: str = Form(""),
    lyrics: str = Form(""),
    duration_choice: str = Form("auto"),
    lm_mode: str = Form("transformers_bf16"),
    dit_steps: int = Form(32),
    sampler: str = Form("ab3"),
    hissyfilter: float = Form(1.0),
    score_octaves: int = Form(0),
    seed_choice: str = Form("random"),
    use_abc: str = Form("true"),
    sampling_preset: str = Form("strict"),
) -> JSONResponse:
    if mode == "cover" and not src_path and not reuse_abc_id and not custom_abc.strip():
        raise HTTPException(status_code=400, detail="Vui lòng tải lên bài hát gốc hoặc chọn bản nhạc ABC đã lưu!")
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lời bài hát tiếng Việt!")

    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi tạo...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu tác vụ ({'Cover nhạc' if mode == 'cover' else 'Tạo bài mới'})..."],
        "result": None,
        "error": None,
    }
    params = {
        "mode": mode,
        "src_path": src_path,
        "title": title.strip() or ("Cover Việt" if mode == "cover" else "Bài hát mới"),
        "reuse_abc_id": reuse_abc_id.strip(),
        "custom_abc": custom_abc,
        "source_duration": source_duration,
        "melody_only": melody_only.lower() == "true",
        "style_preset": style_preset,
        "custom_prompt": custom_prompt,
        "lyrics": lyrics,
        "duration_choice": duration_choice,
        "lm_mode": lm_mode,
        "dit_steps": max(12, min(50, int(dit_steps))),
        "sampler": sampler if sampler in ("ab3", "midpoint", "euler") else "ab3",
        "hissyfilter": max(0.0, min(1.0, float(hissyfilter))),
        "score_octaves": max(-1, min(1, int(score_octaves))),
        "seed_choice": seed_choice,
        "use_abc": use_abc.lower() == "true",
        "sampling_preset": sampling_preset if sampling_preset in SAMPLING_PRESETS else "strict",
    }
    asyncio.create_task(run_music_job(job_id, params))
    return JSONResponse({"ok": True, "job_id": job_id})


@app.get("/api/job/{job_id}")
def api_job(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return JSONResponse(job)


@app.get("/api/history")
def api_history() -> JSONResponse:
    items = load_history()
    known = {x.get("id") for x in items}
    if OUT_DIR.exists():
        for d in sorted(OUT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name in known:
                continue
            abc_file = d / "score.abc"
            if abc_file.is_file():
                dur = 0.0
                ss_json = d / "sheetsage2_result.json"
                if ss_json.is_file():
                    try:
                        dur = float(json.loads(ss_json.read_text(encoding="utf-8")).get("seconds") or 0.0)
                    except Exception:
                        pass
                items.append(
                    {
                        "id": d.name,
                        "kind": "cover",
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(abc_file.stat().st_mtime)),
                        "title": f"Bản nhạc ABC đã chép ({d.name})",
                        "duration": round(dur, 1),
                        "source_duration": round(dur, 1),
                        "elapsed": 0.0,
                        "has_abc": True,
                        "files": {
                            "mp3": f"/files/{d.name}/cover_320k.mp3" if (d / "cover_320k.mp3").is_file() else "",
                            "wav": f"/files/{d.name}/cover_48k.wav" if (d / "cover_48k.wav").is_file() else "",
                            "abc": f"/files/{d.name}/score.abc",
                        },
                    }
                )
    return JSONResponse({"items": items})


@app.get("/api/abc/{job_id}")
def api_get_abc(job_id: str) -> JSONResponse:
    p = OUT_DIR / Path(job_id).name / "score.abc"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Gói này không có file score.abc.")
    return JSONResponse({"ok": True, "abc": p.read_text(encoding="utf-8", errors="ignore")})


@app.get("/api/download/{job_id}/{filename}")
def api_download(job_id: str, filename: str):
    safe_dir = OUT_DIR / Path(job_id).name
    target = safe_dir / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file.")
    return FileResponse(
        path=str(target),
        filename=f"{Path(job_id).name}_{target.name}",
        media_type="application/octet-stream",
    )


@app.delete("/api/history/{job_id}")
def api_delete_history(job_id: str) -> JSONResponse:
    hist = [x for x in load_history() if x.get("id") != job_id]
    save_history(hist)
    shutil.rmtree(OUT_DIR / Path(job_id).name, ignore_errors=True)
    return JSONResponse({"ok": True})


# ============================================================
# ✂️ SMART AUTO-SEGMENT COVER ENGINE (Demucs + VAD Silence + Whisper + V1 Flash per-segment + Beat Assembly)
# ============================================================
SEG_PROJECTS_DIR = OUT_DIR / "seg_projects"
SEG_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def detect_vocal_segments(
    vocals_wav: Path,
    *,
    min_section_sec: float = 18.0,
    max_section_sec: float = 54.0,
    major_pause_sec: float = 2.0,
) -> Tuple[List[Dict[str, Any]], float]:
    """Tự động chia bài hát theo khoảng nghỉ tự nhiên của giọng ca sĩ — 0% cắt ngang giữa câu."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(vocals_wav), always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    total_dur = float(len(mono)) / float(sr) if sr > 0 else 0.0
    if len(mono) < sr:
        return [{"idx": 1, "start": 0.0, "end": round(total_dur, 2), "duration": round(total_dur, 2)}], total_dur

    hop = max(1, int(0.02 * sr))  # 20ms frame
    n_frames = len(mono) // hop
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_ref = float(np.percentile(rms, 98))
    # Ngưỡng giọng hát: -28dB so với đỉnh 98th percentile (tránh reverb dính liền các câu)
    thresh = max(1e-4, peak_ref * (10.0 ** (-28.0 / 20.0)))
    active = rms >= thresh

    # 1. Tìm các vùng có giọng hát (raw spans)
    raw_spans: List[List[float]] = []
    in_seg = False
    s0 = 0
    for i, a in enumerate(active):
        if a and not in_seg:
            in_seg = True
            s0 = i
        elif not a and in_seg:
            in_seg = False
            raw_spans.append([s0 * 0.02, i * 0.02])
    if in_seg:
        raw_spans.append([s0 * 0.02, n_frames * 0.02])

    # 2. Lọc nhiễu quá ngắn (<0.18s) và nối các nhịp lấy hơi nhỏ (<0.65s) thành từng câu/cụm hát liền mạch
    phrases: List[List[float]] = []
    for st, en in raw_spans:
        if en - st < 0.18:
            continue
        if phrases and st - phrases[-1][1] < 0.65:
            phrases[-1][1] = en
        else:
            phrases.append([st, en])
    phrases = [p for p in phrases if p[1] - p[0] >= 0.35]

    if not phrases:
        return [{"idx": 1, "start": 0.0, "end": round(total_dur, 2), "duration": round(total_dur, 2)}], total_dur

    # Nếu có 1 cụm quá dài (> max_section_sec) do reverb nối dài, tách tại điểm năng lượng RMS nhỏ nhất gần giữa
    def split_long_phrase(st: float, en: float) -> List[List[float]]:
        if en - st <= max_section_sec:
            return [[st, en]]
        lo = int((st + (en - st) * 0.3) / 0.02)
        hi = min(len(rms) - 1, int((st + (en - st) * 0.7) / 0.02))
        if hi <= lo:
            mid = (st + en) * 0.5
        else:
            min_i = lo + min(range(hi - lo), key=lambda k: float(rms[lo + k]))
            mid = min_i * 0.02
        return split_long_phrase(st, mid) + split_long_phrase(mid, en)

    bounded_phrases: List[List[float]] = []
    for st, en in phrases:
        bounded_phrases.extend(split_long_phrase(st, en))
    phrases = bounded_phrases

    # 3. Gom các câu hát thành đoạn tự nhiên (18–54s), chỉ ngắt tại khoảng nghỉ lớn nhất giữa các câu
    def split_group(group: List[List[float]]) -> List[List[List[float]]]:
        if len(group) <= 1 or (group[-1][1] - group[0][0]) <= max_section_sec:
            return [group]
        g_start, g_end = group[0][0], group[-1][1]
        g_dur = g_end - g_start
        best_k = -1
        best_score = -1e9
        for k in range(len(group) - 1):
            gap = group[k + 1][0] - group[k][1]
            left_dur = group[k][1] - g_start
            right_dur = g_end - group[k + 1][0]
            if left_dur < 8.0 or right_dur < 8.0:
                continue
            balance = 1.0 - abs(left_dur - right_dur) / max(1.0, g_dur)
            score = gap * 3.0 + balance * 1.5
            if score > best_score:
                best_score = score
                best_k = k
        if best_k == -1:
            best_k = len(group) // 2 - 1
        return split_group(group[: best_k + 1]) + split_group(group[best_k + 1 :])

    coarse_groups: List[List[List[float]]] = [[phrases[0]]]
    for ph in phrases[1:]:
        cur_grp = coarse_groups[-1]
        gap = ph[0] - cur_grp[-1][1]
        cur_dur = cur_grp[-1][1] - cur_grp[0][0]
        if gap >= major_pause_sec and cur_dur >= min_section_sec:
            coarse_groups.append([ph])
        else:
            cur_grp.append(ph)

    final_groups: List[List[List[float]]] = []
    for grp in coarse_groups:
        final_groups.extend(split_group(grp))

    # Gộp cụm quá ngắn (< 14s) vào cụm lân cận gần nhất (kể cả cụm đầu tiên!)
    merged_groups: List[List[List[float]]] = []
    for grp in final_groups:
        dur = grp[-1][1] - grp[0][0]
        if merged_groups and dur < 14.0 and (grp[-1][1] - merged_groups[-1][0][0]) <= max_section_sec + 12.0:
            merged_groups[-1].extend(grp)
        else:
            merged_groups.append(grp)
    if len(merged_groups) >= 2:
        first_dur = merged_groups[0][-1][1] - merged_groups[0][0][0]
        if first_dur < 14.0 and (merged_groups[1][-1][1] - merged_groups[0][0][0]) <= max_section_sec + 12.0:
            merged_groups[1] = merged_groups[0] + merged_groups[1]
            merged_groups.pop(0)

    # 4. Tạo mốc [start, end] có đệm nhẹ (0.35s đầu, 0.55s cuối) và khóa không chồng lấn giữa các đoạn
    segments: List[Dict[str, Any]] = []
    for idx, grp in enumerate(merged_groups):
        raw_s = grp[0][0]
        raw_e = grp[-1][1]
        prev_e = merged_groups[idx - 1][-1][1] if idx > 0 else 0.0
        next_s = merged_groups[idx + 1][0][0] if idx + 1 < len(merged_groups) else total_dur

        pad_s = max(0.0, raw_s - 0.35)
        if idx > 0:
            mid_prev = (prev_e + raw_s) * 0.5
            pad_s = max(pad_s, mid_prev)
        pad_e = min(total_dur, raw_e + 0.55)
        if idx + 1 < len(merged_groups):
            mid_next = (raw_e + next_s) * 0.5
            pad_e = min(pad_e, mid_next)

        segments.append(
            {
                "idx": idx + 1,
                "start": round(pad_s, 2),
                "end": round(pad_e, 2),
                "duration": round(max(1.0, pad_e - pad_s), 2),
                "phrase_count": len(grp),
                "time_label": f"{_fmt_mmss(pad_s)}–{_fmt_mmss(pad_e)}",
                "orig_lines": [],
                "vi_lyrics": "",
                "status": "pending",
                "has_abc": False,
                "gen_mp3": "",
                "gen_wav": "",
            }
        )
    return segments, round(total_dur, 2)


async def run_whisper_on_vocals(vocals_wav: Path, out_json: Path, log_list: List[str]) -> List[Dict[str, Any]]:
    """Chạy faster-whisper trong subprocess riêng (tự xả VRAM), giải mã bằng ffmpeg và tự fallback CPU int8 nếu CUDA/cuDNN lệch phiên bản."""
    helper = (
        "import json, subprocess, sys\n"
        "import numpy as np\n"
        "from faster_whisper import WhisperModel\n"
        "raw = subprocess.check_output([\n"
        "    'ffmpeg', '-y', '-i', sys.argv[1], '-ar', '16000', '-ac', '1', '-f', 'f32le', '-'\n"
        "], stderr=subprocess.DEVNULL)\n"
        "audio = np.frombuffer(raw, dtype=np.float32).copy()\n"
        "def run_once(dev, ct):\n"
        "    m = WhisperModel('small', device=dev, compute_type=ct)\n"
        "    segs, info = m.transcribe(audio, vad_filter=True, beam_size=3)\n"
        "    lines = [{'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()} for s in segs if s.text.strip()]\n"
        "    return {'language': info.language, 'device': dev, 'lines': lines}\n"
        "try:\n"
        "    out = run_once('cuda', 'float16')\n"
        "except Exception:\n"
        "    out = run_once('cpu', 'int8')\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False, indent=2))\n"
    )
    proc = await asyncio.create_subprocess_exec(
        "python3",
        "-c",
        helper,
        str(vocals_wav),
        str(out_json),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    out_b, _ = await proc.communicate()
    if proc.returncode != 0 or not out_json.is_file():
        lines_err = [ln.strip() for ln in (out_b or b"").decode("utf-8", errors="replace").splitlines() if ln.strip()]
        err_msg = lines_err[-1] if lines_err else f"code {proc.returncode}"
        log_list.append(f"⚠️ Whisper không chạy được ({err_msg[:200]}) — vẫn chia đoạn chuẩn theo khoảng lặng vocal!")
        return []
    try:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        lines = data.get("lines") or []
        log_list.append(
            f"📝 Whisper nhận diện {len(lines)} câu gốc (ngôn ngữ: {data.get('language', '?')}, {data.get('device', 'cpu')}) — đã xả VRAM!"
        )
        return lines
    except Exception:
        return []


def load_seg_project(pid: str) -> Dict[str, Any]:
    p = SEG_PROJECTS_DIR / Path(pid).name / "project.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án chia đoạn.")
    return json.loads(p.read_text(encoding="utf-8"))


def save_seg_project(pid: str, data: Dict[str, Any]) -> None:
    p = SEG_PROJECTS_DIR / Path(pid).name / "project.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


async def run_analyze_segments_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    pid = f"proj_{job_id}"
    proj_dir = SEG_PROJECTS_DIR / pid
    proj_dir.mkdir(parents=True, exist_ok=True)

    try:
        src_path = Path(params["src_path"])
        title = params.get("title") or src_path.name
        max_sec = float(params.get("max_sec", 52.0))

        # 1. Demucs tách Beat gốc 100% + Vocal sạch
        job["stage"] = "1/3 Tách Beat gốc & Vocal bằng Demucs..."
        job["progress"] = 18
        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] Chạy Demucs tách Beat gốc & Vocal sạch...")
        sep_dir = proj_dir / "demucs_tmp"
        p1 = await asyncio.create_subprocess_exec(
            "python3", "-m", "demucs.separate",
            "-n", "htdemucs", "--two-stems=vocals",
            "-o", str(sep_dir), str(src_path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        out1, _ = await p1.communicate()
        if p1.returncode != 0:
            raise RuntimeError(f"Demucs lỗi (code {p1.returncode}):\n{(out1 or b'').decode('utf-8', 'replace')[-1000:]}")

        stem_dirs = list((sep_dir / "htdemucs").glob("*"))
        if not stem_dirs:
            raise RuntimeError("Không tìm thấy thư mục output của Demucs.")
        beat_wav = proj_dir / "beat.wav"
        vocals_wav = proj_dir / "vocals.wav"
        shutil.move(str(stem_dirs[0] / "no_vocals.wav"), str(beat_wav))
        shutil.move(str(stem_dirs[0] / "vocals.wav"), str(vocals_wav))
        shutil.rmtree(sep_dir, ignore_errors=True)
        shutil.copy2(src_path, proj_dir / f"orig{src_path.suffix.lower() or '.mp3'}")
        await asyncio.to_thread(convert_wav_to_mp3, beat_wav, proj_dir / "beat.mp3")
        job["logs"].append("✅ Đã tách xong Beat gốc 100% & Vocal — đã xả VRAM Demucs!")

        # 2. Tự động chia đoạn theo khoảng lặng tự nhiên (0% cắt ngang câu)
        job["stage"] = "2/3 Tìm khoảng nghỉ tự nhiên & cắt đoạn nghe thử..."
        job["progress"] = 52
        segments, total_dur = await asyncio.to_thread(
            detect_vocal_segments, vocals_wav, min_section_sec=16.0, max_section_sec=max_sec
        )
        job["logs"].append(f"✂️ Đã tự chia bài ({total_dur}s) thành {len(segments)} đoạn hát tự nhiên (0% cắt ngang câu)!")

        # Cắt clip audio cho từng đoạn (WAV để SheetSage2 đọc chuẩn, MP3 nhẹ để điện thoại bấm nghe thử ngay)
        for seg in segments:
            idx = seg["idx"]
            st, dur = seg["start"], seg["duration"]
            seg_wav = proj_dir / f"seg_{idx:02d}_orig.wav"
            seg_mp3 = proj_dir / f"seg_{idx:02d}_orig.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(st), "-t", str(dur), "-i", str(src_path), "-ar", "44100", "-ac", "2", str(seg_wav)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(seg_wav), "-b:a", "128k", str(seg_mp3)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            seg["orig_mp3"] = f"/files/seg_projects/{pid}/seg_{idx:02d}_orig.mp3"

        # 3. Whisper nhận diện lời gốc theo mốc giây để người dùng nhìn thấy ngay từng đoạn gồm câu nào
        job["stage"] = "3/3 Nhận diện lời gốc từng đoạn bằng Whisper..."
        job["progress"] = 76
        w_lines = await run_whisper_on_vocals(vocals_wav, proj_dir / "whisper.json", job["logs"])
        for wl in w_lines:
            mid_t = (wl["start"] + wl["end"]) * 0.5
            for seg in segments:
                if seg["start"] - 0.5 <= mid_t <= seg["end"] + 0.5:
                    seg["orig_lines"].append(f"[{_fmt_mmss(wl['start'])}] {wl['text']}")
                    break

        proj = {
            "id": pid,
            "title": title,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": total_dur,
            "beat_mp3": f"/files/seg_projects/{pid}/beat.mp3",
            "segments": segments,
        }
        save_seg_project(pid, proj)
        elapsed = round(time.time() - started, 1)
        job["logs"].append(f"🎉 Phân tích & chia {len(segments)} đoạn hoàn tất trong {elapsed}s!")
        job["result"] = proj
        job["progress"] = 100
        job["stage"] = "✅ Đã chia đoạn xong!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi: {e}")
    finally:
        free_memory()
        job["logs"].append("🧹 Đã xả sạch RAM & VRAM!")


async def run_generate_segment_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    pid = Path(params["project_id"]).name
    seg_idx = int(params["seg_idx"])
    proj_dir = SEG_PROJECTS_DIR / pid

    try:
        proj = load_seg_project(pid)
        seg = next((s for s in proj["segments"] if s["idx"] == seg_idx), None)
        if seg is None:
            raise RuntimeError(f"Không tìm thấy Đoạn {seg_idx}.")
        lyrics = (params.get("lyrics") or "").strip()
        if not lyrics:
            raise RuntimeError(f"Hãy nhập lời tiếng Việt cho Đoạn {seg_idx}!")

        seg_orig_wav = proj_dir / f"seg_{seg_idx:02d}_orig.wav"
        seg_raw_abc = proj_dir / f"seg_{seg_idx:02d}_raw.abc"
        seg_work_dir = proj_dir / f"seg_{seg_idx:02d}_work"
        seg_work_dir.mkdir(parents=True, exist_ok=True)

        # 1. SheetSage2 chép giai điệu cho riêng đoạn 30-55s này (cache lại để tạo lại tốn 0s!)
        if seg_raw_abc.is_file() and seg_raw_abc.stat().st_size > 20:
            abc_raw = seg_raw_abc.read_text(encoding="utf-8")
            job["logs"].append(f"♻️ Dùng lại bản nhạc ABC đã chép cho Đoạn {seg_idx} (0s chờ SheetSage2)!")
            job["progress"] = 35
        else:
            job["stage"] = f"1/3 SheetSage2 chép giai điệu Đoạn {seg_idx} ({seg['duration']}s)..."
            job["progress"] = 15
            _, abc_raw, _ = await run_sheetsage2_transcribe(seg_orig_wav, seg_work_dir, False, job)
            seg_raw_abc.write_text(abc_raw, encoding="utf-8")
            seg["has_abc"] = True

        # Xóa bè nhạc cụ V:Ins (bắt buộc để AI tuân style!) + mặc định GIỮ hợp âm gốc để neo nhịp/giọng chắc
        strip_chords = bool(params.get("strip_chords", False))
        proc_abc, abc_info = process_abc_for_cover(
            abc_raw,
            strip_chords=strip_chords,
            strip_ins=True,
        )
        score_path = seg_work_dir / "score.abc"
        score_path.write_text(proc_abc, encoding="utf-8")
        chord_note = "đã bỏ hợp âm" if strip_chords else "giữ hợp âm gốc neo nhịp"
        job["logs"].append(
            f"🎼 Đoạn {seg_idx} [{seg['time_label']} · {seg['duration']}s]: "
            f"Tone={abc_info['key'] or '?'} · BPM={abc_info['bpm']} · xóa bè V:Ins · {chord_note}"
        )

        # Kiểm tra mật độ chữ tiếng Việt so với thời lượng đoạn để cảnh báo sớm nguy cơ bịa lời/nhòe chữ
        seg_dur = float(seg["duration"])
        section_tag = str(params.get("section_tag") or "[Verse]").strip() or "[Verse]"
        norm_lyrics = normalize_lyrics_text(lyrics, add_intro_tag=False, default_section_tag=section_tag)
        w_cnt = count_lyric_words(norm_lyrics)
        wps = w_cnt / max(1.0, seg_dur)
        density_msg = f"📝 Lời Đoạn {seg_idx} ({section_tag}): {w_cnt} từ / {seg_dur:.1f}s ({wps:.2f} từ/giây)"
        if wps < 0.85:
            density_msg += " ⚠️ Hơi ít lời so với đoạn — AI có thể tự bịa thêm câu cuối đoạn!"
        elif wps > 3.5:
            density_msg += " ⚠️ Hơi dày chữ so với đoạn — AI có thể hát gấp hoặc nuốt chữ!"
        job["logs"].append(density_msg)

        # 2. Chạy ACE Music V1 Flash cho đúng đoạn ngắn này (~1–1.5 phút!)
        job["stage"] = f"2/3 ACE Music V1 Flash đang hát Đoạn {seg_idx} ({seg['duration']}s)..."
        job["progress"] = 42
        caption = format_caption(params["style_preset"], params.get("custom_prompt", ""), is_vietnamese=True)
        seed_raw = str(params.get("seed_choice", "random"))
        seed_val = int(seed_raw) if seed_raw != "random" and seed_raw.lstrip("-").isdigit() else None

        wav_src, _ = await invoke_acemusic_generate(
            job_dir=seg_work_dir,
            caption=caption,
            lyrics=norm_lyrics,
            duration=seg_dur,
            seed=seed_val,
            score_path=score_path,
            use_abc=False,
            lm_mode=str(params.get("lm_mode", "transformers_bf16")),
            dit_steps=int(params.get("dit_steps", 32)),
            sampler=str(params.get("sampler", "ab3")),
            hissy_strength=float(params.get("hissyfilter", 1.0)),
            score_octaves=int(params.get("score_octaves", 0)),
            lock_caption=True,
            sampling_preset=str(params.get("sampling_preset", "strict")),
            job=job,
        )

        # 3. Lưu WAV 48kHz & MP3 320k cho đoạn này
        job["stage"] = f"3/3 Lưu Đoạn {seg_idx} (48kHz)..."
        job["progress"] = 94
        out_wav = proj_dir / f"seg_{seg_idx:02d}_gen.wav"
        out_mp3 = proj_dir / f"seg_{seg_idx:02d}_gen.mp3"
        shutil.copy2(wav_src, out_wav)
        await asyncio.to_thread(convert_wav_to_mp3, out_wav, out_mp3)
        shutil.rmtree(seg_work_dir / "flash_runs", ignore_errors=True)

        # Cập nhật project.json
        proj = load_seg_project(pid)
        for s in proj["segments"]:
            if s["idx"] == seg_idx:
                s["vi_lyrics"] = lyrics
                s["section_tag"] = section_tag
                s["status"] = "done"
                s["has_abc"] = True
                s["gen_mp3"] = f"/files/seg_projects/{pid}/seg_{seg_idx:02d}_gen.mp3"
                s["gen_wav"] = str(out_wav)
                s["gen_duration"] = probe_audio_duration(out_mp3)
                break
        save_seg_project(pid, proj)

        elapsed = round(time.time() - started, 1)
        job["logs"].append(f"🎉 Đoạn {seg_idx} hoàn tất trong {elapsed}s! Bấm ▶️ để nghe thử ngay.")
        job["result"] = proj
        job["progress"] = 100
        job["stage"] = f"✅ Xong Đoạn {seg_idx}!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi Đoạn {seg_idx}: {e}")
    finally:
        free_memory()
        job["logs"].append("🧹 Đã xả sạch RAM & VRAM!")


async def run_assemble_segments_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    pid = Path(params["project_id"]).name
    proj_dir = SEG_PROJECTS_DIR / pid
    out_dir = OUT_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        proj = load_seg_project(pid)
        done_segs = [
            s for s in proj["segments"]
            if s.get("status") == "done" and (proj_dir / f"seg_{s['idx']:02d}_gen.wav").is_file()
        ]
        if not done_segs:
            raise RuntimeError("Chưa có đoạn nào được tạo xong! Hãy bấm tạo ít nhất 1 đoạn trước khi ghép.")

        asm_mode = str(params.get("assemble_mode", "original_beat"))
        vocal_db = float(params.get("vocal_db", 1.5))
        beat_db = float(params.get("beat_db", -1.5))
        beat_wav = proj_dir / "beat.wav"

        out_wav = out_dir / "cover_48k.wav"
        out_mp3 = out_dir / "cover_320k.mp3"

        if asm_mode == "original_beat":
            # 1. Tách vocal sạch từ tất cả các đoạn V1 Flash bằng 1 lệnh Demucs duy nhất
            job["stage"] = f"1/2 Tách Vocal tiếng Việt từ {len(done_segs)} đoạn bằng Demucs..."
            job["progress"] = 25
            seg_wavs = [str(proj_dir / f"seg_{s['idx']:02d}_gen.wav") for s in done_segs]
            sep_dir = out_dir / "demucs_segs"
            job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] Tách Vocal sạch từ {len(done_segs)} đoạn V1 Flash...")
            p1 = await asyncio.create_subprocess_exec(
                "python3", "-m", "demucs.separate",
                "-n", "htdemucs", "--two-stems=vocals",
                "-o", str(sep_dir), *seg_wavs,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            out1, _ = await p1.communicate()
            if p1.returncode != 0:
                raise RuntimeError(f"Demucs tách vocal đoạn lỗi:\n{(out1 or b'').decode('utf-8', 'replace')[-900:]}")

            # 2. Đặt từng vocal đúng mốc timestamp [start, end] lên Beat gốc 100% bằng ffmpeg
            job["stage"] = "2/2 Ghép các đoạn Vocal vào Beat gốc 100% + Master Studio..."
            job["progress"] = 70
            cmd = ["ffmpeg", "-y", "-i", str(beat_wav)]
            fc_parts = [f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={beat_db}dB[beat]"]
            v_labels = []
            for i, s in enumerate(done_segs):
                stem_name = f"seg_{s['idx']:02d}_gen"
                v_wav = sep_dir / "htdemucs" / stem_name / "vocals.wav"
                if not v_wav.is_file():
                    raise RuntimeError(f"Không tìm thấy vocals.wav của Đoạn {s['idx']}.")
                cmd += ["-i", str(v_wav)]
                in_idx = i + 1
                gen_d = probe_audio_duration(v_wav) or s["duration"]
                orig_d = max(1.0, float(s["duration"]))
                ratio = gen_d / orig_d
                flt = ["aformat=sample_rates=48000:channel_layouts=stereo"]
                # Chỉnh nhịp nhẹ (tối đa ±12%) để khớp khít khoảng [start, end] mà không méo giọng
                if 0.88 <= ratio <= 1.12 and abs(ratio - 1.0) > 0.015:
                    flt.append(f"atempo={ratio:.4f}")
                flt.append(f"atrim=0:{orig_d:.3f}")
                flt.append(f"afade=t=in:st=0:d=0.04,afade=t=out:st={max(0.0, orig_d - 0.08):.3f}:d=0.08")
                delay_ms = max(0, int(round(float(s["start"]) * 1000.0)))
                if delay_ms > 0:
                    flt.append(f"adelay={delay_ms}|{delay_ms}")
                lbl = f"v{i}"
                fc_parts.append(f"[{in_idx}:a]{','.join(flt)}[{lbl}]")
                v_labels.append(f"[{lbl}]")

            if len(v_labels) == 1:
                fc_parts.append(f"{v_labels[0]}anull[vsum]")
            else:
                fc_parts.append(f"{''.join(v_labels)}amix=inputs={len(v_labels)}:duration=longest:dropout_transition=0:normalize=0[vsum]")

            # Studio vocal polish (sạch, ấm, hòa quyện beat gốc)
            fc_parts.append(
                "[vsum]highpass=f=100,equalizer=f=300:t=q:w=1.2:g=-2.0,"
                "equalizer=f=3200:t=q:w=1.2:g=2.8,equalizer=f=7500:t=q:w=1.0:g=1.5,"
                "acompressor=threshold=-16dB:ratio=2.8:attack=10:release=120,"
                f"aecho=0.84:0.74:35|70:0.14|0.07,volume={vocal_db}dB[vfx]"
            )
            fc_parts.append(
                "[beat][vfx]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[out]"
            )
            cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[out]", str(out_wav)]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            shutil.rmtree(sep_dir, ignore_errors=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg ghép Beat gốc lỗi:\n{proc.stdout.decode('utf-8', 'replace')[-900:]}")
        else:
            # Ghép liền bản phối mới của V1 Flash bằng crossfade 350ms
            job["stage"] = f"Đang nối mượt {len(done_segs)} đoạn phối mới của V1 Flash..."
            job["progress"] = 55
            cmd = ["ffmpeg", "-y"]
            for s in done_segs:
                cmd += ["-i", str(proj_dir / f"seg_{s['idx']:02d}_gen.wav")]
            if len(done_segs) == 1:
                shutil.copy2(proj_dir / f"seg_{done_segs[0]['idx']:02d}_gen.wav", out_wav)
            else:
                fc_parts = []
                cur = "[0:a]"
                for i in range(1, len(done_segs)):
                    nxt = f"[{i}:a]"
                    out_lbl = "[out]" if i == len(done_segs) - 1 else f"[m{i}]"
                    fc_parts.append(f"{cur}{nxt}acrossfade=d=0.35:c1=tri:c2=tri{out_lbl}")
                    cur = out_lbl
                cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[out]", str(out_wav)]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg nối đoạn lỗi:\n{proc.stdout.decode('utf-8', 'replace')[-900:]}")

        await asyncio.to_thread(convert_wav_to_mp3, out_wav, out_mp3)
        out_dur = probe_audio_duration(out_mp3)
        elapsed = round(time.time() - started, 1)

        mode_lbl = "Beat gốc 100%" if asm_mode == "original_beat" else "Phối mới V1 Flash"
        entry = {
            "id": job_id,
            "kind": "cover",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": f"{proj['title']} ({len(done_segs)} đoạn · {mode_lbl})",
            "duration": out_dur,
            "source_duration": proj["duration"],
            "elapsed": elapsed,
            "has_abc": False,
            "files": {
                "mp3": f"/files/{job_id}/cover_320k.mp3",
                "wav": f"/files/{job_id}/cover_48k.wav",
                "abc": "",
            },
        }
        hist = load_history()
        hist.insert(0, entry)
        save_history(hist[:50])

        job["logs"].append(f"🎉 Đã ghép hoàn chỉnh {len(done_segs)} đoạn ({mode_lbl}) trong {elapsed}s! Thời lượng: {out_dur}s")
        job["result"] = entry
        job["progress"] = 100
        job["stage"] = "✅ Đã ghép hoàn chỉnh bài Cover!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi ghép bài: {e}")
    finally:
        free_memory()
        job["logs"].append("🧹 Đã xả sạch RAM & VRAM!")


@app.post("/api/segments/analyze")
async def api_segments_analyze(
    src_path: str = Form(...),
    title: str = Form(""),
    max_sec: float = Form(52.0),
) -> JSONResponse:
    if not src_path or not Path(src_path).is_file():
        raise HTTPException(status_code=400, detail="Chưa tải bài hát gốc lên!")
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi tạo phân tích đoạn...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu tách Beat/Vocal & tự chia đoạn thông minh..."],
        "result": None,
        "error": None,
    }
    asyncio.create_task(run_analyze_segments_job(job_id, {"src_path": src_path, "title": title, "max_sec": max_sec}))
    return JSONResponse({"ok": True, "job_id": job_id})


@app.get("/api/segments/projects")
def api_segments_projects() -> JSONResponse:
    projs = []
    if SEG_PROJECTS_DIR.exists():
        for d in sorted(SEG_PROJECTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            pf = d / "project.json"
            if pf.is_file():
                try:
                    p = json.loads(pf.read_text(encoding="utf-8"))
                    done_n = sum(1 for s in p.get("segments", []) if s.get("status") == "done")
                    projs.append(
                        {
                            "id": p["id"],
                            "title": p.get("title", d.name),
                            "created_at": p.get("created_at", ""),
                            "duration": p.get("duration", 0),
                            "seg_total": len(p.get("segments", [])),
                            "seg_done": done_n,
                        }
                    )
                except Exception:
                    pass
    return JSONResponse({"projects": projs})


@app.get("/api/segments/project/{pid}")
def api_segments_project(pid: str) -> JSONResponse:
    return JSONResponse(load_seg_project(pid))


@app.post("/api/segments/generate_one")
async def api_segments_generate_one(
    project_id: str = Form(...),
    seg_idx: int = Form(...),
    lyrics: str = Form(...),
    style_preset: str = Form("vi_ballad_male"),
    custom_prompt: str = Form(""),
    strip_chords: str = Form("false"),
    lm_mode: str = Form("transformers_bf16"),
    dit_steps: int = Form(32),
    sampler: str = Form("ab3"),
    hissyfilter: float = Form(1.0),
    score_octaves: int = Form(0),
    seed_choice: str = Form("random"),
    sampling_preset: str = Form("strict"),
    section_tag: str = Form("[Verse]"),
) -> JSONResponse:
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail=f"Hãy nhập lời tiếng Việt cho Đoạn {seg_idx}!")
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": f"Đang khởi tạo Đoạn {seg_idx}...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu Cover Đoạn {seg_idx} (bỏ bè V:Ins · Hissyfilter 100%)..."],
        "result": None,
        "error": None,
    }
    params = {
        "project_id": project_id,
        "seg_idx": seg_idx,
        "lyrics": lyrics,
        "style_preset": style_preset,
        "custom_prompt": custom_prompt,
        "strip_chords": strip_chords.lower() == "true",
        "lm_mode": lm_mode,
        "dit_steps": max(12, min(50, int(dit_steps))),
        "sampler": sampler if sampler in ("ab3", "midpoint", "euler") else "ab3",
        "hissyfilter": max(0.0, min(1.0, float(hissyfilter))),
        "score_octaves": max(-1, min(1, int(score_octaves))),
        "seed_choice": seed_choice,
        "sampling_preset": sampling_preset if sampling_preset in SAMPLING_PRESETS else "strict",
        "section_tag": section_tag.strip() or "[Verse]",
    }
    asyncio.create_task(run_generate_segment_job(job_id, params))
    return JSONResponse({"ok": True, "job_id": job_id})


@app.post("/api/segments/assemble")
async def api_segments_assemble(
    project_id: str = Form(...),
    assemble_mode: str = Form("original_beat"),
    vocal_db: float = Form(1.5),
    beat_db: float = Form(-1.5),
) -> JSONResponse:
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang chuẩn bị ghép các đoạn...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu ghép bài hoàn chỉnh ({assemble_mode})..."],
        "result": None,
        "error": None,
    }
    asyncio.create_task(
        run_assemble_segments_job(
            job_id,
            {"project_id": project_id, "assemble_mode": assemble_mode, "vocal_db": vocal_db, "beat_db": beat_db},
        )
    )
    return JSONResponse({"ok": True, "job_id": job_id})


async def run_whisper_project_job(job_id: str, pid: str) -> None:
    job = JOBS[job_id]
    proj_dir = SEG_PROJECTS_DIR / Path(pid).name
    try:
        proj = load_seg_project(pid)
        vocals_wav = proj_dir / "vocals.wav"
        if not vocals_wav.is_file():
            raise RuntimeError("Không tìm thấy vocals.wav của dự án.")
        job["stage"] = "Đang chạy Whisper nhận diện lời gốc..."
        job["progress"] = 35
        w_lines = await run_whisper_on_vocals(vocals_wav, proj_dir / "whisper.json", job["logs"])
        if not w_lines:
            raise RuntimeError("Whisper không trích xuất được lời gốc.")
        for seg in proj["segments"]:
            seg["orig_lines"] = []
        for wl in w_lines:
            mid_t = (wl["start"] + wl["end"]) * 0.5
            for seg in proj["segments"]:
                if seg["start"] - 0.5 <= mid_t <= seg["end"] + 0.5:
                    seg["orig_lines"].append(f"[{_fmt_mmss(wl['start'])}] {wl['text']}")
                    break
        save_seg_project(pid, proj)
        job["result"] = proj
        job["progress"] = 100
        job["stage"] = "✅ Đã chép xong lời gốc cho tất cả các đoạn!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi Whisper: {e}")
    finally:
        free_memory()


@app.post("/api/segments/whisper")
async def api_segments_whisper(project_id: str = Form(...)) -> JSONResponse:
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi chạy Whisper...",
        "progress": 10,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Nhận diện lại lời gốc cho dự án {project_id}..."],
        "result": None,
        "error": None,
    }
    asyncio.create_task(run_whisper_project_job(job_id, project_id))
    return JSONResponse({"ok": True, "job_id": job_id})
