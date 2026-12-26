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
    args = parser.parse_args()

    configure("cli")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    opt_dict = dict(
        caption=args.caption,
        lyrics=args.lyrics,
        seed=args.seed,
        duration=args.duration,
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
    )
    if args.lock_caption:
        opt_dict["plan_caption"] = args.caption
        opt_dict["plan_caption_prompt"] = True

    options = validate_options(opt_dict)
    session = Session(root, options)
    log.info(
        "session {} | lang={} | sampler={} steps={} | hissyfilter={} | lm={} ({})",
        session.id,
        options.get("language"),
        options.get("sampler"),
        options.get("steps"),
        options.get("hissyfilter", 0.0),
        args.lm_backend,
        args.lm_dtype,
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

    # Tách header và các dòng nhạc theo từng voice (V:1 là vocal)
    lines = abc_text.splitlines()
    v1_bars: List[str] = []
    cur_voice = "1"
    in_body = False
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^[A-Za-z]:", s):
            if s.startswith("K:"):
                in_body = True
            elif s.startswith("V:"):
                cur_voice = s[2:].strip().split()[0]
            continue
        if in_body and cur_voice == "1" and "|" in s:
            parts = [b.strip() for b in s.split("|") if b.strip()]
            v1_bars.extend(parts)

    # Đếm số ô nhịp nghỉ đầu bài (Intro không lời) ở V:1
    leading_rest_bars = 0
    for bar in v1_bars:
        # Bỏ ký hiệu hợp âm "...", kiểm tra xem ô nhịp chỉ chứa nghỉ z/Z/x và ký tự nhịp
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
    target_duration: Optional[float] = None,
    source_duration: float = 0.0,
) -> Tuple[str, Dict[str, Any]]:
    """Tùy chọn bỏ hợp âm (để Flash tự phối khí tự do hơn) và cắt ABC đúng số ô nhịp khi test thời lượng ngắn."""
    info = parse_abc_info(abc_text)
    out_text = abc_text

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
            cur_voice = "1"
            in_body = False
            for ln in lines:
                s = ln.strip()
                if not s or re.match(r"^[A-Za-z]:", s) or s.startswith("%"):
                    if s.startswith("K:"):
                        in_body = True
                    elif s.startswith("V:"):
                        cur_voice = s[2:].strip().split()[0]
                    new_lines.append(ln)
                    continue
                if in_body and "|" in s:
                    seen = bars_by_voice.get(cur_voice, 0)
                    if seen >= keep_bars:
                        continue
                    # Giữ các ô nhịp còn lại trong giới hạn keep_bars
                    segs = [seg for seg in s.split("|") if seg.strip()]
                    need = keep_bars - seen
                    if len(segs) <= need:
                        new_lines.append(ln)
                        bars_by_voice[cur_voice] = seen + len(segs)
                    else:
                        trimmed = "|".join(segs[:need]) + "|]"
                        new_lines.append(trimmed)
                        bars_by_voice[cur_voice] = keep_bars
                else:
                    new_lines.append(ln)
            out_text = "\n".join(new_lines)
            info["trimmed_bars"] = keep_bars

    # 2. Bỏ ký hiệu hợp âm "..." nếu người dùng chọn "Chỉ giữ giai điệu (Phối mới hay hơn)"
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


def normalize_lyrics_text(raw_lyrics: str, add_intro_tag: bool = False) -> str:
    lines = [ln.rstrip() for ln in (raw_lyrics or "").splitlines()]
    cleaned = "\n".join(lines).strip()
    if add_intro_tag and cleaned and not re.match(r"^\[(?:intro|instrumental)\b", cleaned, re.I):
        cleaned = "[Intro]\n\n" + cleaned
    if len(cleaned) > 3300:
        cleaned = cleaned[:3300].rsplit("\n", 1)[0]
    return cleaned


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

        if duration is not None and duration >= 15:
            cmd += ["--duration", str(int(round(min(600.0, duration))))]
        if seed is not None and seed >= 0:
            cmd += ["--seed", str(seed)]
        if score_path is not None and score_path.is_file():
            cmd += ["--score", str(score_path)]
        elif use_abc:
            cmd.append("--abc")
        return cmd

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
            if abc_info.get("chords_stripped"):
                notes_str += " · đã bỏ hợp âm cứng để AI phối khí tự do hơn"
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
