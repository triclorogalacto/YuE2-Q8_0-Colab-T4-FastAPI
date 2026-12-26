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
SEEDVC_DIR = Path("/content/seed-vc")
RUNNER_SCRIPT = UI_DIR / "flash_runner.py"
DAEMON_SCRIPT = UI_DIR / "flash_daemon.py"
SEEDVC_BATCH_SCRIPT = UI_DIR / "seedvc_batch.py"

for d in (UPLOAD_DIR, OUT_DIR, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ACE Music V1 Flash Studio (T4 + SheetSage2)")
app.mount("/files", StaticFiles(directory=str(OUT_DIR)), name="files")

HISTORY_FILE = OUT_DIR / "history.json"
JOBS: Dict[str, Dict[str, Any]] = {}
FLASH_DAEMON_LOCK = asyncio.Lock()
FLASH_DAEMON: Dict[str, Any] = {"proc": None, "key": None, "label": ""}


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
        "music_penalty": 1.02,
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


FLASH_DAEMON_CODE = r'''"""Resident ACE Music V1 Flash daemon — keeps LM + DiT + Decoder warm in VRAM across segments (0s reload)."""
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

log = get_logger("flash_daemon")


def main():
    utf8_streams()
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    parser.add_argument("--lm-dtype", default="float16", choices=("bfloat16", "float16"))
    parser.add_argument("--lm-context", type=int, default=8192)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()

    configure("cli")
    cmds = worker_commands(args)
    lm_cmd = list(cmds["lm"])
    if any("lm_transformers" in x or "lm_nanovllm" in x for x in lm_cmd):
        if "--dtype" not in lm_cmd:
            lm_cmd.extend(["--dtype", args.lm_dtype])
        if any("lm_nanovllm" in x for x in lm_cmd) and "--context" not in lm_cmd and args.lm_context > 0:
            lm_cmd.extend(["--context", str(args.lm_context)])
        cmds["lm"] = lm_cmd

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "starting resident Flash pipeline | lm={} ({}, bits={}, ctx={}) | staged={}",
        args.lm_backend,
        args.lm_dtype,
        getattr(args, "bits", None),
        args.lm_context,
        args.staged,
    )
    pipeline = Pipeline(cmds, args.log_dir, staged=args.staged, quiet=False)
    print("@@FLASH_READY@@", flush=True)

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                print("@@FLASH_RESULT@@" + json.dumps({"ok": False, "error": f"bad json: {exc}"}, ensure_ascii=False), flush=True)
                continue

            if req.get("cmd") == "shutdown":
                break
            if req.get("cmd") != "generate":
                continue

            try:
                root = Path(req["out"]).resolve()
                root.mkdir(parents=True, exist_ok=True)
                encoded_npz = req.get("encoded_npz")
                if encoded_npz and Path(encoded_npz).is_file():
                    import numpy as np
                    from acemusic.cover.encoded import describe as describe_encoded, encoded_state
                    from acemusic.session import SOURCE_FILE

                    with np.load(encoded_npz, allow_pickle=False) as enc:
                        enc_tokens = enc["tokens"]
                        enc_first = int(enc["first"])
                        enc_latent = enc["latent"]

                    opt_dict = dict(
                        caption=req["caption"],
                        lyrics=req.get("lyrics", ""),
                        seed=req.get("seed"),
                        duration=None,
                        max_duration=None,
                        abc=False,
                        music=True,
                        score=None,
                        language=req.get("language") or "vi",
                        steps=int(req.get("steps", 32)),
                        sampler=req.get("sampler", "ab3"),
                        cfg_scale=1.0,
                        fixed_window=True,
                        streaming=True,
                        hissyfilter=float(req.get("hissyfilter", 1.0)),
                    )
                    options = validate_options(opt_dict)
                    session = Session(root, options)
                    state = encoded_state(enc_tokens, enc_first)
                    state = describe_encoded(state, {"caption": req["caption"], "lyrics": req.get("lyrics", "")})
                    lang = req.get("language") or "vi"
                    state["condition"]["vocal_language"] = lang
                    state["metadata"]["language"] = lang
                    v_str = req.get("variation_strength")
                    if v_str is not None and 0.0 < float(v_str) < 1.0:
                        np.save(session.directory / SOURCE_FILE, enc_latent, allow_pickle=False)
                        state["variation_strength"] = float(v_str)
                    session.state = state
                    log.info(
                        "session {} [AUDIO RERENDER] | {} tokens ({:.1f}s) | lang={} | sampler={} steps={} | strength={} | hissyfilter={}",
                        session.id,
                        len(state["music_tokens"]),
                        len(state["music_tokens"]) / 25.0,
                        lang,
                        options.get("sampler"),
                        options.get("steps"),
                        v_str if v_str is not None else 1.0,
                        options.get("hissyfilter", 0.0),
                    )
                else:
                    score_path = req.get("score_path")
                    score_text = Path(score_path).read_text(encoding="utf-8") if (score_path and Path(score_path).is_file()) else None
                    dur = req.get("duration")
                    max_dur = req.get("max_duration")
                    if max_dur is None and dur is not None and float(dur) > 0:
                        max_dur = min(600.0, float(dur) + 2.0)

                    opt_dict = dict(
                        caption=req["caption"],
                        lyrics=req.get("lyrics", ""),
                        seed=req.get("seed"),
                        duration=dur,
                        max_duration=max_dur,
                        abc=bool(req.get("abc", False)),
                        music=True,
                        score=score_text,
                        language=req.get("language") or "vi",
                        steps=int(req.get("steps", 32)),
                        sampler=req.get("sampler", "ab3"),
                        cfg_scale=1.0,
                        fixed_window=True,
                        streaming=True,
                        hissyfilter=float(req.get("hissyfilter", 1.0)),
                        score_semitones=int(req.get("score_semitones", 0)),
                        score_octaves=int(req.get("score_octaves", 0)),
                        sampling=req.get("sampling"),
                    )
                    if req.get("lock_caption", True):
                        opt_dict["plan_caption"] = req["caption"]
                        opt_dict["plan_caption_prompt"] = True

                    options = validate_options(opt_dict)
                    session = Session(root, options)
                    ms = options["sampling"]["music"]
                    log.info(
                        "session {} | lang={} | sampler={} steps={} | hissyfilter={} | music(T={} k={} p={} pen={}/w{})",
                        session.id,
                        options.get("language"),
                        options.get("sampler"),
                        options.get("steps"),
                        options.get("hissyfilter", 0.0),
                        ms["temperature"],
                        ms["top_k"],
                        ms["top_p"],
                        ms["penalty"],
                        ms["window"],
                    )
                pipeline.run(session)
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
                stop_reason = next(
                    (ev.get("reason", "") for ev in reversed(session.events) if ev.get("event") == "stage_end" and ev.get("stage") == "music"),
                    "",
                )
                res = {
                    "ok": True,
                    "session": str(session.directory),
                    "music_tokens": len(session.state["music_tokens"]),
                    "samples": len(audio),
                    "wav_gain": gain,
                    "stop_reason": stop_reason,
                    "plan": session.state.get("plan") or {},
                }
                print("@@FLASH_RESULT@@" + json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as exc:
                log.error("generation failed: {}", exc)
                print("@@FLASH_RESULT@@" + json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
    finally:
        pipeline.close()
        print("@@FLASH_CLOSED@@", flush=True)


if __name__ == "__main__":
    main()
'''


def ensure_t4_nanovllm_patched() -> None:
    """Vá T4 SM 7.5 FP16 cho nanovllm/attention.py và vá grace-buffer cho acemusic/lm/stages.py (chống cắt câu cuối mà không lặp câu đầu)."""
    attn_py = REPO_DIR / "acemusic" / "backend" / "pytorch" / "nanovllm" / "attention.py"
    if attn_py.is_file():
        s = attn_py.read_text(encoding="utf-8")
        if "(acc / l_i).to(tl.bfloat16)" in s:
            attn_py.write_text(s.replace("(acc / l_i).to(tl.bfloat16)", "(acc / l_i).to(o_ptr.dtype.element_ty)"), encoding="utf-8")

    # Vá stages.py: giữ plan.duration = duration (không lặp câu đầu), nhưng cho phép music_limit dùng max_duration (+4s đệm ngầm chống cắt ngang câu cuối!)
    stages_py = REPO_DIR / "acemusic" / "lm" / "stages.py"
    if stages_py.is_file():
        st = stages_py.read_text(encoding="utf-8")
        old_line = 'state["music_limit"] = contract.code_generation_budget(o.get("duration") or maximum)'
        new_line = 'state["music_limit"] = contract.code_generation_budget(maximum if o.get("max_duration") else (o.get("duration") or maximum))'
        if old_line in st:
            stages_py.write_text(st.replace(old_line, new_line, 1), encoding="utf-8")


def ensure_daemon_script() -> Path:
    ensure_t4_nanovllm_patched()
    DAEMON_SCRIPT.write_text(FLASH_DAEMON_CODE, encoding="utf-8")
    return DAEMON_SCRIPT


async def unload_flash_daemon(log_list: Optional[List[str]] = None) -> None:
    """Đóng sạch Flash daemon thường trú để trả 100% VRAM trước khi chạy SheetSage2 / Demucs / Seed-VC."""
    proc = FLASH_DAEMON.get("proc")
    if proc is not None:
        if proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b'{"cmd":"shutdown"}\n')
                    await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        FLASH_DAEMON["proc"] = None
        FLASH_DAEMON["key"] = None
        FLASH_DAEMON["label"] = ""
        if log_list is not None:
            log_list.append("🧹 Đã giải phóng Flash thường trú khỏi VRAM để nhường GPU!")
    free_memory()


async def ensure_flash_daemon(
    mode: str,
    staged: bool,
    context_len: int,
    label: str,
    log_list: List[str],
) -> asyncio.subprocess.Process:
    key = (mode, staged, context_len)
    proc = FLASH_DAEMON.get("proc")
    if proc is not None and proc.returncode is None and FLASH_DAEMON.get("key") == key:
        log_list.append(f"⚡ Dùng lại model Flash đang nóng sẵn trong VRAM ({label} · 0s chờ nạp)!")
        return proc

    await unload_flash_daemon(log_list if proc is not None else None)
    daemon_path = ensure_daemon_script()
    daemon_logs = WORK_DIR / "daemon_logs"
    daemon_logs.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(ACEMUSIC_PYTHON),
        str(daemon_path),
        "--models",
        str(MODELS_DIR),
        "--backend",
        "pytorch",
        "--log-dir",
        str(daemon_logs),
        "--lm-context",
        str(context_len),
    ]
    if staged:
        cmd.append("--staged")

    if mode == "nanovllm_16":
        cmd += ["--lm-backend", "nanovllm", "--bits", "16", "--lm-dtype", "float16"]
    elif mode == "nanovllm_8":
        cmd += ["--lm-backend", "nanovllm", "--bits", "8", "--lm-dtype", "float16"]
    elif mode == "nanovllm_4":
        cmd += ["--lm-backend", "nanovllm", "--bits", "4", "--lm-dtype", "float16"]
    elif mode == "transformers_fp16":
        cmd += ["--lm-backend", "transformers", "--lm-dtype", "float16"]
    else:
        cmd += ["--lm-backend", "transformers", "--lm-dtype", "bfloat16"]

    env = make_acemusic_env()
    mode_tag = "nối tiếp an toàn" if staged else "song song thường trú (LM + DiT giữ nóng)"
    log_list.append(f"🔥 Khởi động Flash thường trú: {label} · {mode_tag}...")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(REPO_DIR),
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    boot_lines: List[str] = []
    ready = False
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        ln = raw.decode("utf-8", errors="replace").rstrip()
        if not ln:
            continue
        if ln == "@@FLASH_READY@@":
            ready = True
            break
        boot_lines.append(ln)
        if any(k in ln.lower() for k in ("loading", "ready", "loaded", "error", "traceback", "oom", "nanovllm", "starting")):
            log_list.append(ln[-240:])
            if len(log_list) > 140:
                del log_list[:-140]
    if not ready:
        rc = await proc.wait()
        raise RuntimeError(f"Không khởi động được Flash daemon ({label}, code {rc}):\n" + "\n".join(boot_lines[-20:]))

    FLASH_DAEMON["proc"] = proc
    FLASH_DAEMON["key"] = key
    FLASH_DAEMON["label"] = label
    log_list.append(f"✅ Flash đã nóng sẵn trong VRAM ({label}) — các đoạn sau chạy tức thì 0s chờ nạp!")
    return proc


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


AUDIO_ENCODER_DIR = MODELS_DIR / "audio-encoder"
AUDIO_ENCODER_ASSETS: List[Tuple[str, str, int]] = [
    (
        "ms2/ms2_latent_encoder.safetensors",
        "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder/resolve/5e03a95288047135273a99d13d5a33166d8d32f8/ms2_latent_encoder.safetensors",
        100_000_000,
    ),
    (
        "tokenizer/flash-audiotok-lm-lora.safetensors",
        "https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/4bf3f89aedf20ee4bda487e56814e7dfa730dc02/flash-audiotok-lm-lora.safetensors",
        200_000_000,
    ),
    (
        "tokenizer/flash-audiotok-lm-projector.safetensors",
        "https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer/resolve/4bf3f89aedf20ee4bda487e56814e7dfa730dc02/flash-audiotok-lm-projector.safetensors",
        20_000_000,
    ),
]


def ensure_audio_encoder_ready(log_list: List[str]) -> Path:
    """Đảm bảo repo Flash có song_encoder.py và tải sẵn 3 file Audio Encoder chính hãng (~448 MB, tải 1 lần duy nhất)."""
    song_enc_py = REPO_DIR / "acemusic" / "backend" / "song_encoder.py"
    if not song_enc_py.is_file():
        log_list.append("🔄 Đang cập nhật repo ACE-Music-V1-Flash để bổ sung module song_encoder chính hãng...")
        r = subprocess.run(
            ["git", "-C", str(REPO_DIR), "pull", "--ff-only"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode != 0:
            # Nếu từng vá local file gây xung đột ff-only, reset nhẹ rồi vá lại T4
            subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", "main"], capture_output=True, text=True, timeout=120)
            subprocess.run(["git", "-C", str(REPO_DIR), "reset", "--hard", "origin/main"], capture_output=True, text=True, timeout=60)
        ensure_t4_nanovllm_patched()
        if not song_enc_py.is_file():
            raise RuntimeError("Không tìm thấy acemusic/backend/song_encoder.py trong /content/ACE-Music-V1-Flash!")

    missing = [
        (rel, url, min_sz)
        for rel, url, min_sz in AUDIO_ENCODER_ASSETS
        if not ((AUDIO_ENCODER_DIR / rel).is_file() and (AUDIO_ENCODER_DIR / rel).stat().st_size >= min_sz)
    ]
    if missing:
        log_list.append(
            f"⬇️ Lần đầu bật Audio Encoder chính hãng: đang tải {len(missing)} file (~448 MB, chỉ tải 1 lần, các lần sau 0s)..."
        )
        for rel, url, min_sz in missing:
            dst = AUDIO_ENCODER_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            r = subprocess.run(
                ["curl", "-fsSL", "-o", str(tmp), url],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < min_sz:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Tải {rel} thất bại (code {r.returncode}): {(r.stderr or '')[-300:]}")
            shutil.move(str(tmp), str(dst))
        log_list.append("✅ Đã tải xong Flash Audio Encoder (MS2 Latent Encoder + LM Audio Tokenizer)!")
    return AUDIO_ENCODER_DIR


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


def _split_abc_bars(body: str) -> Tuple[List[str], str]:
    """Tách danh sách ô nhịp trên 1 dòng ABC và giữ nguyên vạch nhịp kết (|], ||, |)."""
    stripped = body.rstrip()
    if stripped.endswith("|]"):
        end_bar = "|]"
        core = stripped[:-2]
    elif stripped.endswith("||"):
        end_bar = "||"
        core = stripped[:-2]
    elif stripped.endswith(":|"):
        end_bar = ":|"
        core = stripped[:-2]
    elif stripped.endswith("|"):
        end_bar = "|"
        core = stripped[:-1]
    else:
        end_bar = "|"
        core = stripped
    bars = [seg.strip() for seg in core.split("|") if seg.strip()]
    return bars, end_bar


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
                    bars, _ = _split_abc_bars(rest)
                    v1_bars.extend(bars)
            continue
        if re.match(r"^[A-Za-z]:", s):
            if s.startswith("K:"):
                in_body = True
            continue
        if in_body and cur_voice in ("1", "vocal") and "|" in s:
            bars, _ = _split_abc_bars(s)
            v1_bars.extend(bars)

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


def compute_vocal_active_bars(
    vocals_wav: Path,
    seg_start: float,
    seg_dur: float,
    sec_per_bar: float,
    num_bars: int,
) -> Optional[List[bool]]:
    """Dùng file vocals.wav sạch (Demucs) xác định chính xác ô nhịp nào ca sĩ gốc thực sự có hát (lọc nhạc cụ lọt vào V:Vocal)."""
    if not vocals_wav.is_file() or sec_per_bar <= 0.1 or num_bars <= 0:
        return None
    try:
        import numpy as np
        import soundfile as sf

        with sf.SoundFile(str(vocals_wav)) as f:
            sr = f.samplerate
            start_frame = max(0, int(round(seg_start * sr)))
            read_frames = max(sr, int(round(max(seg_dur, num_bars * sec_per_bar) * sr)))
            f.seek(min(start_frame, max(0, len(f) - 1)))
            data = f.read(read_frames, always_2d=True)
        if len(data) < sr // 2:
            return None
        mono = data.mean(axis=1).astype(np.float32)
        hop = max(1, int(0.02 * sr))
        n_frames = len(mono) // hop
        if n_frames < 10:
            return None
        frames = mono[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        peak = float(np.percentile(rms, 98))
        thresh = max(1e-4, peak * (10.0 ** (-38.0 / 20.0)))

        flags: List[bool] = []
        for b in range(num_bars):
            # Luôn bảo vệ 2 ô nhịp cuối để không bao giờ xóa nhầm tiếng ngân nhẹ cuối đoạn
            if b >= num_bars - 2:
                flags.append(True)
                continue
            f0 = int(round((b * sec_per_bar) / 0.02))
            f1 = int(round(((b + 1) * sec_per_bar) / 0.02))
            f0 = max(0, min(n_frames, f0))
            f1 = max(f0, min(n_frames, f1))
            if f1 <= f0:
                flags.append(True)
            else:
                active_ratio = float(np.mean(rms[f0:f1] >= thresh))
                flags.append(active_ratio >= 0.04)
        # An toàn: nếu Demucs lỡ lọc quá tay (<20% ô có tiếng) thì bỏ qua để không xóa nhầm giọng hát
        if sum(flags) < max(1, int(num_bars * 0.2)):
            return None
        return flags
    except Exception:
        return None


def _bar_has_notes(bar_str: str) -> bool:
    no_chords = re.sub(r'"[^"]*"', "", bar_str or "")
    return bool(re.search(r"[a-gA-G]", no_chords))


def process_abc_for_cover(
    abc_text: str,
    *,
    strip_chords: bool = False,
    strip_ins: bool = False,
    target_duration: Optional[float] = None,
    source_duration: float = 0.0,
    vocal_active_bars: Optional[List[bool]] = None,
    append_ending_rest: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Cắt ABC khớp thời lượng, xóa bè nhạc cụ V:Ins, lọc nhạc cụ lọt vào V:Vocal và thêm ô nghỉ kết z8 chống lặp câu đầu."""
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
                bars, end_bar = _split_abc_bars(body)
                if bars:
                    cleaned_lines.append(prefix + " | ".join([rest_tok] * len(bars)) + " " + end_bar)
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

    # 4. Lọc nốt nhạc cụ (piano/dây) bị SheetSage2 nhận nhầm vào V:Vocal tại các ô nhịp ca sĩ gốc im tiếng
    bleed_cleaned = 0
    if vocal_active_bars:
        cleaned_lines = []
        in_body = False
        cur_voice = "vocal"
        v_bar_idx = 0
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
            if in_body and cur_voice in ("1", "vocal") and "|" in body:
                bars, end_bar = _split_abc_bars(body)
                new_bars = []
                for b_str in bars:
                    is_active = vocal_active_bars[v_bar_idx] if v_bar_idx < len(vocal_active_bars) else True
                    v_bar_idx += 1
                    if not is_active and _bar_has_notes(b_str):
                        ch_m = re.match(r'^("[^"]*")', b_str.strip())
                        ch_prefix = (ch_m.group(1) + " ") if (ch_m and not strip_chords) else ""
                        new_bars.append(ch_prefix + rest_tok)
                        bleed_cleaned += 1
                    else:
                        new_bars.append(b_str)
                if new_bars:
                    cleaned_lines.append(prefix + " | ".join(new_bars) + " " + end_bar)
                else:
                    cleaned_lines.append(ln)
            else:
                cleaned_lines.append(ln)
        out_text = "\n".join(cleaned_lines)
    info["bleed_bars_cleaned"] = bleed_cleaned

    # 5. Chèn thêm 1 ô nghỉ thanh nhạc tường minh (| z8 |]) vào cuối các bè nếu ô cuối V:Vocal vẫn đang có nốt hát
    # → Báo cho V1 Flash dừng hát và giữ trọn tiếng ngân trên ô nghỉ cuối thay vì quay lại lặp câu đầu!
    ending_rest_added = False
    if append_ending_rest:
        lines = out_text.splitlines()
        in_body = False
        cur_voice = "vocal"
        last_line_by_voice: Dict[str, int] = {}
        last_vocal_bar_has_notes = False
        for li, ln in enumerate(lines):
            s = ln.strip()
            vname = _extract_voice_name(s)
            if vname is not None and not (s.startswith("[V:") and "]" in s and "|" in s.split("]", 1)[1]):
                cur_voice = vname
                continue
            if s.startswith("K:"):
                in_body = True
                continue
            body = ln
            if vname is not None and s.startswith("[V:") and "]" in s:
                cur_voice = vname
                body = ln[ln.index("]") + 1 :]
            if in_body and "|" in body:
                bars, _ = _split_abc_bars(body)
                if bars:
                    last_line_by_voice[cur_voice] = li
                    if cur_voice in ("1", "vocal"):
                        last_vocal_bar_has_notes = _bar_has_notes(bars[-1])

        if last_vocal_bar_has_notes and last_line_by_voice:
            for vkey, li in last_line_by_voice.items():
                ln = lines[li]
                s = ln.strip()
                vname = _extract_voice_name(s)
                prefix = ""
                body = ln
                if vname is not None and s.startswith("[V:") and "]" in s:
                    idx_r = ln.index("]") + 1
                    prefix = ln[:idx_r] + " "
                    body = ln[idx_r:]
                bars, _ = _split_abc_bars(body)
                if bars:
                    bars.append(rest_tok)
                    lines[li] = prefix + " | ".join(bars) + " |]"
            out_text = "\n".join(lines)
            ending_rest_added = True

    info["ending_rest_added"] = ending_rest_added
    info["ending_rest_sec"] = round(float(info["sec_per_bar"]), 2) if ending_rest_added else 0.0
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

    # Nhường 100% VRAM cho SheetSage2 nếu Flash đang thường trú
    async with FLASH_DAEMON_LOCK:
        await unload_flash_daemon(job["logs"])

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


async def run_flash_audio_encode(
    audio_path: Path,
    out_npz: Path,
    caption: str,
    job: Dict[str, Any],
) -> Tuple[Path, float]:
    """Mã hóa trực tiếp sóng âm gốc thành Flash latent + 25Hz music_tokens (MS2 Latent Encoder + LM Audio Tokenizer)."""
    if out_npz.is_file() and out_npz.stat().st_size > 4096:
        dur = probe_audio_duration(audio_path)
        job["logs"].append(f"♻️ Dùng lại bản mã hóa Audio Encoder đã cache ({out_npz.name} · 0s chờ encode)!")
        return out_npz, dur

    if not ACEMUSIC_PYTHON.is_file():
        raise RuntimeError(f"Chưa cài môi trường ACE Music V1 Flash tại {ACEMUSIC_PYTHON}.")
    if not (MODELS_DIR / "lm" / "model.safetensors").is_file():
        raise RuntimeError("Thiếu weights BF16 /content/acemusic_models/lm/model.safetensors cho Audio Tokenizer.")

    enc_dir = await asyncio.to_thread(ensure_audio_encoder_ready, job["logs"])

    # Trả 100% VRAM trước khi chạy song_encoder (MS2 + LM Audio Tokenizer đỉnh ~6 GB)
    async with FLASH_DAEMON_LOCK:
        await unload_flash_daemon(job["logs"])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_pcm = out_npz.with_suffix(".f32")
    tmp_txt = out_npz.with_suffix(".text.json")
    tmp_out = out_npz.with_suffix(".tmp.npz")
    try:
        # Chuyển nguồn âm thanh sang 48kHz stereo float32 raw PCM đúng chuẩn song_encoder.py
        await asyncio.to_thread(
            subprocess.run,
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(audio_path),
                "-ar", "48000", "-ac", "2", "-f", "f32le", str(tmp_pcm),
            ],
            check=True,
        )
        # Không đưa lời Việt vào bước encode để music_tokens giữ trọn giai điệu/nhịp gốc & tái dùng cho mọi lần sửa lời!
        tmp_txt.write_text(
            json.dumps({"caption": caption, "lyrics": ""}, ensure_ascii=False),
            encoding="utf-8",
        )
        cmd = [
            str(ACEMUSIC_PYTHON),
            "-m", "acemusic.backend.song_encoder",
            "--backend", "pytorch",
            "--audio", str(tmp_pcm),
            "--encoder", str(enc_dir),
            "--decoder", str(MODELS_DIR / "decoder"),
            "--lm", str(MODELS_DIR / "lm"),
            "--text", str(tmp_txt),
            "--out", str(tmp_out),
        ]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(REPO_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

        t0 = time.time()
        job["logs"].append(
            f"▶️ [{time.strftime('%H:%M:%S')}] Đang mã hóa sóng âm gốc qua Flash Audio Encoder (MS2 + LM Audio Tokenizer)..."
        )
        rc, tail = await run_subprocess_streaming(cmd, env=env, cwd=REPO_DIR, log_list=job["logs"])
        if rc != 0 or not tmp_out.is_file():
            raise RuntimeError(f"Flash Audio Encoder lỗi (code {rc}):\n{tail[-1400:]}")
        shutil.move(str(tmp_out), str(out_npz))
        dur = probe_audio_duration(audio_path)
        job["logs"].append(
            f"✅ Đã mã hóa xong sóng âm gốc trong {time.time() - t0:.1f}s ({dur:.1f}s audio · đã lưu cache) — xả VRAM!"
        )
        return out_npz, dur
    finally:
        tmp_pcm.unlink(missing_ok=True)
        tmp_txt.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
        free_memory()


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
    grace_sec: float = 3.0,
    encoded_npz: Optional[Path] = None,
    variation_strength: Optional[float] = None,
    job: Dict[str, Any],
) -> Tuple[Path, Dict[str, Any]]:
    if not ACEMUSIC_PYTHON.is_file():
        raise RuntimeError(f"Chưa cài môi trường ACE Music V1 Flash tại {ACEMUSIC_PYTHON}.")
    if not (MODELS_DIR / "lm" / "config.json").is_file():
        raise RuntimeError("Chưa tải weights ACE-Music-V1-Flash trong /content/acemusic_models.")

    eff_hissy = 0.0
    if hissy_strength > 0:
        if await asyncio.to_thread(ensure_hissyfilter_installed, job["logs"]):
            eff_hissy = hissy_strength

    is_rerender = encoded_npz is not None and encoded_npz.is_file()
    sp = SAMPLING_PRESETS.get(sampling_preset, SAMPLING_PRESETS["strict"])
    is_short = duration is not None and duration <= 120.0
    ctx_len = 8192 if is_short else 20480

    labels = {
        "nanovllm_16": "NanoVLLM FP16 · 16-bit gốc (CUDA-Graph · T4 Tensor Core)",
        "nanovllm_8": "NanoVLLM 8-bit FP16 (CUDA-Graph · Siêu nhanh)",
        "nanovllm_4": "NanoVLLM 4-bit FP16",
        "transformers_fp16": "Transformers FP16 (T4 Tensor Core)",
        "transformers_bf16": "Transformers BF16 (Chuẩn tham chiếu)",
    }

    if is_rerender:
        d_val = None
        max_d_val = None
        job["logs"].append(
            f"🎧 Chế độ #2 Audio Rerender chính hãng: DiT + Decoder render thẳng từ music_tokens sóng âm gốc "
            f"(bỏ qua LM · strength={variation_strength if variation_strength is not None else 1.0})"
        )
    else:
        job["logs"].append(
            f"🎯 Chế độ bám lời/nhịp: {sp['label']} "
            f"(T={sp['music_temp']}, top_k={sp['music_top_k']}, top_p={sp['music_top_p']}, pen={sp['music_penalty']})"
        )
        if duration is not None and duration >= 2.0:
            d_val = round(min(600.0, float(duration)), 1)
            g_val = max(0.0, float(grace_sec))
            max_d_val = round(min(600.0, d_val + g_val), 1)
            max_toks = int(round(max_d_val * 25))
            job["logs"].append(
                f"🔒 Nhịp kế hoạch: {d_val:.1f}s · trần an toàn ngầm: {max_d_val:.1f}s "
                f"(+{g_val:.1f}s chống cắt câu cuối · tối đa {max_toks} token)"
            )
        else:
            d_val = None
            max_d_val = None

    def _progress_cb(line: str):
        lo = line.lower()
        if "stage plan" in lo or "plan:" in lo:
            job["stage"] = "AI đang lập kế hoạch bài hát (BPM/Tone/Tiếng Việt)..."
            job["progress"] = max(job["progress"], 45)
        elif "stage abc" in lo:
            job["stage"] = "AI đang soạn bản nhạc ABC..."
            job["progress"] = max(job["progress"], 52)
        elif "music:" in lo or "stage music" in lo:
            job["stage"] = "AI đang sáng tác & hát giai điệu (T4 Tensor Core)..."
            job["progress"] = max(job["progress"], 62)
        elif "releasing the language model" in lo or "window" in lo or "audio rerender" in lo:
            job["stage"] = f"Đang dựng âm thanh DiT ({dit_steps} bước) + Decoder 48kHz + Hissyfilter..."
            job["progress"] = max(job["progress"], 78)
        elif "saved " in lo and "music.wav" in lo:
            job["stage"] = "Đang hoàn tất file âm thanh 48kHz..."
            job["progress"] = max(job["progress"], 92)

    # Xây chuỗi cấu hình thử: với Audio Rerender luôn ưu tiên staged=True để DiT+Decoder có trọn 14.56GB VRAM (0 OOM cả bài dài!)
    attempts: List[Tuple[str, bool]] = []
    if is_rerender:
        attempts.append((lm_mode, True))
        if lm_mode != "transformers_fp16":
            attempts.append(("transformers_fp16", True))
    else:
        if is_short:
            attempts.append((lm_mode, False))
        attempts.append((lm_mode, True))
        if lm_mode.startswith("nanovllm"):
            attempts.append(("transformers_fp16", True))
            attempts.append(("transformers_bf16", True))
        elif lm_mode == "transformers_fp16":
            attempts.append(("transformers_bf16", True))

    runs_dir = job_dir / "flash_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    req_payload = {
        "cmd": "generate",
        "out": str(runs_dir),
        "caption": caption,
        "lyrics": lyrics,
        "duration": d_val,
        "max_duration": max_d_val,
        "seed": seed if (seed is not None and seed >= 0) else None,
        "abc": bool(use_abc and not (score_path is not None and score_path.is_file())),
        "score_path": str(score_path) if (score_path is not None and score_path.is_file()) else None,
        "encoded_npz": str(encoded_npz) if is_rerender else None,
        "variation_strength": variation_strength if is_rerender else None,
        "language": "vi",
        "steps": dit_steps,
        "sampler": sampler,
        "hissyfilter": eff_hissy,
        "score_semitones": 0,
        "score_octaves": score_octaves,
        "lock_caption": lock_caption,
        "sampling": {
            "plan": {
                "temperature": sp["plan_temp"],
                "top_k": 20,
                "top_p": 0.85,
                "penalty": 1.0,
                "window": 0,
            },
            "music": {
                "temperature": sp["music_temp"],
                "top_k": sp["music_top_k"],
                "top_p": sp["music_top_p"],
                "penalty": sp["music_penalty"],
                "window": sp["music_window"],
            },
        },
    }

    last_err = ""
    async with FLASH_DAEMON_LOCK:
        for attempt_idx, (mode, staged_flag) in enumerate(attempts):
            label = labels.get(mode, mode)
            try:
                proc = await ensure_flash_daemon(mode, staged_flag, ctx_len, label, job["logs"])
                assert proc.stdin is not None and proc.stdout is not None
                job["logs"].append(
                    f"▶️ [{time.strftime('%H:%M:%S')}] Sinh nhạc V1 Flash ({label} | DiT {sampler} {dit_steps} bước | Hissyfilter={eff_hissy})..."
                )
                proc.stdin.write((json.dumps(req_payload, ensure_ascii=False) + "\n").encode("utf-8"))
                await proc.stdin.drain()

                result_obj: Optional[Dict[str, Any]] = None
                tail_lines: List[str] = []
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    ln = raw.decode("utf-8", errors="replace").rstrip()
                    if not ln:
                        continue
                    if ln.startswith("@@FLASH_RESULT@@"):
                        try:
                            result_obj = json.loads(ln[len("@@FLASH_RESULT@@") :])
                        except Exception as exc:
                            result_obj = {"ok": False, "error": f"bad result json: {exc}"}
                        break
                    tail_lines.append(ln)
                    if len(tail_lines) > 60:
                        del tail_lines[:-60]
                    if any(
                        k in ln.lower()
                        for k in (
                            "stage ", "music:", "music finished", "plan:", "saved ", "dit", "decoder",
                            "hissy", "error", "traceback", "oom", "out of memory", "session ",
                            "loading", "releasing", "nanovllm", "tok/s",
                        )
                    ):
                        job["logs"].append(ln[-260:])
                        if len(job["logs"]) > 140:
                            del job["logs"][:-140]
                    _progress_cb(ln)

                if result_obj and result_obj.get("ok"):
                    wav_path: Optional[Path] = None
                    if result_obj.get("session"):
                        cand = Path(result_obj["session"]) / "music.wav"
                        if cand.is_file():
                            wav_path = cand
                    if wav_path is None:
                        found = sorted(runs_dir.rglob("music.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
                        if found:
                            wav_path = found[0]
                    if wav_path is not None:
                        return wav_path, result_obj

                err_msg = (result_obj or {}).get("error") or "\n".join(tail_lines[-10:]) or "daemon exited unexpectedly"
                raise RuntimeError(err_msg)
            except Exception as exc:
                last_err = str(exc)
                await unload_flash_daemon()
                if attempt_idx + 1 < len(attempts):
                    nxt_mode, nxt_staged = attempts[attempt_idx + 1]
                    nxt_lbl = labels.get(nxt_mode, nxt_mode) + (" (nối tiếp)" if nxt_staged else "")
                    job["logs"].append(
                        f"⚠️ {label} lỗi ({last_err[-200:]}) → tự chuyển sang {nxt_lbl}..."
                    )

    raise RuntimeError(f"ACE Music V1 Flash thất bại:\n{last_err[-1800:]}")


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
        encoded_npz: Optional[Path] = None
        abc_text = ""
        detected_dur = 0.0
        title = params.get("title") or ("Cover tiếng Việt" if mode == "cover" else "Bài hát mới (V1 Flash)")
        cover_engine = str(params.get("cover_engine") or ("clean_abc_nochords" if params.get("melody_only") else "full_abc"))
        melody_only = cover_engine == "clean_abc_nochords"

        if mode == "cover":
            reuse_id = (params.get("reuse_abc_id") or "").strip()
            custom_abc = (params.get("custom_abc") or "").strip()
            if cover_engine == "audio_rerender":
                src_str = (params.get("src_path") or "").strip()
                if not src_str or not Path(src_str).is_file():
                    raise RuntimeError("Chế độ #2 Audio Encoder + Rerender cần tải lên file bài hát gốc (MP3/WAV/M4A)!")
                src_audio = Path(src_str)
                cache_npz = UPLOAD_DIR / f"{src_audio.stem}_flash_encoded.npz"
                job["stage"] = "1/3 Flash Audio Encoder đang mã hóa sóng âm gốc..."
                job["progress"] = 12
                encoded_npz, detected_dur = await run_flash_audio_encode(src_audio, cache_npz, caption, job)
                job["progress"] = 40
            elif custom_abc:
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

        # Xử lý bản nhạc ABC theo chế độ Cover đã chọn
        add_intro = False
        if mode == "cover" and abc_text and cover_engine != "audio_rerender":
            if cover_engine == "full_abc":
                proc_abc, abc_info = process_abc_for_cover(
                    abc_text,
                    strip_chords=False,
                    strip_ins=False,
                    target_duration=target_dur,
                    source_duration=detected_dur,
                    append_ending_rest=False,
                )
            else:
                proc_abc, abc_info = process_abc_for_cover(
                    abc_text,
                    strip_chords=(cover_engine == "clean_abc_nochords"),
                    strip_ins=True,
                    target_duration=target_dur,
                    source_duration=detected_dur,
                    append_ending_rest=False,
                )
            score_path = job_dir / "score.abc"
            score_path.write_text(proc_abc, encoding="utf-8")
            abc_text = proc_abc
            if abc_info["leading_rest_bars"] >= 3:
                add_intro = True
            notes_str = (
                f"🎼 Phân tích ABC ({'Full ABC Chính hãng · giữ đủ V:Vocal + V:Ins + Hợp âm' if cover_engine == 'full_abc' else cover_engine}): "
                f"Tone={abc_info['key'] or '?'} · BPM={abc_info['bpm']} · "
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

        job["stage"] = (
            "2/3 Flash DiT đang Rerender từ sóng âm gốc 48kHz..."
            if encoded_npz is not None
            else "2/3 ACE Music V1 Flash đang hát & phối khí 48kHz..."
        )
        job["progress"] = max(job["progress"], 42)
        job["logs"].append(
            f"📝 Khóa ngôn ngữ: vi | Chế độ: {cover_engine} | Thời lượng: {f'{target_dur:.0f}s' if target_dur else 'AI tự tính theo lời'}"
        )

        wav_src, meta = await invoke_acemusic_generate(
            job_dir=job_dir,
            caption=caption,
            lyrics=lyrics,
            duration=target_dur,
            seed=seed_val,
            score_path=score_path,
            use_abc=bool(params.get("use_abc", True)),
            lm_mode=str(params.get("lm_mode", "nanovllm_16")),
            dit_steps=int(params.get("dit_steps", 32)),
            sampler=str(params.get("sampler", "ab3")),
            hissy_strength=float(params.get("hissyfilter", 1.0)),
            score_octaves=int(params.get("score_octaves", 0)),
            lock_caption=(cover_engine not in ("full_abc", "audio_rerender")),
            sampling_preset=str(params.get("sampling_preset", "creative")),
            encoded_npz=encoded_npz,
            variation_strength=float(params.get("variation_strength", 1.0)) if encoded_npz is not None else None,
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
    proc = FLASH_DAEMON.get("proc")
    is_warm = proc is not None and proc.returncode is None
    return JSONResponse(
        {
            "ok": True,
            "gpu": gpu_name,
            "vram_free_gb": vram_free,
            "vram_total_gb": vram_total,
            "flash_ready": (MODELS_DIR / "lm" / "config.json").is_file() and (MODELS_DIR / "dit" / "config.json").is_file(),
            "flash_warm": is_warm,
            "flash_engine": FLASH_DAEMON.get("label", "") if is_warm else "",
            "sheetsage2_ready": (SHEETSAGE_ROOT / "SheetSage2" / "model.safetensors").is_file(),
            "hissyfilter_ready": HISSY_PATH.is_file(),
        }
    )


@app.post("/api/free")
async def api_free() -> JSONResponse:
    async with FLASH_DAEMON_LOCK:
        await unload_flash_daemon()
    return JSONResponse({"ok": True, "message": "Đã đóng Flash thường trú & xả sạch RAM/VRAM!"})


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
    cover_engine: str = Form(""),
    variation_strength: float = Form(1.0),
    style_preset: str = Form("vi_ballad_male"),
    custom_prompt: str = Form(""),
    lyrics: str = Form(""),
    duration_choice: str = Form("auto"),
    lm_mode: str = Form("nanovllm_16"),
    dit_steps: int = Form(32),
    sampler: str = Form("ab3"),
    hissyfilter: float = Form(1.0),
    score_octaves: int = Form(0),
    seed_choice: str = Form("random"),
    use_abc: str = Form("true"),
    sampling_preset: str = Form("creative"),
) -> JSONResponse:
    if mode == "cover" and not src_path and not reuse_abc_id and not custom_abc.strip():
        raise HTTPException(status_code=400, detail="Vui lòng tải lên bài hát gốc hoặc chọn bản nhạc ABC đã lưu!")
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lời bài hát tiếng Việt!")

    resolved_engine = cover_engine.strip()
    if resolved_engine not in ("full_abc", "audio_rerender", "clean_abc_chords", "clean_abc_nochords"):
        resolved_engine = "clean_abc_nochords" if melody_only.lower() == "true" else "full_abc"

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
        "melody_only": resolved_engine == "clean_abc_nochords",
        "cover_engine": resolved_engine,
        "variation_strength": max(0.3, min(1.0, float(variation_strength))),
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
        "sampling_preset": sampling_preset if sampling_preset in SAMPLING_PRESETS else "creative",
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

    # 4. Tạo mốc [start, end] có đệm nhẹ (0.35s đầu, 0.85s cuối chống cắt chữ cuối) và khóa không chồng lấn giữa các đoạn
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
        pad_e = min(total_dur, raw_e + 0.85)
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

        async with FLASH_DAEMON_LOCK:
            await unload_flash_daemon(job["logs"])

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


def _strip_vi_tones(text: str) -> str:
    import unicodedata

    s = (text or "").lower().replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", s)


def trim_audio_with_fade(src_wav: Path, dst_wav: Path, end_sec: float, fade_sec: float = 0.28) -> None:
    dur = max(0.5, float(end_sec))
    eff_fade = min(float(fade_sec), max(0.05, dur * 0.25))
    fade_st = max(0.0, dur - eff_fade)
    tmp_out = dst_wav.with_suffix(".trim_tmp.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src_wav),
            "-t", f"{dur:.3f}",
            "-af", f"afade=t=out:st={fade_st:.3f}:d={eff_fade:.3f}:curve=qsin",
            str(tmp_out),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    shutil.move(str(tmp_out), str(dst_wav))


async def auto_trim_repeated_intro_tail(
    *,
    full_wav: Path,
    out_wav: Path,
    lyrics: str,
    seg_dur: float,
    log_list: List[str],
) -> Optional[float]:
    """Dùng faster-whisper (CPU int8 · 0 VRAM · ~1.5s) kiểm tra 8 giây cuối để tự cắt bỏ nếu V1 Flash lặp lại câu đầu."""
    try:
        full_dur = probe_audio_duration(full_wav)
        if full_dur <= max(5.0, seg_dur - 1.0):
            return None

        # Lấy 3 từ đầu tiên của dòng lời hát đầu tiên (bỏ thẻ [Verse], [Chorus]...)
        lyric_lines = [
            re.sub(r"\[[^\]]*\]", " ", ln).strip()
            for ln in (lyrics or "").splitlines()
        ]
        lyric_lines = [ln for ln in lyric_lines if re.search(r"[^\W\d_]", ln, flags=re.UNICODE)]
        if not lyric_lines:
            return None
        first_words_raw = re.findall(r"[^\W\d_]+", lyric_lines[0], flags=re.UNICODE)[:4]
        first_ascii = [_strip_vi_tones(w) for w in first_words_raw if _strip_vi_tones(w)]
        if not first_ascii:
            return None

        # Nếu dòng cuối cùng của người dùng cũng mở đầu bằng đúng câu đầu thì chỉ kiểm tra phần vượt quá seg_dur
        last_line_words = re.findall(r"[^\W\d_]+", lyric_lines[-1], flags=re.UNICODE)
        last_ascii = [_strip_vi_tones(w) for w in last_line_words[:3] if _strip_vi_tones(w)]
        last_word_ascii = _strip_vi_tones(last_line_words[-1]) if last_line_words else ""
        same_as_last = len(first_ascii) >= 2 and last_ascii[:2] == first_ascii[:2]

        tail_start = max(0.0, round(seg_dur - 5.0, 2))
        helper = (
            "import json, subprocess, sys\n"
            "import numpy as np\n"
            "from faster_whisper import WhisperModel\n"
            "wav, start_s = sys.argv[1], float(sys.argv[2])\n"
            "raw = subprocess.check_output([\n"
            "    'ffmpeg', '-v', 'error', '-ss', str(start_s), '-i', wav,\n"
            "    '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1'\n"
            "])\n"
            "audio = np.frombuffer(raw, dtype=np.float32).copy()\n"
            "model = WhisperModel('small', device='cpu', compute_type='int8')\n"
            "segs, _ = model.transcribe(audio, language='vi', word_timestamps=True, vad_filter=False, beam_size=1)\n"
            "words = []\n"
            "for s in segs:\n"
            "    for w in (s.words or []):\n"
            "        t = (w.word or '').strip()\n"
            "        if t:\n"
            "            words.append({'s': round(start_s + float(w.start), 3), 'e': round(start_s + float(w.end), 3), 'w': t})\n"
            "print(json.dumps(words, ensure_ascii=False))\n"
        )
        proc = await asyncio.create_subprocess_exec(
            "python3", "-c", helper, str(full_wav), str(tail_start),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=45.0)
        if proc.returncode != 0 or not out_b:
            return None

        words = json.loads(out_b.decode("utf-8", errors="ignore").strip().splitlines()[-1])
        if not words:
            return None

        # Chuẩn hóa từ Whisper đã nghe được ở phần đuôi
        norm_w = [(float(x["s"]), float(x["e"]), x["w"], _strip_vi_tones(x["w"])) for x in words]
        min_loop_t = seg_dur if same_as_last else max(tail_start + 1.0, seg_dur - 1.8)

        loop_idx = None
        for i, (ws, we, wraw, wasc) in enumerate(norm_w):
            if ws < min_loop_t or not wasc:
                continue
            # Khớp 2 từ liên tiếp của câu đầu (vd: "da bao", "hom nay", "thinh thoang")
            if len(first_ascii) >= 2 and i + 1 < len(norm_w):
                next_asc = norm_w[i + 1][3]
                if wasc == first_ascii[0] and (
                    next_asc == first_ascii[1]
                    or (i + 2 < len(norm_w) and norm_w[i + 2][3] == first_ascii[1])
                ):
                    loop_idx = i
                    break
            # Hoặc chỉ lặp đúng 1 chữ đầu ở phần vượt quá seg_dur (không trùng chữ cuối thật để không cắt nhầm tiếng ngân!)
            if ws >= max(seg_dur + 0.15, full_dur - 1.5) and wasc == first_ascii[0] and wasc != last_word_ascii:
                prev_gap = (ws - norm_w[i - 1][1]) if i > 0 else 1.0
                if prev_gap >= 0.25:
                    loop_idx = i
                    break

        if loop_idx is None:
            return None

        loop_start = norm_w[loop_idx][0]
        # Giữ trọn 100% tiếng ngân của chữ cuối cho tới sát ngay trước chữ lặp (không cắt sớm ở prev_end + 0.32s!)
        cut_t = loop_start - 0.04
        cut_t = max(seg_dur * 0.65, min(full_dur - 0.15, round(cut_t, 2)))
        if cut_t >= full_dur - 0.15:
            return None

        await asyncio.to_thread(trim_audio_with_fade, full_wav, out_wav, cut_t, 0.30)
        snippet = " ".join(x[2] for x in norm_w[loop_idx : loop_idx + 4])
        log_list.append(
            f"✂️ Đã giữ trọn tiếng ngân & tự cắt bỏ đoạn lặp (\"{snippet}\" lúc {loop_start:.1f}s) → {cut_t:.2f}s (fade mượt 0.3s)!"
        )
        return cut_t
    except Exception:
        return None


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
        seg_encoded_npz = proj_dir / f"seg_{seg_idx:02d}_encoded.npz"
        seg_work_dir = proj_dir / f"seg_{seg_idx:02d}_work"
        seg_work_dir.mkdir(parents=True, exist_ok=True)

        cover_engine = str(params.get("cover_engine") or ("clean_abc_nochords" if params.get("strip_chords") else "full_abc"))
        seg_dur = float(seg["duration"])
        caption = format_caption(params["style_preset"], params.get("custom_prompt", ""), is_vietnamese=True)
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

        score_path: Optional[Path] = None
        encoded_npz: Optional[Path] = None

        if cover_engine == "audio_rerender":
            # CHẾ ĐỘ #2: Audio Encoder + Rerender chính hãng (mã hóa thẳng sóng âm gốc → DiT render lời Việt, ~20s!)
            job["stage"] = f"1/3 Flash Audio Encoder mã hóa sóng âm Đoạn {seg_idx} ({seg['duration']}s)..."
            job["progress"] = 18
            encoded_npz, _ = await run_flash_audio_encode(seg_orig_wav, seg_encoded_npz, caption, job)
            job["progress"] = 45
        else:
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

            if cover_engine == "full_abc":
                # CHẾ ĐỘ #1: Đúng 100% nguyên bản docs/COVER.md — giữ nguyên Full ABC (V:Vocal + V:Ins + Hợp âm gốc)
                abc_info = parse_abc_info(abc_raw)
                score_path = seg_work_dir / "score.abc"
                score_path.write_text(abc_raw.strip() + "\n", encoding="utf-8")
                job["logs"].append(
                    f"🎼 Đoạn {seg_idx} [{seg['time_label']} · {seg['duration']}s] (#1 Full ABC Chính hãng): "
                    f"Tone={abc_info['key'] or '?'} · BPM={abc_info['bpm']} · giữ nguyên 100% V:Vocal + V:Ins + Hợp âm gốc!"
                )
            else:
                strip_chords = (cover_engine == "clean_abc_nochords")
                raw_info = parse_abc_info(abc_raw)
                vocals_wav = proj_dir / "vocals.wav"
                vocal_active_bars = await asyncio.to_thread(
                    compute_vocal_active_bars,
                    vocals_wav,
                    float(seg["start"]),
                    seg_dur,
                    float(raw_info["sec_per_bar"]),
                    int(raw_info["v1_bars"]),
                )
                proc_abc, abc_info = process_abc_for_cover(
                    abc_raw,
                    strip_chords=strip_chords,
                    strip_ins=True,
                    vocal_active_bars=vocal_active_bars,
                    append_ending_rest=False,
                )
                score_path = seg_work_dir / "score.abc"
                score_path.write_text(proc_abc, encoding="utf-8")
                chord_note = "đã bỏ hợp âm" if strip_chords else "giữ hợp âm gốc neo nhịp"
                extra_notes: List[str] = ["giữ trọn nốt ngân cuối đoạn"]
                if abc_info.get("bleed_bars_cleaned", 0) > 0:
                    extra_notes.append(f"lọc {abc_info['bleed_bars_cleaned']} ô nhạc cụ im tiếng đầu/giữa (Demucs)")
                extra_suffix = " · " + " · ".join(extra_notes)
                job["logs"].append(
                    f"🎼 Đoạn {seg_idx} [{seg['time_label']} · {seg['duration']}s]: "
                    f"Tone={abc_info['key'] or '?'} · BPM={abc_info['bpm']} · xóa bè V:Ins · {chord_note}{extra_suffix}"
                )

        # 2. Chạy ACE Music V1 Flash (DiT Rerender ~20s nếu chọn #2, hoặc Full/Clean ABC LM+DiT)
        tail_pad = max(-1.5, min(2.0, float(params.get("tail_pad", 0.0))))
        gen_dur = round(max(2.0, min(600.0, seg_dur + tail_pad)), 1)
        if encoded_npz is not None:
            job["stage"] = f"2/3 Flash DiT đang Rerender Đoạn {seg_idx} ({seg_dur:.1f}s)..."
        else:
            job["stage"] = f"2/3 ACE Music V1 Flash đang hát Đoạn {seg_idx} ({gen_dur:.1f}s)..."
            job["logs"].append(
                f"🎯 Thời lượng sinh Đoạn {seg_idx}: gốc {seg_dur:.1f}s + đệm đuôi {tail_pad:+.1f}s → {gen_dur:.1f}s"
            )
        job["progress"] = max(job["progress"], 45)
        seed_raw = str(params.get("seed_choice", "random"))
        seed_val = int(seed_raw) if seed_raw != "random" and seed_raw.lstrip("-").isdigit() else None

        wav_src, meta = await invoke_acemusic_generate(
            job_dir=seg_work_dir,
            caption=caption,
            lyrics=norm_lyrics,
            duration=None if encoded_npz is not None else gen_dur,
            seed=seed_val,
            score_path=score_path,
            use_abc=False,
            lm_mode=str(params.get("lm_mode", "nanovllm_16")),
            dit_steps=int(params.get("dit_steps", 32)),
            sampler=str(params.get("sampler", "ab3")),
            hissy_strength=float(params.get("hissyfilter", 1.0)),
            score_octaves=int(params.get("score_octaves", 0)),
            lock_caption=(cover_engine not in ("full_abc", "audio_rerender")),
            sampling_preset=str(params.get("sampling_preset", "creative")),
            grace_sec=3.0,
            encoded_npz=encoded_npz,
            variation_strength=float(params.get("variation_strength", 1.0)) if encoded_npz is not None else None,
            job=job,
        )

        stop_reason = str((meta or {}).get("stop_reason") or "")
        if stop_reason == "stop":
            job["logs"].append("✅ LM tự dừng tự nhiên sau chữ cuối (stop — không bị cắt ngang)!")
        elif stop_reason == "length":
            job["logs"].append("⚠️ LM chạm trần an toàn (length) — nếu câu cuối vẫn thiếu chữ, hãy chọn Đệm đuôi +0.8s!")

        # 3. Lưu bản gốc đầy đủ + Kiểm tra lặp câu đầu (chỉ cần cho chế độ LM/ABC; Audio Rerender đã khóa đúng số frame gốc!)
        job["stage"] = f"3/3 Hoàn tất & Lưu Đoạn {seg_idx} (48kHz)..."
        job["progress"] = 92
        full_wav = proj_dir / f"seg_{seg_idx:02d}_gen_full.wav"
        out_wav = proj_dir / f"seg_{seg_idx:02d}_gen.wav"
        out_mp3 = proj_dir / f"seg_{seg_idx:02d}_gen.mp3"
        shutil.copy2(wav_src, full_wav)
        shutil.copy2(full_wav, out_wav)

        trimmed_at = None
        if encoded_npz is None:
            trimmed_at = await auto_trim_repeated_intro_tail(
                full_wav=full_wav,
                out_wav=out_wav,
                lyrics=lyrics,
                seg_dur=seg_dur,
                log_list=job["logs"],
            )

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
                s["auto_trimmed_at"] = trimmed_at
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
        proc = FLASH_DAEMON.get("proc")
        if proc is not None and proc.returncode is None:
            job["logs"].append("🔥 Flash đang giữ nóng sẵn trong VRAM (0s nạp cho đoạn kế tiếp · tự xả khi cần GPU cho việc khác)!")
        else:
            job["logs"].append("🧹 Đã xả sạch RAM & VRAM!")


SEEDVC_BATCH_CODE = r'''"""Batch singing voice conversion using Plachtaa/seed-vc with auto octave-lock & key-locked pitch correction."""
import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.simplefilter("ignore")


def snap_f0_to_scale(f0_np, allowed_pcs, strength=0.45):
    """Chỉnh phô mượt theo đúng âm giai bài hát trên đường F0 (giữ nguyên độ rung vibrato & luyến láy tiếng Việt)."""
    import numpy as np

    if strength <= 0.01 or not allowed_pcs:
        return f0_np, 0.0

    f0 = np.asarray(f0_np, dtype=np.float64).copy()
    voiced = f0 > 45.0
    if int(np.sum(voiced)) < 10:
        return f0_np, 0.0

    pcs = np.array(sorted(set(int(p) % 12 for p in allowed_pcs)), dtype=np.float64)
    midi = np.zeros_like(f0)
    midi[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)

    # Lọc nhẹ 3 frame chỉ để xác định nốt mục tiêu ổn định (tránh nhảy nốt vì nhiễu 1 frame)
    midi_ref = midi.copy()
    v_idx = np.where(voiced)[0]
    for k in range(1, len(v_idx) - 1):
        i0, i1, i2 = v_idx[k - 1], v_idx[k], v_idx[k + 1]
        if i1 - i0 == 1 and i2 - i1 == 1:
            midi_ref[i1] = float(np.median([midi[i0], midi[i1], midi[i2]]))

    delta = np.zeros_like(f0)
    for i in v_idx:
        m = midi_ref[i]
        # Tìm nốt thuộc âm giai gần nhất (kể cả qua ranh giới quãng tám)
        base_oct = math.floor(m / 12.0) * 12.0
        cands = np.concatenate([pcs + base_oct - 12.0, pcs + base_oct, pcs + base_oct + 12.0])
        nearest = float(cands[int(np.argmin(np.abs(cands - m)))])
        err = nearest - midi[i]
        # Vùng chết ±0.10 bán cung để giữ trọn vibrato tự nhiên; không kéo nốt lệch quá 1.35 bán cung (tránh méo trượt giọng)
        if 0.10 < abs(err) <= 1.35:
            delta[i] = strength * err

    # Làm mượt độ dịch delta bằng cửa sổ 7 frame (~70ms) để chuyển nốt mềm như người hát thật
    kernel = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    smooth_delta = np.convolve(delta, kernel, mode="same")
    # Chỉ áp dụng cho các frame hữu thanh
    out = f0.copy()
    out[voiced] = 440.0 * np.power(2.0, (midi[voiced] + smooth_delta[voiced] - 69.0) / 12.0)
    avg_cents = float(np.mean(np.abs(smooth_delta[voiced])) * 100.0)
    return out.astype(np.float32), avg_cents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seedvc-dir", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--pairs-json", required=True)
    parser.add_argument("--orig-vocals", default="")
    parser.add_argument("--diffusion-steps", type=int, default=35)
    parser.add_argument("--cfg-rate", type=float, default=0.7)
    parser.add_argument("--semi-tone-shift", type=int, default=0)
    parser.add_argument("--auto-octave-lock", action="store_true")
    parser.add_argument("--pitch-snap", type=float, default=0.45)
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()

    os.chdir(args.seedvc_dir)
    if args.seedvc_dir not in sys.path:
        sys.path.insert(0, args.seedvc_dir)
    os.environ["HF_HUB_CACHE"] = "./checkpoints/hf_cache"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import inference as svc

    pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    if not pairs:
        print("[Seed-VC] Không có đoạn nào cần xử lý.", flush=True)
        return

    load_ns = argparse.Namespace(
        checkpoint=None,
        config=None,
        f0_condition=True,
        fp16=args.fp16,
    )
    t0 = time.time()
    print(f"[Seed-VC] Đang nạp model hát 44kHz (F0 RMVPE + DiT + BigVGAN)...", flush=True)
    model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args = svc.load_models(load_ns)
    device = svc.device
    sr = 44100
    hop_length = 512
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length
    print(f"[Seed-VC] Đã nạp model xong trong {time.time() - t0:.1f}s! Bắt đầu đồng nhất {len(pairs)} đoạn...", flush=True)

    # Nạp trước vocals gốc 16kHz (nếu bật auto_octave_lock) để so đúng quãng tám từng đoạn
    orig_v16 = None
    if args.auto_octave_lock and args.orig_vocals and Path(args.orig_vocals).is_file():
        try:
            orig_v16 = librosa.load(args.orig_vocals, sr=16000)[0]
        except Exception:
            orig_v16 = None

    ref_np = librosa.load(args.target, sr=sr)[0]
    ref_audio = torch.tensor(ref_np[: sr * 15]).unsqueeze(0).float().to(device)
    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)

    with torch.no_grad():
        S_ori = semantic_fn(ori_waves_16k)
        mel2 = mel_fn(ref_audio.to(device).float())
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)
        feat2 = torchaudio.compliance.kaldi.fbank(
            ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus_model(feat2.unsqueeze(0))
        F0_ori_np = f0_fn(ori_waves_16k[0], thred=0.03)
        F0_ori = torch.from_numpy(F0_ori_np).to(device)[None]
        ref_voiced_hz = F0_ori_np[F0_ori_np > 50.0]
        ref_median_hz = float(np.median(ref_voiced_hz)) if len(ref_voiced_hz) >= 15 else 0.0

        prompt_condition, _, _, _, _ = model.length_regulator(
            S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori
        )
        max_source_window = max(256, max_context_window - mel2.size(2))

        for idx, item in enumerate(pairs, 1):
            src_path = item["src"]
            dst_path = item["dst"]
            label = item.get("label", f"Đoạn {idx}")
            ts = time.time()
            src_np = librosa.load(src_path, sr=sr)[0]
            if len(src_np) < int(sr * 0.25):
                sf.write(dst_path, src_np, sr)
                continue

            source_audio = torch.tensor(src_np).unsqueeze(0).float().to(device)
            converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
            if converted_waves_16k.size(-1) <= 16000 * 30:
                S_alt = semantic_fn(converted_waves_16k)
            else:
                overlapping_time = 5
                S_alt_list = []
                buffer = None
                traversed_time = 0
                while traversed_time < converted_waves_16k.size(-1):
                    if buffer is None:
                        chunk = converted_waves_16k[:, traversed_time : traversed_time + 16000 * 30]
                    else:
                        chunk = torch.cat(
                            [buffer, converted_waves_16k[:, traversed_time : traversed_time + 16000 * (30 - overlapping_time)]],
                            dim=-1,
                        )
                    S_alt_c = semantic_fn(chunk)
                    if traversed_time == 0:
                        S_alt_list.append(S_alt_c)
                    else:
                        S_alt_list.append(S_alt_c[:, 50 * overlapping_time :])
                    buffer = chunk[:, -16000 * overlapping_time :]
                    traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
                S_alt = torch.cat(S_alt_list, dim=1)

            mel = mel_fn(source_audio.to(device).float())
            target_lengths = torch.LongTensor([int(mel.size(2))]).to(mel.device)

            f0_alt_np = f0_fn(converted_waves_16k[0], thred=0.03).astype(np.float32)

            # 1. Tự động khóa đúng quãng tám (±12 bán cung) so với giọng gốc đoạn này — luôn đúng 100% tone Beat gốc!
            oct_shift = 0
            pitch_notes = []
            if args.auto_octave_lock:
                target_med_hz = ref_median_hz
                if orig_v16 is not None and item.get("end", 0) > item.get("start", 0):
                    s0 = max(0, int(float(item["start"]) * 16000))
                    s1 = min(len(orig_v16), int(float(item["end"]) * 16000))
                    if s1 - s0 >= 8000:
                        orig_seg_f0 = f0_fn(torch.from_numpy(orig_v16[s0:s1]).float().to(device), thred=0.03)
                        ov = orig_seg_f0[orig_seg_f0 > 50.0]
                        if len(ov) >= 15:
                            target_med_hz = float(np.median(ov))
                gv = f0_alt_np[f0_alt_np > 50.0]
                if target_med_hz > 50.0 and len(gv) >= 15:
                    st_diff = 12.0 * math.log2(target_med_hz / float(np.median(gv)))
                    if abs(st_diff) >= 7.5:
                        oct_shift = max(-12, min(12, int(round(st_diff / 12.0)) * 12))
                        pitch_notes.append(f"khóa quãng {oct_shift:+d}st (lệch gốc {st_diff:+.1f}st)")
                    else:
                        pitch_notes.append(f"đúng quãng (lệch {st_diff:+.1f}st)")

            total_shift = oct_shift + int(args.semi_tone_shift)
            if total_shift != 0:
                voiced_mask = f0_alt_np > 1.0
                f0_alt_np[voiced_mask] = f0_alt_np[voiced_mask] * (2.0 ** (total_shift / 12.0))

            # 2. Chỉnh phô mượt theo đúng âm giai bài hát (Key-Locked Scale Auto-Tune)
            scale_pcs = item.get("scale_pcs") or list(range(12))
            if args.pitch_snap > 0.01:
                shifted_pcs = [(int(p) + int(args.semi_tone_shift)) % 12 for p in scale_pcs]
                f0_alt_np, avg_cents = snap_f0_to_scale(f0_alt_np, shifted_pcs, strength=float(args.pitch_snap))
                key_lbl = item.get("key_name") or "Chromatic"
                pitch_notes.append(f"chỉnh phô {key_lbl} ({avg_cents:.0f} cents)")

            shifted_f0_alt = torch.from_numpy(f0_alt_np).to(device)[None]

            cond, _, _, _, _ = model.length_regulator(
                S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt
            )

            processed_frames = 0
            generated_wave_chunks = []
            previous_chunk = None
            while processed_frames < cond.size(1):
                chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
                is_last_chunk = processed_frames + max_source_window >= cond.size(1)
                cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.float16 if args.fp16 else torch.float32):
                    vc_target = model.cfm.inference(
                        cat_condition,
                        torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                        mel2,
                        style2,
                        None,
                        args.diffusion_steps,
                        inference_cfg_rate=args.cfg_rate,
                    )
                    vc_target = vc_target[:, :, mel2.size(-1) :]
                vc_wave = vocoder_fn(vc_target.float()).squeeze()
                if vc_wave.ndim == 0:
                    vc_wave = vc_wave.unsqueeze(0)
                vc_wave = vc_wave[None, :]
                if processed_frames == 0:
                    if is_last_chunk:
                        generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                        break
                    generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len
                elif is_last_chunk:
                    generated_wave_chunks.append(
                        svc.crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
                    )
                    break
                else:
                    generated_wave_chunks.append(
                        svc.crossfade(
                            previous_chunk.cpu().numpy(),
                            vc_wave[0, :-overlap_wave_len].cpu().numpy(),
                            overlap_wave_len,
                        )
                    )
                    previous_chunk = vc_wave[0, -overlap_wave_len:]
                    processed_frames += vc_target.size(2) - overlap_frame_len

            out_np = np.concatenate(generated_wave_chunks).astype(np.float32)
            sf.write(dst_path, out_np, sr)
            note_s = f" | {' · '.join(pitch_notes)}" if pitch_notes else ""
            print(f"[Seed-VC] ({idx}/{len(pairs)}) Đã đồng nhất {label} trong {time.time() - ts:.1f}s{note_s}", flush=True)

    del model, vocoder_fn, campplus_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
'''


_KEY_ROOT_MAP: Dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4,
    "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}


def parse_abc_key_pitch_classes(abc_text: str) -> Tuple[str, List[int]]:
    """Trích tên tone (vd 'G major', 'E minor') và tập 7–8 nốt thuộc âm giai từ bản nhạc ABC."""
    m = re.search(r"^K:\s*([A-Ga-g])([#b♯♭]?)\s*(m|min|minor|maj|major)?", abc_text or "", re.M | re.I)
    if not m:
        return "", list(range(12))
    root_name = m.group(1).upper() + (m.group(2) or "").replace("♯", "#").replace("♭", "b")
    root_pc = _KEY_ROOT_MAP.get(root_name.upper())
    if root_pc is None:
        return "", list(range(12))
    is_minor = bool(m.group(3) and m.group(3).lower().startswith("m") and not m.group(3).lower().startswith("maj"))
    # Với giọng thứ (minor), cho phép cả bậc 7 tự nhiên (10) lẫn bậc 7 hòa thanh (11) rất phổ biến ở nhạc Ballad Á Đông
    intervals = [0, 2, 3, 5, 7, 8, 10, 11] if is_minor else [0, 2, 4, 5, 7, 9, 11]
    pcs = sorted({(root_pc + iv) % 12 for iv in intervals})
    return f"{root_name} {'minor' if is_minor else 'major'}", pcs


def ensure_seedvc_ready(log_list: List[str]) -> Path:
    """Đảm bảo /content/seed-vc, thư viện nhẹ và bản vá Colab Python 3.13 / huggingface_hub >= 1.0 đã sẵn sàng."""
    if not (SEEDVC_DIR / "inference.py").is_file():
        log_list.append("⬇️ Đang tải Seed-VC (Plachtaa/seed-vc) lần đầu để đồng nhất giọng...")
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Plachtaa/seed-vc.git", str(SEEDVC_DIR)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Không clone được seed-vc: {r.stderr[-400:]}")

    # Kiểm tra các thư viện nhẹ cần cho inference.py (không cài đè torch!)
    need_pkgs = []
    for mod, pkg in (
        ("munch", "munch"),
        ("einops", "einops"),
        ("librosa", "librosa"),
        ("hydra", "hydra-core"),
        ("scipy", "scipy"),
        ("accelerate", "accelerate"),
    ):
        chk = subprocess.run(["python3", "-c", f"import {mod}"], capture_output=True)
        if chk.returncode != 0:
            need_pkgs.append(pkg)
    if need_pkgs:
        log_list.append(f"📦 Đang cài thư viện nhẹ cho Seed-VC ({', '.join(need_pkgs)})...")
        r_pip = subprocess.run(
            ["pip", "install", "-q", "--progress-bar", "off", *need_pkgs],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if r_pip.returncode != 0:
            raise RuntimeError(f"Cài thư viện Seed-VC thất bại: {r_pip.stderr[-400:]}")

    # Vá BigVGAN._from_pretrained cho huggingface_hub >= 1.0
    bigvgan_py = SEEDVC_DIR / "modules" / "bigvgan" / "bigvgan.py"
    if bigvgan_py.is_file():
        txt = bigvgan_py.read_text(encoding="utf-8")
        patched = txt.replace(
            "proxies: Optional[Dict],", "proxies: Optional[Dict] = None,"
        ).replace(
            "resume_download: bool,", "resume_download: bool = False,"
        )
        if patched != txt:
            bigvgan_py.write_text(patched, encoding="utf-8")
            log_list.append("🩹 Đã vá BigVGAN cho huggingface_hub mới")

    SEEDVC_BATCH_SCRIPT.write_text(SEEDVC_BATCH_CODE, encoding="utf-8")
    return SEEDVC_BATCH_SCRIPT


def extract_clean_voice_ref(src_wav: Path, dst_wav: Path, max_sec: float = 15.0) -> Path:
    """Trích 15 giây vocal hát rõ nhất (bỏ khoảng lặng intro) làm giọng mẫu siêu sạch cho Seed-VC."""
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(src_wav), always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if len(mono) < sr:
            shutil.copy2(src_wav, dst_wav)
            return dst_wav

        hop = max(1, int(0.05 * sr))
        n_frames = len(mono) // hop
        frames = mono[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        peak = float(np.percentile(rms, 98))
        thresh = max(1e-4, peak * (10.0 ** (-26.0 / 20.0)))

        # Tìm cửa sổ 15s liên tục có nhiều giọng hát nhất (tự bỏ qua đoạn intro không lời!)
        win_frames = min(n_frames, max(1, int(max_sec / 0.05)))
        active = (rms >= thresh).astype(np.float32)
        if n_frames > win_frames:
            csum = np.concatenate([[0.0], np.cumsum(active)])
            scores = csum[win_frames:] - csum[:-win_frames]
            best_i = int(np.argmax(scores))
            seg_audio = mono[best_i * hop : (best_i + win_frames) * hop]
        else:
            seg_audio = mono

        # Chuẩn hóa nhẹ biên độ & xuất 44.1kHz mono qua ffmpeg
        tmp_raw = dst_wav.with_suffix(".raw.wav")
        sf.write(str(tmp_raw), seg_audio, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_raw), "-ar", "44100", "-ac", "1", str(dst_wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        tmp_raw.unlink(missing_ok=True)
        return dst_wav
    except Exception:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_wav), "-t", str(max_sec), "-ar", "44100", "-ac", "1", str(dst_wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return dst_wav if dst_wav.is_file() else src_wav


def measure_active_vocal_end(wav_path: Path, tail_pad: float = 0.45) -> float:
    """Đo mốc kết thúc thực tế của câu hát cuối cùng (+đệm ngân tự nhiên), bỏ khoảng lặng thừa cuối file."""
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(wav_path), always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        total = float(len(mono)) / float(sr) if sr > 0 else 0.0
        if len(mono) < sr:
            return total
        hop = max(1, int(0.02 * sr))
        n_frames = len(mono) // hop
        frames = mono[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        peak = float(np.percentile(rms, 98))
        thresh = max(1e-4, peak * (10.0 ** (-38.0 / 20.0)))
        idx = np.where(rms >= thresh)[0]
        if len(idx) == 0:
            return total
        last_sec = float((int(idx[-1]) + 1) * hop) / float(sr)
        return round(min(total, last_sec + tail_pad), 3)
    except Exception:
        return probe_audio_duration(wav_path)


async def run_seedvc_batch(
    *,
    pairs: List[Dict[str, Any]],
    ref_wav: Path,
    orig_vocals: Optional[Path],
    work_dir: Path,
    steps: int,
    cfg_rate: float,
    semi_tone_shift: int,
    auto_octave_lock: bool,
    pitch_snap: float,
    job: Dict[str, Any],
) -> None:
    batch_script = await asyncio.to_thread(ensure_seedvc_ready, job["logs"])
    clean_ref = work_dir / "seedvc_ref_15s.wav"
    await asyncio.to_thread(extract_clean_voice_ref, ref_wav, clean_ref, 15.0)
    pairs_json = work_dir / "seedvc_pairs.json"
    pairs_json.write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    cmd = [
        "python3",
        str(batch_script),
        "--seedvc-dir",
        str(SEEDVC_DIR),
        "--target",
        str(clean_ref),
        "--pairs-json",
        str(pairs_json),
        "--diffusion-steps",
        str(steps),
        "--cfg-rate",
        str(cfg_rate),
        "--semi-tone-shift",
        str(semi_tone_shift),
        "--pitch-snap",
        str(pitch_snap),
    ]
    if orig_vocals is not None and orig_vocals.is_file():
        cmd += ["--orig-vocals", str(orig_vocals)]
    if auto_octave_lock:
        cmd.append("--auto-octave-lock")

    job["logs"].append(
        f"🎙️ [{time.strftime('%H:%M:%S')}] Seed-VC đồng nhất {len(pairs)} đoạn "
        f"(steps={steps}, shift={semi_tone_shift:+d}st, khóa quãng={'Bật' if auto_octave_lock else 'Tắt'}, "
        f"chỉnh phô={int(round(pitch_snap * 100))}%)..."
    )

    def _cb(line: str):
        m = re.search(r"\((\d+)/(\d+)\)", line)
        if m:
            cur, tot = int(m.group(1)), max(1, int(m.group(2)))
            job["progress"] = min(82, 42 + int(40 * cur / tot))

    rc, tail = await run_subprocess_streaming(cmd, cwd=SEEDVC_DIR, env=env, log_list=job["logs"], progress_cb=_cb)
    if rc != 0:
        raise RuntimeError(f"Seed-VC đồng nhất giọng lỗi (code {rc}):\n{tail[-1200:]}")
    free_memory()


async def run_assemble_segments_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    pid = Path(params["project_id"]).name
    proj_dir = SEG_PROJECTS_DIR / pid
    out_dir = OUT_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        proj = load_seg_project(pid)
        all_segs = proj.get("segments", [])
        done_segs = [
            s for s in all_segs
            if s.get("status") == "done" and (proj_dir / f"seg_{s['idx']:02d}_gen.wav").is_file()
        ]
        if not done_segs:
            raise RuntimeError("Chưa có đoạn nào được tạo xong! Hãy bấm tạo ít nhất 1 đoạn trước khi ghép.")

        asm_mode = str(params.get("assemble_mode", "original_beat"))
        vocal_db = float(params.get("vocal_db", 1.5))
        beat_db = float(params.get("beat_db", -1.5))
        seedvc_ref = str(params.get("seedvc_ref", "off")).strip()
        seedvc_custom_ref = str(params.get("seedvc_custom_ref", "")).strip()
        seedvc_steps = max(15, min(60, int(params.get("seedvc_steps", 35))))
        seedvc_cfg = max(0.0, min(1.0, float(params.get("seedvc_cfg", 0.7))))
        seedvc_shift = max(-12, min(12, int(params.get("seedvc_shift", 0))))
        auto_octave_lock = bool(params.get("auto_octave_lock", True))
        pitch_snap = max(0.0, min(0.85, float(params.get("pitch_snap", 0.45))))
        use_seedvc = seedvc_ref != "off"

        beat_wav = proj_dir / "beat.wav"
        beat_dur = probe_audio_duration(beat_wav) or float(proj.get("duration") or 0.0)
        out_wav = out_dir / "cover_48k.wav"
        out_mp3 = out_dir / "cover_320k.mp3"

        need_demucs = (asm_mode == "original_beat") or use_seedvc
        sep_dir = out_dir / "demucs_segs"
        seg_vocals: Dict[int, Path] = {}
        seg_beats: Dict[int, Path] = {}

        if need_demucs:
            async with FLASH_DAEMON_LOCK:
                await unload_flash_daemon(job["logs"])
            job["stage"] = f"1/3 Tách Vocal sạch từ {len(done_segs)} đoạn bằng Demucs..."
            job["progress"] = 20
            seg_wavs = [str(proj_dir / f"seg_{s['idx']:02d}_gen.wav") for s in done_segs]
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
            for s in done_segs:
                stem_name = f"seg_{s['idx']:02d}_gen"
                v_w = sep_dir / "htdemucs" / stem_name / "vocals.wav"
                b_w = sep_dir / "htdemucs" / stem_name / "no_vocals.wav"
                if not v_w.is_file():
                    raise RuntimeError(f"Không tìm thấy vocals.wav của Đoạn {s['idx']}.")
                seg_vocals[s["idx"]] = v_w
                if b_w.is_file():
                    seg_beats[s["idx"]] = b_w
            free_memory()

        # Bước tùy chọn: Đồng nhất toàn bộ giọng hát các đoạn + Khóa quãng tám + Chỉnh phô đúng tone bài bằng Seed-VC
        vc_label = ""
        if use_seedvc:
            ref_path: Optional[Path] = None
            if seedvc_ref == "orig_singer":
                cand = proj_dir / "vocals.wav"
                if not cand.is_file():
                    raise RuntimeError("Không tìm thấy vocals.wav của ca sĩ bài gốc để làm mẫu giọng.")
                ref_path = cand
                vc_label = "Seed-VC giọng gốc"
            elif seedvc_ref.startswith("seg:"):
                ref_idx = int(seedvc_ref.split(":", 1)[1])
                ref_path = seg_vocals.get(ref_idx)
                if not ref_path or not ref_path.is_file():
                    raise RuntimeError(f"Đoạn {ref_idx} chưa có vocal để làm giọng mẫu!")
                vc_label = f"Seed-VC giọng Đoạn {ref_idx}"
            elif seedvc_ref == "custom":
                cand = Path(seedvc_custom_ref)
                if not seedvc_custom_ref or not cand.is_file():
                    raise RuntimeError("Hãy tải lên file giọng mẫu trước khi chọn chế độ giọng mẫu riêng!")
                ref_path = cand
                vc_label = "Seed-VC giọng riêng"

            if ref_path is not None:
                job["stage"] = f"2/3 Seed-VC đang đồng nhất giọng & chỉnh cao độ {len(done_segs)} đoạn..."
                job["progress"] = 40
                vc_dir = out_dir / "seedvc_segs"
                vc_dir.mkdir(parents=True, exist_ok=True)

                # Trích âm giai/tone chuẩn từ file ABC đã lưu của từng đoạn (fallback tone phổ biến nhất bài)
                seg_keys: Dict[int, Tuple[str, List[int]]] = {}
                key_votes: Dict[str, Tuple[int, List[int]]] = {}
                for s in done_segs:
                    raw_abc_f = proj_dir / f"seg_{s['idx']:02d}_raw.abc"
                    if raw_abc_f.is_file():
                        k_name, k_pcs = parse_abc_key_pitch_classes(raw_abc_f.read_text(encoding="utf-8", errors="ignore"))
                        if k_name:
                            seg_keys[s["idx"]] = (k_name, k_pcs)
                            cnt, _ = key_votes.get(k_name, (0, k_pcs))
                            key_votes[k_name] = (cnt + 1, k_pcs)
                maj_key_name, maj_pcs = ("", list(range(12)))
                if key_votes:
                    maj_key_name, (_, maj_pcs) = max(key_votes.items(), key=lambda kv: kv[1][0])

                pairs = []
                for s in done_segs:
                    dst_v = vc_dir / f"seg_{s['idx']:02d}_vc.wav"
                    k_name, k_pcs = seg_keys.get(s["idx"], (maj_key_name, maj_pcs))
                    pairs.append(
                        {
                            "src": str(seg_vocals[s["idx"]]),
                            "dst": str(dst_v),
                            "label": f"Đoạn {s['idx']}",
                            "start": float(s["start"]),
                            "end": float(s["end"]),
                            "key_name": k_name,
                            "scale_pcs": k_pcs,
                        }
                    )
                orig_v_path = proj_dir / "vocals.wav"
                await run_seedvc_batch(
                    pairs=pairs,
                    ref_wav=ref_path,
                    orig_vocals=orig_v_path if orig_v_path.is_file() else None,
                    work_dir=vc_dir,
                    steps=seedvc_steps,
                    cfg_rate=seedvc_cfg,
                    semi_tone_shift=seedvc_shift,
                    auto_octave_lock=auto_octave_lock,
                    pitch_snap=pitch_snap,
                    job=job,
                )
                for s in done_segs:
                    dst_v = vc_dir / f"seg_{s['idx']:02d}_vc.wav"
                    if dst_v.is_file():
                        seg_vocals[s["idx"]] = dst_v
                job["logs"].append(f"✅ Đã đồng nhất xong 1 màu giọng & cao độ ({vc_label}) cho cả {len(done_segs)} đoạn!")

        if asm_mode == "original_beat":
            # Đặt từng vocal đúng mốc timestamp lên Beat gốc 100% — KHÔNG cắt mất chữ cuối!
            job["stage"] = "3/3 Ghép Vocal vào Beat gốc 100% (chống cắt chữ cuối) + Master Studio..."
            job["progress"] = 84
            cmd = ["ffmpeg", "-y", "-i", str(beat_wav)]
            fc_parts = [f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={beat_db}dB[beat]"]
            v_labels = []
            # Map idx -> start của đoạn kế tiếp để cho phép đuôi chữ cuối ngân tự nhiên vào khoảng nghỉ
            next_start_map: Dict[int, float] = {}
            for k, seg_item in enumerate(all_segs):
                if k + 1 < len(all_segs):
                    next_start_map[seg_item["idx"]] = float(all_segs[k + 1]["start"])

            for i, s in enumerate(done_segs):
                v_wav = seg_vocals[s["idx"]]
                cmd += ["-i", str(v_wav)]
                in_idx = i + 1
                cur_start = float(s["start"])
                orig_d = max(1.0, float(s["duration"]))
                # Khung trống tối đa an toàn đến ngay trước đoạn kế tiếp (không cắt ngang chữ cuối!)
                nxt_st = next_start_map.get(s["idx"])
                if nxt_st is not None and nxt_st > cur_start + orig_d:
                    slot_max_d = min(orig_d + 3.0, nxt_st - cur_start - 0.12)
                else:
                    slot_max_d = min(orig_d + 3.0, max(orig_d, beat_dur - cur_start)) if beat_dur > cur_start else orig_d + 2.5

                active_end = await asyncio.to_thread(measure_active_vocal_end, v_wav, 0.45)
                flt = ["aformat=sample_rates=48000:channel_layouts=stereo"]
                if active_end > slot_max_d + 0.05:
                    # Chỉ nén nhẹ tối đa 1.12x nếu câu hát thực sự vượt quá khung trống đến đoạn sau
                    ratio = min(1.12, active_end / max(1.0, slot_max_d))
                    if ratio > 1.015:
                        flt.append(f"atempo={ratio:.4f}")
                    trim_d = slot_max_d
                else:
                    trim_d = max(0.5, active_end)
                flt.append(f"atrim=0:{trim_d:.3f}")
                flt.append(f"afade=t=in:st=0:d=0.04,afade=t=out:st={max(0.0, trim_d - 0.08):.3f}:d=0.08")
                delay_ms = max(0, int(round(cur_start * 1000.0)))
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
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg ghép Beat gốc lỗi:\n{proc.stdout.decode('utf-8', 'replace')[-900:]}")
        else:
            # Ghép liền bản phối mới của V1 Flash (nếu có Seed-VC thì trộn lại vocal đã đồng nhất vào nhạc nền của từng đoạn)
            job["stage"] = f"3/3 Đang nối mượt {len(done_segs)} đoạn phối mới của V1 Flash..."
            job["progress"] = 84
            mix_inputs: List[Path] = []
            if use_seedvc:
                remixed_dir = out_dir / "remixed_segs"
                remixed_dir.mkdir(parents=True, exist_ok=True)
                for s in done_segs:
                    v_w = seg_vocals[s["idx"]]
                    b_w = seg_beats.get(s["idx"])
                    dst_m = remixed_dir / f"seg_{s['idx']:02d}_mix.wav"
                    if b_w and b_w.is_file():
                        fc_m = (
                            f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={beat_db}dB[b];"
                            f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={vocal_db}dB[v];"
                            "[b][v]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]"
                        )
                        subprocess.run(
                            ["ffmpeg", "-y", "-i", str(b_w), "-i", str(v_w), "-filter_complex", fc_m, "-map", "[out]", str(dst_m)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                        )
                        mix_inputs.append(dst_m)
                    else:
                        mix_inputs.append(v_w)
            else:
                mix_inputs = [proj_dir / f"seg_{s['idx']:02d}_gen.wav" for s in done_segs]

            if len(mix_inputs) == 1:
                shutil.copy2(mix_inputs[0], out_wav)
            else:
                cmd = ["ffmpeg", "-y"]
                for p_in in mix_inputs:
                    cmd += ["-i", str(p_in)]
                fc_parts = []
                cur = "[0:a]"
                for i in range(1, len(mix_inputs)):
                    nxt = f"[{i}:a]"
                    out_lbl = "[out]" if i == len(mix_inputs) - 1 else f"[m{i}]"
                    fc_parts.append(f"{cur}{nxt}acrossfade=d=0.35:c1=tri:c2=tri{out_lbl}")
                    cur = out_lbl
                cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[out]", str(out_wav)]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg nối đoạn lỗi:\n{proc.stdout.decode('utf-8', 'replace')[-900:]}")

        shutil.rmtree(sep_dir, ignore_errors=True)
        shutil.rmtree(out_dir / "seedvc_segs", ignore_errors=True)
        shutil.rmtree(out_dir / "remixed_segs", ignore_errors=True)

        await asyncio.to_thread(convert_wav_to_mp3, out_wav, out_mp3)
        out_dur = probe_audio_duration(out_mp3)
        elapsed = round(time.time() - started, 1)

        mode_lbl = "Beat gốc 100%" if asm_mode == "original_beat" else "Phối mới V1 Flash"
        if vc_label:
            mode_lbl += f" + {vc_label}"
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
    cover_engine: str = Form(""),
    variation_strength: float = Form(1.0),
    lm_mode: str = Form("nanovllm_16"),
    dit_steps: int = Form(32),
    sampler: str = Form("ab3"),
    hissyfilter: float = Form(1.0),
    score_octaves: int = Form(0),
    seed_choice: str = Form("random"),
    sampling_preset: str = Form("creative"),
    section_tag: str = Form("[Verse]"),
    tail_pad: float = Form(0.0),
) -> JSONResponse:
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail=f"Hãy nhập lời tiếng Việt cho Đoạn {seg_idx}!")

    resolved_engine = cover_engine.strip()
    if resolved_engine not in ("full_abc", "audio_rerender", "clean_abc_chords", "clean_abc_nochords"):
        resolved_engine = "clean_abc_nochords" if strip_chords.lower() == "true" else "full_abc"

    engine_labels = {
        "full_abc": "#1 Full ABC Chính hãng",
        "audio_rerender": "#2 Audio Encoder + Rerender",
        "clean_abc_chords": "ABC Lọc V:Ins + Giữ hợp âm",
        "clean_abc_nochords": "ABC Lọc V:Ins + Bỏ hợp âm",
    }
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": f"Đang khởi tạo Đoạn {seg_idx}...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu Cover Đoạn {seg_idx} ({engine_labels.get(resolved_engine, resolved_engine)})..."],
        "result": None,
        "error": None,
    }
    params = {
        "project_id": project_id,
        "seg_idx": seg_idx,
        "lyrics": lyrics,
        "style_preset": style_preset,
        "custom_prompt": custom_prompt,
        "strip_chords": resolved_engine == "clean_abc_nochords",
        "cover_engine": resolved_engine,
        "variation_strength": max(0.3, min(1.0, float(variation_strength))),
        "lm_mode": lm_mode,
        "dit_steps": max(12, min(50, int(dit_steps))),
        "sampler": sampler if sampler in ("ab3", "midpoint", "euler") else "ab3",
        "hissyfilter": max(0.0, min(1.0, float(hissyfilter))),
        "score_octaves": max(-1, min(1, int(score_octaves))),
        "seed_choice": seed_choice,
        "sampling_preset": sampling_preset if sampling_preset in SAMPLING_PRESETS else "creative",
        "section_tag": section_tag.strip() or "[Verse]",
        "tail_pad": max(-1.5, min(2.0, float(tail_pad))),
    }
    asyncio.create_task(run_generate_segment_job(job_id, params))
    return JSONResponse({"ok": True, "job_id": job_id})


@app.post("/api/segments/assemble")
async def api_segments_assemble(
    project_id: str = Form(...),
    assemble_mode: str = Form("original_beat"),
    vocal_db: float = Form(1.5),
    beat_db: float = Form(-1.5),
    seedvc_ref: str = Form("orig_singer"),
    seedvc_custom_ref: str = Form(""),
    seedvc_steps: int = Form(35),
    seedvc_cfg: float = Form(0.7),
    seedvc_shift: int = Form(0),
    auto_octave_lock: str = Form("true"),
    pitch_snap: float = Form(0.45),
) -> JSONResponse:
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    vc_note = "không đổi giọng" if seedvc_ref == "off" else f"đồng nhất giọng Seed-VC ({seedvc_ref})"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang chuẩn bị ghép các đoạn...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu ghép bài hoàn chỉnh ({assemble_mode} · {vc_note})..."],
        "result": None,
        "error": None,
    }
    asyncio.create_task(
        run_assemble_segments_job(
            job_id,
            {
                "project_id": project_id,
                "assemble_mode": assemble_mode,
                "vocal_db": vocal_db,
                "beat_db": beat_db,
                "seedvc_ref": seedvc_ref,
                "seedvc_custom_ref": seedvc_custom_ref,
                "seedvc_steps": seedvc_steps,
                "seedvc_cfg": seedvc_cfg,
                "seedvc_shift": seedvc_shift,
                "auto_octave_lock": auto_octave_lock.lower() == "true",
                "pitch_snap": pitch_snap,
            },
        )
    )
    return JSONResponse({"ok": True, "job_id": job_id})


async def run_whisper_project_job(job_id: str, pid: str) -> None:
    job = JOBS[job_id]
    proj_dir = SEG_PROJECTS_DIR / Path(pid).name
    try:
        async with FLASH_DAEMON_LOCK:
            await unload_flash_daemon(job["logs"])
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


async def run_transcribe_all_segments_job(job_id: str, pid: str) -> None:
    """Chép trước toàn bộ bản nhạc ABC của các đoạn trong 1 lượt để Flash luôn giữ nóng 0s reload khi tạo Đoạn 1..N."""
    job = JOBS[job_id]
    started = time.time()
    proj_dir = SEG_PROJECTS_DIR / Path(pid).name
    try:
        async with FLASH_DAEMON_LOCK:
            await unload_flash_daemon(job["logs"])
        proj = load_seg_project(pid)
        segs = proj.get("segments", [])
        todo = [
            s for s in segs
            if not ((proj_dir / f"seg_{s['idx']:02d}_raw.abc").is_file() and (proj_dir / f"seg_{s['idx']:02d}_raw.abc").stat().st_size > 20)
        ]
        if not todo:
            job["logs"].append("✅ Tất cả các đoạn đã có sẵn bản nhạc ABC — sẵn sàng chạy Flash thường trú 0s chờ!")
            job["result"] = proj
            job["progress"] = 100
            job["stage"] = "✅ Tất cả các đoạn đã có sẵn ABC!"
            job["status"] = "done"
            return

        for k, s in enumerate(todo, 1):
            idx = s["idx"]
            seg_wav = proj_dir / f"seg_{idx:02d}_orig.wav"
            seg_raw_abc = proj_dir / f"seg_{idx:02d}_raw.abc"
            seg_work = proj_dir / f"seg_{idx:02d}_work"
            seg_work.mkdir(parents=True, exist_ok=True)
            job["stage"] = f"🎼 SheetSage2 đang chép sẵn ABC ({k}/{len(todo)}: Đoạn {idx})..."
            job["progress"] = max(8, int(92 * (k - 1) / max(1, len(todo))))
            _, abc_raw, _ = await run_sheetsage2_transcribe(seg_wav, seg_work, False, job)
            seg_raw_abc.write_text(abc_raw, encoding="utf-8")
            s["has_abc"] = True
            save_seg_project(pid, proj)

        elapsed = round(time.time() - started, 1)
        job["logs"].append(
            f"🎉 Đã chép sẵn ABC cho cả {len(todo)} đoạn trong {elapsed}s! Từ giờ Flash sẽ giữ nóng liên tục 0s nạp lại."
        )
        job["result"] = proj
        job["progress"] = 100
        job["stage"] = "✅ Đã chép sẵn ABC toàn bộ các đoạn!"
        job["status"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Lỗi chép ABC hàng loạt: {e}")
    finally:
        free_memory()


@app.post("/api/segments/transcribe_all")
async def api_segments_transcribe_all(project_id: str = Form(...)) -> JSONResponse:
    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang chuẩn bị chép sẵn ABC tất cả đoạn...",
        "progress": 5,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Bắt đầu chép sẵn ABC tất cả đoạn để Flash chạy thường trú 0s chờ nạp..."],
        "result": None,
        "error": None,
    }
    asyncio.create_task(run_transcribe_all_segments_job(job_id, project_id))
    return JSONResponse({"ok": True, "job_id": job_id})


@app.post("/api/segments/trim_tail")
async def api_segments_trim_tail(
    project_id: str = Form(...),
    seg_idx: int = Form(...),
    trim_sec: float = Form(0.5),
    reset: str = Form("false"),
) -> JSONResponse:
    """Cắt/nới nhanh đuôi đoạn (0.2s, luôn cắt sạch từ bản full để không bị double-fade mất tiếng ngân)."""
    pid = Path(project_id).name
    proj_dir = SEG_PROJECTS_DIR / pid
    proj = load_seg_project(pid)
    seg = next((s for s in proj.get("segments", []) if s["idx"] == seg_idx), None)
    if seg is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Đoạn {seg_idx}.")

    out_wav = proj_dir / f"seg_{seg_idx:02d}_gen.wav"
    out_mp3 = proj_dir / f"seg_{seg_idx:02d}_gen.mp3"
    full_wav = proj_dir / f"seg_{seg_idx:02d}_gen_full.wav"
    if not out_wav.is_file():
        raise HTTPException(status_code=400, detail=f"Đoạn {seg_idx} chưa có file âm thanh để cắt.")
    if not full_wav.is_file():
        shutil.copy2(out_wav, full_wav)

    full_dur = probe_audio_duration(full_wav)
    if reset.lower() == "true":
        shutil.copy2(full_wav, out_wav)
    else:
        cur_dur = probe_audio_duration(out_wav)
        # trim_sec > 0 là cắt bớt; trim_sec < 0 là nới lại tiếng ngân từ bản full!
        delta = max(-10.0, min(10.0, float(trim_sec)))
        new_dur = round(max(1.5, min(full_dur, cur_dur - delta)), 2)
        if new_dur >= full_dur - 0.05:
            shutil.copy2(full_wav, out_wav)
        else:
            await asyncio.to_thread(trim_audio_with_fade, full_wav, out_wav, new_dur, 0.28)

    await asyncio.to_thread(convert_wav_to_mp3, out_wav, out_mp3)
    seg["gen_duration"] = probe_audio_duration(out_mp3)
    save_seg_project(pid, proj)
    return JSONResponse({"ok": True, "project": proj, "gen_duration": seg["gen_duration"]})

