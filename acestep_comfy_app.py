import asyncio
import ctypes
import gc
import json
import os
import random
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import websockets
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

COMFY_DIR = Path("/content/ComfyUI")
COMFY_INPUT = COMFY_DIR / "input"
COMFY_OUTPUT = COMFY_DIR / "output" / "audio"
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_WS = os.environ.get("COMFY_WS", "ws://127.0.0.1:8188/ws")
UI_DIR = Path("/content/acestep_comfy_webui")

UNET_NAME = os.environ.get("ACESTEP_UNET", "acestep_v1.5_turbo.safetensors")
CLIP_06B = os.environ.get("ACESTEP_CLIP_1", "qwen_0.6b_ace15.safetensors")
CLIP_17B = os.environ.get("ACESTEP_CLIP_2", "qwen_1.7b_ace15.safetensors")
VAE_NAME = os.environ.get("ACESTEP_VAE", "ace_1.5_vae.safetensors")

for d in (COMFY_INPUT, COMFY_OUTPUT, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ACE-Step 1.5 ComfyUI Studio — FastAPI Mobile UI")
app.mount("/audio", StaticFiles(directory=str(COMFY_OUTPUT)), name="audio")

HISTORY_FILE = COMFY_OUTPUT / "history.json"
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


def normalize_lyrics(raw: str) -> str:
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", normalized)


def probe_audio_duration(path: Path) -> Optional[float]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="ignore").strip()
        dur = float(out)
        if dur > 0:
            return round(dur, 1)
    except Exception:
        pass
    return None


def estimate_duration_from_lyrics(lyrics: str, bpm: int = 100) -> float:
    if not lyrics.strip():
        return 90.0
    vocal_lines = 0
    sections = 0
    for line in lyrics.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"\[[^\]]+\]", s):
            sections += 1
        else:
            vocal_lines += 1
    if vocal_lines == 0:
        return 90.0
    sec_per_line = max(2.8, min(5.8, 4.2 * (96.0 / float(max(50, min(180, bpm))))))
    est = 12.0 + vocal_lines * sec_per_line + max(0, sections - 1) * 3.0
    est_rounded = float(((int(est) + 4) // 5) * 5)
    return max(30.0, min(240.0, est_rounded))


async def free_comfy_memory() -> bool:
    ok = False
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{COMFY_URL}/free",
                json={"unload_models": True, "free_memory": True},
            )
            ok = r.status_code < 400
    except Exception:
        pass
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return ok


def build_acestep_workflow(
    *,
    tags: str,
    lyrics: str,
    seed: int,
    bpm: int,
    duration: float,
    timesignature: str,
    language: str,
    keyscale: str,
    generate_audio_codes: bool,
    lm_cfg_scale: float,
    lm_temperature: float,
    steps: int,
    cfg: float,
    denoise: float,
    audio_format: str,
    filename_prefix: str,
    reference_filename: Optional[str] = None,
) -> Dict[str, Any]:
    wf: Dict[str, Any] = {
        "1": {
            "inputs": {
                "unet_name": UNET_NAME,
                "weight_dtype": "default",
            },
            "class_type": "UNETLoader",
        },
        "2": {
            "inputs": {
                "clip_name1": CLIP_06B,
                "clip_name2": CLIP_17B,
                "type": "ace",
                "device": "default",
            },
            "class_type": "DualCLIPLoader",
        },
        "3": {
            "inputs": {"vae_name": VAE_NAME},
            "class_type": "VAELoader",
        },
        "4": {
            "inputs": {"model": ["1", 0], "shift": 3.0},
            "class_type": "ModelSamplingAuraFlow",
        },
        "5": {
            "inputs": {
                "clip": ["2", 0],
                "tags": tags,
                "lyrics": lyrics,
                "seed": seed,
                "bpm": bpm,
                "duration": float(duration),
                "timesignature": str(timesignature),
                "language": language,
                "keyscale": keyscale,
                "generate_audio_codes": bool(generate_audio_codes),
                "cfg_scale": float(lm_cfg_scale),
                "temperature": float(lm_temperature),
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.0,
            },
            "class_type": "TextEncodeAceStepAudio1.5",
        },
    }

    if reference_filename:
        wf["20"] = {
            "inputs": {"audio": reference_filename},
            "class_type": "LoadAudio",
        }
        wf["21"] = {
            "inputs": {"audio": ["20", 0], "vae": ["3", 0]},
            "class_type": "VAEEncodeAudio",
        }
        wf["22"] = {
            "inputs": {"conditioning": ["5", 0], "latent": ["21", 0]},
            "class_type": "ReferenceTimbreAudio",
        }
        pos_ref = ["22", 0]
        if denoise < 0.999:
            latent_ref = ["21", 0]
        else:
            wf["7"] = {
                "inputs": {"seconds": float(duration), "batch_size": 1},
                "class_type": "EmptyAceStep1.5LatentAudio",
            }
            latent_ref = ["7", 0]
    else:
        pos_ref = ["5", 0]
        wf["7"] = {
            "inputs": {"seconds": float(duration), "batch_size": 1},
            "class_type": "EmptyAceStep1.5LatentAudio",
        }
        latent_ref = ["7", 0]
        denoise = 1.0

    wf["6"] = {
        "inputs": {"conditioning": pos_ref},
        "class_type": "ConditioningZeroOut",
    }
    wf["8"] = {
        "inputs": {
            "seed": seed,
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": float(denoise),
            "model": ["4", 0],
            "positive": pos_ref,
            "negative": ["6", 0],
            "latent_image": latent_ref,
        },
        "class_type": "KSampler",
    }
    wf["9"] = {
        "inputs": {"samples": ["8", 0], "vae": ["3", 0]},
        "class_type": "VAEDecodeAudio",
    }
    if audio_format == "mp3":
        wf["10"] = {
            "inputs": {
                "filename_prefix": filename_prefix,
                "quality": "320k",
                "audio": ["9", 0],
            },
            "class_type": "SaveAudioMP3",
        }
    else:
        wf["10"] = {
            "inputs": {
                "filename_prefix": filename_prefix,
                "audio": ["9", 0],
            },
            "class_type": "SaveAudio",
        }
    return wf


NODE_LABELS = {
    "1": "UNETLoader (Nạp ACE-Step 1.5 Turbo)",
    "2": "DualCLIPLoader (Nạp Qwen 0.6B + 1.7B LM)",
    "3": "VAELoader (Nạp ACE-Step 1.5 VAE)",
    "4": "ModelSamplingAuraFlow (Shift 3.0)",
    "5": "TextEncodeAceStepAudio1.5 (Mã hóa lời & 5Hz LM)",
    "20": "LoadAudio (Đọc file nhạc gốc)",
    "21": "VAEEncodeAudio (Mã hóa nhạc gốc sang latent)",
    "22": "ReferenceTimbreAudio (Gắn tham chiếu Cover)",
    "6": "ConditioningZeroOut (Tạo negative)",
    "7": "EmptyAceStep1.5LatentAudio (Tạo khung audio)",
    "8": "KSampler (Khử nhiễu Flow Matching)",
    "9": "VAEDecodeAudio (Giải mã audio 48 kHz)",
    "10": "SaveAudio (Xuất file nhạc)",
}


async def run_comfy_job(job_id: str, workflow: Dict[str, Any], meta: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    client_id = str(uuid.uuid4())
    started = time.time()

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{COMFY_URL}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            if resp.status_code >= 400:
                job["status"] = "error"
                job["error"] = resp.text
                job["logs"].append(f"❌ ComfyUI từ chối workflow: {resp.text[:300]}")
                return
            prompt_id = resp.json()["prompt_id"]
            job["prompt_id"] = prompt_id

        job["logs"].append(
            f"[{time.strftime('%H:%M:%S')}] Đã gửi task {prompt_id} "
            f"({meta['task_type']}, lang={meta['language']}, dur={meta['duration']}s ({meta['duration_source']}), "
            f"steps={meta['steps']}, lm={meta['generate_audio_codes']}, denoise={meta['denoise']})"
        )

        ws_closed_early = False
        try:
            async with websockets.connect(
                f"{COMFY_WS}?clientId={client_id}",
                max_size=None,
                ping_interval=None,
                ping_timeout=None,
                close_timeout=10,
            ) as ws:
                while True:
                    raw = await ws.recv()
                    if not isinstance(raw, str):
                        continue
                    ev = json.loads(raw)
                    etype = ev.get("type")
                    edata = ev.get("data", {})

                    if etype == "execution_error" and edata.get("prompt_id") == prompt_id:
                        msg = edata.get("exception_message", "Unknown ComfyUI error")
                        job["status"] = "error"
                        job["error"] = msg
                        job["logs"].append(f"❌ Lỗi tại node {edata.get('node_id')}: {msg}")
                        return

                    if etype == "progress" and edata.get("prompt_id") == prompt_id:
                        val = edata.get("value", 0)
                        mx = max(1, edata.get("max", 1))
                        job["progress"] = round(val / mx * 100)

                    if etype == "executing" and edata.get("prompt_id") == prompt_id:
                        node_id = edata.get("node")
                        if node_id is None:
                            break
                        label = NODE_LABELS.get(str(node_id), f"Node {node_id}")
                        job["stage"] = label
                        job["logs"].append(f"▶️ [{time.strftime('%H:%M:%S')}] {label}")
        except Exception as ws_err:
            ws_closed_early = True
            job["logs"].append(f"⚠️ WebSocket ngắt sớm ({ws_err}) — chuyển sang kiểm tra /history...")

        item: Dict[str, Any] = {}
        async with httpx.AsyncClient(timeout=30.0) as client:
            for _ in range(180 if ws_closed_early else 15):
                hist = (await client.get(f"{COMFY_URL}/history/{prompt_id}")).json()
                if prompt_id in hist:
                    item = hist[prompt_id]
                    break
                await asyncio.sleep(2.0 if ws_closed_early else 0.6)

        status_info = item.get("status", {})
        if status_info.get("status_str") == "error":
            job["status"] = "error"
            job["error"] = f"ComfyUI báo lỗi: {status_info.get('messages', [])}"
            job["logs"].append(f"❌ {job['error']}")
            return

        outputs = item.get("outputs", {})
        audio_info = None
        for node_out in outputs.values():
            if isinstance(node_out, dict) and node_out.get("audio"):
                audio_info = node_out["audio"][0]
                break

        if not audio_info:
            job["status"] = "error"
            job["error"] = "ComfyUI hoàn tất nhưng không tìm thấy file audio đầu ra."
            return

        fname = audio_info["filename"]
        subfolder = audio_info.get("subfolder", "")
        rel_url = f"/audio/{fname}" if subfolder in ("", "audio") else f"/audio/{subfolder}/{fname}"
        elapsed = round(time.time() - started, 1)

        entry = {
            "id": str(int(time.time() * 1000)),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "filename": fname,
            "url": rel_url,
            "prompt": meta["tags"],
            "lyrics": meta["lyrics"],
            "task_type": meta["task_type"],
            "language": meta["language"],
            "seed": meta["seed"],
            "duration": meta["duration"],
            "elapsed": elapsed,
        }
        history = load_history()
        history.insert(0, entry)
        save_history(history[:100])

        job["track"] = entry
        job["progress"] = 100
        job["elapsed"] = elapsed
        job["stage"] = "✅ Hoàn tất!"
        job["status"] = "done"
        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s → {fname}")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")
    finally:
        freed = await free_comfy_memory()
        job["logs"].append("🧹 Đã tự động xả RAM & VRAM ComfyUI!" if freed else "🧹 Đã dọn RAM cục bộ.")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{COMFY_URL}/system_stats")
        stats = r.json() if r.status_code == 200 else {}
        return {"status": "ok", "comfy_ready": r.status_code == 200, "stats": stats}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "offline", "comfy_ready": False, "error": str(e)})


@app.post("/api/free")
async def api_free():
    ok = await free_comfy_memory()
    return {"ok": ok}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    ext = Path(file.filename or "song.mp3").suffix or ".mp3"
    safe = f"src_{int(time.time() * 1000)}{ext}"
    dst = COMFY_INPUT / safe
    with dst.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    duration = probe_audio_duration(dst)
    return {"filename": safe, "original": file.filename, "duration": duration}


@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    lyrics: str = Form(...),
    language: str = Form("vi"),
    task_type: str = Form("text2music"),
    duration: int = Form(-1),
    bpm: int = Form(100),
    keyscale: str = Form("C major"),
    timesignature: str = Form("4"),
    generate_audio_codes: str = Form("auto"),
    steps: int = Form(8),
    cfg: float = Form(1.0),
    denoise: float = Form(0.85),
    lm_cfg_scale: float = Form(2.0),
    lm_temperature: float = Form(0.85),
    audio_format: str = Form("mp3"),
    seed: int = Form(-1),
    reference_filename: str = Form(""),
):
    clean_tags = prompt.strip()
    clean_lyrics = normalize_lyrics(lyrics)
    if not clean_tags and not clean_lyrics:
        raise HTTPException(status_code=400, detail="Vui lòng nhập Style prompt hoặc Lời bài hát.")

    active_seed = random.randint(1, 2**31 - 1) if (seed is None or int(seed) < 0) else int(seed)
    ref_file = reference_filename.strip()
    has_ref = bool(ref_file and (COMFY_INPUT / ref_file).exists())
    eff_task = "cover" if (task_type == "cover" and has_ref) else "text2music"

    if duration is not None and int(duration) > 0:
        eff_duration = float(duration)
        duration_source = "user"
    elif eff_task == "cover":
        probed = probe_audio_duration(COMFY_INPUT / ref_file)
        if probed:
            eff_duration = min(300.0, max(10.0, probed))
            duration_source = "src_audio"
        else:
            eff_duration = estimate_duration_from_lyrics(clean_lyrics, int(bpm))
            duration_source = "est_lyrics"
    else:
        eff_duration = estimate_duration_from_lyrics(clean_lyrics, int(bpm))
        duration_source = "est_lyrics"

    if generate_audio_codes == "on":
        use_lm = True
    elif generate_audio_codes == "off":
        use_lm = False
    else:
        # Theo thiết kế gốc của ComfyUI: bật 5Hz LM khi Text-to-Music, tắt khi dùng Audio Reference (Cover)
        use_lm = (eff_task != "cover")

    eff_denoise = float(denoise) if eff_task == "cover" else 1.0
    job_id = uuid.uuid4().hex[:10]
    prefix = f"audio/acestep_{int(time.time())}_{job_id}"

    wf = build_acestep_workflow(
        tags=clean_tags,
        lyrics=clean_lyrics,
        seed=active_seed,
        bpm=int(bpm),
        duration=eff_duration,
        timesignature=str(timesignature),
        language=language.strip() or "vi",
        keyscale=keyscale.strip() or "C major",
        generate_audio_codes=use_lm,
        lm_cfg_scale=float(lm_cfg_scale),
        lm_temperature=float(lm_temperature),
        steps=int(steps),
        cfg=float(cfg),
        denoise=eff_denoise,
        audio_format=audio_format.strip().lower(),
        filename_prefix=prefix,
        reference_filename=ref_file if eff_task == "cover" else None,
    )

    meta = {
        "tags": clean_tags,
        "lyrics": clean_lyrics,
        "task_type": eff_task,
        "language": language,
        "seed": active_seed,
        "duration": eff_duration,
        "duration_source": duration_source,
        "steps": int(steps),
        "generate_audio_codes": use_lm,
        "denoise": eff_denoise,
    }
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang gửi workflow sang ComfyUI...",
        "progress": 5,
        "logs": [],
        "track": None,
        "error": "",
    }
    asyncio.create_task(run_comfy_job(job_id, wf, meta))
    return {"job_id": job_id, "seed": active_seed, "task_type": eff_task, "duration": eff_duration}


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Không tìm thấy job.")
    return JOBS[job_id]


@app.get("/api/library")
async def get_library():
    return {"items": load_history()}


@app.delete("/api/library/{track_id}")
async def delete_track(track_id: str):
    items = load_history()
    kept = []
    for it in items:
        if it.get("id") == track_id:
            p = COMFY_OUTPUT / it.get("filename", "")
            if p.exists():
                p.unlink()
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}
