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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ACE_URL = os.environ.get("ACE_URL", "http://127.0.0.1:8001")
WORK_DIR = Path("/content/acestep_workspace")
UPLOAD_DIR = WORK_DIR / "uploads"
OUT_DIR = WORK_DIR / "outputs"
UI_DIR = Path("/content/acestep_webui")

for d in (UPLOAD_DIR, OUT_DIR, UI_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ACE-Step 1.5 Studio — FastAPI Mobile UI")
app.mount("/files/out", StaticFiles(directory=str(OUT_DIR)), name="out")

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


def estimate_duration_from_lyrics(lyrics: str, bpm: Optional[int] = None) -> float:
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
    sec_per_line = 4.2
    if bpm and 50 <= bpm <= 180:
        sec_per_line = max(2.8, min(5.8, 4.2 * (96.0 / float(bpm))))
    est = 10.0 + vocal_lines * sec_per_line + max(0, sections - 1) * 3.0
    # Làm tròn lên bội số 5 giây và giữ trong khoảng an toàn [30, 240]
    est_rounded = float(((int(est) + 4) // 5) * 5)
    return max(30.0, min(240.0, est_rounded))


def free_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


async def run_ace_job(
    job_id: str,
    task_id: str,
    meta: Dict[str, Any],
) -> None:
    job = JOBS[job_id]
    started = time.time()
    job["task_id"] = task_id
    dur_note = f"{meta['duration']}s ({meta.get('duration_source', 'user')})" if meta.get("duration", -1) > 0 else "auto"
    job["logs"].append(
        f"[{time.strftime('%H:%M:%S')}] Đã gửi task {task_id} "
        f"({meta['task_type']}, lang={meta['vocal_language']}, dur={dur_note}, "
        f"steps={meta.get('steps')}, cfg={meta.get('cfg')}, lines={meta.get('lyric_lines')})"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            for tick in range(360):  # toi da ~12 phut
                await asyncio.sleep(2.0)
                r = await client.post(
                    f"{ACE_URL}/query_result",
                    json={"task_id_list": [task_id]},
                )
                if r.status_code >= 400:
                    job["logs"].append(f"⚠️ query_result HTTP {r.status_code}: {r.text[:200]}")
                    continue

                payload = r.json()
                data_list = payload.get("data") or []
                if not data_list:
                    continue
                row = data_list[0]
                status_code = int(row.get("status", 0))

                if status_code == 0:
                    job["stage"] = "ACE-Step 1.5 đang sáng tác..."
                    job["progress"] = min(90, 15 + tick * 2)
                    continue

                if status_code == 2:
                    job["status"] = "error"
                    job["error"] = str(row.get("result") or "ACE-Step trả về trạng thái thất bại.")
                    job["logs"].append(f"❌ Thất bại: {job['error']}")
                    api_log = Path("/content/acestep_api.log")
                    if api_log.exists():
                        tail = "\n".join(api_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
                        job["logs"].append("--- Log cuối /content/acestep_api.log ---\n" + tail)
                    return

                if status_code == 1:
                    raw_result = row.get("result")
                    items = json.loads(raw_result) if isinstance(raw_result, str) else (raw_result or [])
                    if not items:
                        job["status"] = "error"
                        job["error"] = "Task hoàn tất nhưng không có file audio."
                        return

                    saved_tracks: List[Dict[str, Any]] = []
                    history = load_history()
                    elapsed = round(time.time() - started, 1)

                    for idx, it in enumerate(items):
                        file_url = it.get("file", "")
                        if not file_url:
                            continue
                        full_url = file_url if file_url.startswith("http") else f"{ACE_URL}{file_url}"
                        aud_resp = await client.get(full_url, timeout=120.0)
                        if aud_resp.status_code >= 400:
                            job["logs"].append(f"⚠️ Không tải được audio {idx+1}: HTTP {aud_resp.status_code}")
                            continue

                        ext = meta.get("audio_format", "mp3").lower()
                        if ext not in {"mp3", "flac", "wav", "opus"}:
                            ext = "mp3"
                        fname = f"acestep_{int(time.time())}_{job_id}_{idx}.{ext}"
                        (OUT_DIR / fname).write_bytes(aud_resp.content)

                        entry = {
                            "id": f"{int(time.time() * 1000)}_{idx}",
                            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "filename": fname,
                            "url": f"/files/out/{fname}",
                            "prompt": meta["prompt"],
                            "lyrics": meta["lyrics"],
                            "task_type": meta["task_type"],
                            "vocal_language": meta["vocal_language"],
                            "seed": it.get("seed_value", meta["seed"]),
                            "cover_strength": meta["audio_cover_strength"],
                            "elapsed": elapsed,
                        }
                        history.insert(0, entry)
                        saved_tracks.append(entry)

                    if not saved_tracks:
                        job["status"] = "error"
                        job["error"] = "Không tải được file audio kết quả từ ACE-Step API."
                        return

                    save_history(history[:100])
                    job["tracks"] = saved_tracks
                    job["progress"] = 100
                    job["elapsed"] = elapsed
                    job["stage"] = "✅ Hoàn tất!"
                    job["status"] = "done"
                    job["logs"].append(f"🎉 Hoàn tất {len(saved_tracks)} bản trong {elapsed}s!")
                    return

        job["status"] = "error"
        job["error"] = "Quá thời gian chờ ACE-Step 1.5."
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["logs"].append(f"❌ Ngoại lệ: {e}")
    finally:
        free_memory()


@app.get("/", response_class=HTMLResponse)
async def index():
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{ACE_URL}/health")
        return {"status": "ok", "ace_ready": r.status_code == 200}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "offline", "ace_ready": False, "error": str(e)})


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    ext = Path(file.filename or "song.mp3").suffix or ".mp3"
    safe = f"src_{int(time.time() * 1000)}{ext}"
    dst = UPLOAD_DIR / safe
    with dst.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    duration = probe_audio_duration(dst)
    return {"filename": safe, "path": str(dst), "original": file.filename, "duration": duration}


@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    lyrics: str = Form(...),
    vocal_language: str = Form("vi"),
    task_type: str = Form("text2music"),
    audio_duration: int = Form(-1),
    inference_steps: int = Form(32),
    guidance_scale: float = Form(7.0),
    audio_cover_strength: float = Form(0.8),
    cover_noise_strength: float = Form(0.2),
    bpm: str = Form(""),
    audio_format: str = Form("mp3"),
    batch_size: int = Form(1),
    seed: int = Form(-1),
    src_audio_path: str = Form(""),
):
    clean_prompt = prompt.strip()
    clean_lyrics = normalize_lyrics(lyrics)
    if not clean_prompt and not clean_lyrics:
        raise HTTPException(status_code=400, detail="Vui lòng nhập Style prompt hoặc Lời bài hát.")

    use_random = seed is None or int(seed) < 0
    active_seed = random.randint(1, 2**31 - 1) if use_random else int(seed)
    src_path_obj = Path(src_audio_path.strip()) if src_audio_path.strip() else None
    has_src = bool(src_path_obj and src_path_obj.exists())
    eff_task = task_type if (task_type == "cover" and has_src) else "text2music"
    bpm_int = int(bpm.strip()) if bpm.strip().isdigit() else None

    # FIX: Khi ACESTEP_INIT_LLM=false và audio_duration=-1, ACE-Step 1.5 gặp lỗi:
    # batch_prep.py để calculated_duration=None -> metadata_utils.py chèn "- duration: 30 seconds"
    # vào text prompt, trong khi padding_utils.py cấp canvas 120s -> lệch thời lượng, cắt chữ/cắt câu.
    if audio_duration is not None and int(audio_duration) > 0:
        eff_duration = float(audio_duration)
        duration_source = "user"
    elif eff_task == "cover" and src_path_obj is not None:
        probed = probe_audio_duration(src_path_obj)
        if probed:
            eff_duration = probed
            duration_source = "src_audio"
        else:
            eff_duration = estimate_duration_from_lyrics(clean_lyrics, bpm_int)
            duration_source = "est_lyrics"
    else:
        eff_duration = estimate_duration_from_lyrics(clean_lyrics, bpm_int)
        duration_source = "est_lyrics"

    vocal_lines_count = sum(
        1 for ln in clean_lyrics.splitlines()
        if ln.strip() and not re.fullmatch(r"\[[^\]]+\]", ln.strip())
    )

    body: Dict[str, Any] = {
        "prompt": clean_prompt,
        "lyrics": clean_lyrics,
        "model": os.environ.get("ACESTEP_CONFIG_PATH", "acestep-v15-sft"),
        "vocal_language": vocal_language.strip() or "vi",
        "task_type": eff_task,
        "thinking": False,
        "use_cot_caption": False,
        "use_cot_language": False,
        "audio_duration": eff_duration,
        "inference_steps": int(inference_steps),
        "guidance_scale": float(guidance_scale),
        "audio_format": audio_format.strip().lower(),
        "batch_size": max(1, min(4, int(batch_size))),
        "use_random_seed": use_random,
        "seed": active_seed,
        "audio_cover_strength": float(audio_cover_strength) if eff_task == "cover" else 1.0,
        "cover_noise_strength": float(cover_noise_strength) if eff_task == "cover" else 0.0,
    }
    if bpm_int is not None:
        body["bpm"] = bpm_int
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            if eff_task == "cover" and src_path_obj is not None:
                form_data = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in body.items()}
                with src_path_obj.open("rb") as f:
                    resp = await client.post(
                        f"{ACE_URL}/release_task",
                        data=form_data,
                        files={"src_audio": (src_path_obj.name, f, "application/octet-stream")},
                    )
            else:
                resp = await client.post(f"{ACE_URL}/release_task", json=body)
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        res_json = resp.json()
        task_id = (res_json.get("data") or {}).get("task_id")
        if not task_id:
            raise HTTPException(status_code=500, detail=f"Không nhận được task_id: {res_json}")
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Không kết nối được ACE-Step API ({ACE_URL}): {e}")

    job_id = uuid.uuid4().hex[:10]
    meta = {
        "prompt": clean_prompt,
        "lyrics": clean_lyrics,
        "task_type": eff_task,
        "vocal_language": vocal_language,
        "audio_cover_strength": audio_cover_strength,
        "audio_format": audio_format,
        "seed": active_seed,
        "duration": eff_duration,
        "duration_source": duration_source,
        "steps": int(inference_steps),
        "cfg": float(guidance_scale),
        "lyric_lines": vocal_lines_count,
    }
    JOBS[job_id] = {
        "id": job_id,
        "task_id": task_id,
        "status": "running",
        "stage": "Đang xếp hàng trên ACE-Step 1.5...",
        "progress": 10,
        "logs": [],
        "tracks": [],
        "error": "",
    }
    asyncio.create_task(run_ace_job(job_id, task_id, meta))
    return {
        "job_id": job_id,
        "task_id": task_id,
        "seed": active_seed,
        "task_type": eff_task,
        "duration": eff_duration,
        "duration_source": duration_source,
    }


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
            p = OUT_DIR / it.get("filename", "")
            if p.exists():
                p.unlink()
        else:
            kept.append(it)
    save_history(kept)
    return {"ok": True}
