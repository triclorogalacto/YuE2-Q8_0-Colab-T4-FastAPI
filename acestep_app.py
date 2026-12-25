import asyncio
import json
import os
import random
import shutil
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


async def run_ace_job(
    job_id: str,
    task_id: str,
    meta: Dict[str, Any],
) -> None:
    job = JOBS[job_id]
    started = time.time()
    job["task_id"] = task_id
    job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Đã gửi task {task_id} ({meta['task_type']}, lang={meta['vocal_language']})")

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
    return {"filename": safe, "path": str(dst), "original": file.filename}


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
    if not prompt.strip() and not lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập Style prompt hoặc Lời bài hát.")

    use_random = seed is None or int(seed) < 0
    active_seed = random.randint(1, 2**31 - 1) if use_random else int(seed)
    eff_task = task_type if (task_type == "cover" and src_audio_path.strip() and Path(src_audio_path).exists()) else "text2music"
    eff_duration = float(audio_duration) if (audio_duration is not None and int(audio_duration) > 0) else -1.0

    body: Dict[str, Any] = {
        "prompt": prompt.strip(),
        "lyrics": lyrics.strip(),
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
        "audio_cover_strength": float(audio_cover_strength),
        "cover_noise_strength": float(cover_noise_strength),
    }
    if bpm.strip().isdigit():
        body["bpm"] = int(bpm.strip())
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            if eff_task == "cover":
                src_path = Path(src_audio_path.strip())
                form_data = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in body.items()}
                with src_path.open("rb") as f:
                    resp = await client.post(
                        f"{ACE_URL}/release_task",
                        data=form_data,
                        files={"src_audio": (src_path.name, f, "application/octet-stream")},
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
        "prompt": prompt.strip(),
        "lyrics": lyrics.strip(),
        "task_type": eff_task,
        "vocal_language": vocal_language,
        "audio_cover_strength": audio_cover_strength,
        "audio_format": audio_format,
        "seed": active_seed,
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
    return {"job_id": job_id, "task_id": task_id, "seed": active_seed, "task_type": eff_task}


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
