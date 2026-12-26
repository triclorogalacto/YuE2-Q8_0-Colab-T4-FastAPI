"""Mobile-first FastAPI WebUI driving native ComfyUI (ACE Music V1 Flash + SheetSage2 + YuE2).

- 100% native ComfyUI execution via http://127.0.0.1:8188 API.
- Zero segment cutting, zero custom model patches, 100% official Comfy-Org default parameters.
"""

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/content/ComfyUI"))
COMFY_INPUT_DIR = COMFY_DIR / "input"
COMFY_OUTPUT_DIR = COMFY_DIR / "output"
COMFY_LOG_PATH = Path(os.environ.get("COMFY_LOG_PATH", "/content/comfyui.log"))

DATA_DIR = Path(os.environ.get("WEBUI_DATA_DIR", "/content/comfy_mobile_data"))
OUT_DIR = DATA_DIR / "outputs"
HISTORY_FILE = DATA_DIR / "history.json"
for _d in (COMFY_INPUT_DIR, COMFY_OUTPUT_DIR, DATA_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CKPT_FLASH = "ace_music_v1_flash_int8_convrot.safetensors"
CKPT_YUE2 = "yue2_3b_int8_convrot.safetensors"
ENC_SHEETSAGE2 = "sheetsage2_bf16.safetensors"

WORKFLOW_LABELS: Dict[str, str] = {
    "cover_flash_yue2": "01 · Cover Nguyên Bài (Comfy-Org: SheetSage2 → ACE Flash → YuE2 3B)",
    "cover_flash_pure": "02 · Cover Nguyên Bài Thuần Flash (SheetSage2 → ACE Flash)",
    "t2m_flash_pure": "03 · Tạo Bài Mới Thuần ACE Flash",
    "t2m_flash_yue2": "04 · Tạo Bài Mới (ACE Flash → YuE2 3B)",
}

NODE_TITLES: Dict[str, str] = {
    "1": "Nạp model ACE Music V1 Flash",
    "2": "Nạp model YuE2 3B",
    "3": "Nạp SheetSage2 Audio Encoder",
    "4": "Đọc file nhạc gốc (LoadAudio)",
    "5": "SheetSage2 đang chép giai điệu sang ABC...",
    "6": "ACE Music V1 Flash đang sáng tác & sinh audio codes...",
    "7": "YuE2 đang mã hóa audio codes từ Flash...",
    "8": "Khởi tạo Audio Latent",
    "9": "Chuẩn bị Conditioning",
    "10": "KSampler đang dựng sóng âm thanh...",
    "11": "VAEDecodeAudio đang giải mã 48kHz stereo...",
    "12": "SaveAudio đang xuất file FLAC 48kHz...",
}

JOBS: Dict[str, Dict[str, Any]] = {}
HISTORY_LOCK = asyncio.Lock()

app = FastAPI(title="ACE Music V1 Flash · ComfyUI Mobile Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=str(DATA_DIR)), name="files")


def _http_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 15.0) -> Any:
    url = f"{COMFY_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
        raise RuntimeError(f"ComfyUI HTTP {e.code}: {body[:800]}") from e
    except Exception as e:
        raise RuntimeError(f"Không kết nối được ComfyUI ({url}): {e}") from e


def probe_audio_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return max(0.0, float(out.decode("utf-8", errors="ignore").strip() or 0.0))
    except Exception:
        return 0.0


def convert_to_mp3(src_audio: Path, dst_mp3: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src_audio),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(dst_mp3),
        ],
        check=True,
        timeout=180,
    )


def load_history() -> List[Dict[str, Any]]:
    if HISTORY_FILE.is_file():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def save_history(items: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(items[:80], ensure_ascii=False, indent=2), encoding="utf-8")


def build_comfy_prompt(
    *,
    workflow: str,
    caption: str,
    lyrics: str,
    duration: float,
    seed: int,
    audio_filename: str,
    sheetsage_mode: str,
    filename_prefix: str,
) -> Dict[str, Any]:
    """Xây dựng graph JSON API 100% đúng chuẩn Comfy-Org, KHÔNG tự ý sửa tham số mặc định của model."""
    dur = round(max(4.0, min(600.0, float(duration))), 2)
    ss_mode = "full" if sheetsage_mode == "full" else "melody"
    is_cover = workflow in ("cover_flash_yue2", "cover_flash_pure")
    use_yue2 = workflow in ("cover_flash_yue2", "t2m_flash_yue2")

    prompt: Dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": CKPT_FLASH},
        },
    }

    flash_inputs: Dict[str, Any] = {
        "clip": ["1", 1],
        "caption": caption,
        "lyrics": lyrics,
        "duration": dur,
        "seed": seed,
        "use_abc": False if is_cover else True,
    }

    if is_cover:
        if not audio_filename:
            raise ValueError("Chế độ Cover cần tải lên bài hát gốc trước!")
        prompt["3"] = {
            "class_type": "AudioEncoderLoader",
            "inputs": {"audio_encoder_name": ENC_SHEETSAGE2},
        }
        prompt["4"] = {
            "class_type": "LoadAudio",
            "inputs": {"audio": audio_filename},
        }
        prompt["5"] = {
            "class_type": "SheetSage2AudioToABC",
            "inputs": {
                "audio_encoder": ["3", 0],
                "audio": ["4", 0],
                "mode": ss_mode,
            },
        }
        flash_inputs["abc"] = ["5", 0]

    # Toàn bộ sampling/plan_mode/loop_depth để trống (optional=True) → ComfyUI dùng 100% SAMPLING_DEFAULTS chính hãng!
    prompt["6"] = {
        "class_type": "TextEncodeAceMusicFlash",
        "inputs": flash_inputs,
    }

    if use_yue2:
        prompt["2"] = {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": CKPT_YUE2},
        }
        prompt["7"] = {
            "class_type": "YuE2EncodeAceMusicFlashAudioCodes",
            "inputs": {
                "clip": ["2", 1],
                "conditioning": ["6", 0],
                "style": caption,
                "lyrics": lyrics,
            },
        }
        prompt["8"] = {
            "class_type": "EmptyYuE2LatentAudio",
            "inputs": {"seconds": ["7", 1], "batch_size": 1},
        }
        prompt["9"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["7", 0]},
        }
        # 100% mặc định gốc từ Comfy-Org audio_ace_music_flash_cover.json
        prompt["10"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "seed": seed,
                "steps": 32,
                "cfg": 1.0,
                "sampler_name": "dpm_2",
                "scheduler": "sgm_uniform",
                "positive": ["7", 0],
                "negative": ["9", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        }
        prompt["11"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["10", 0], "vae": ["2", 2]},
        }
    else:
        prompt["8"] = {
            "class_type": "EmptyAceMusicFlashLatentAudio",
            "inputs": {"seconds": ["6", 1], "batch_size": 1},
        }
        prompt["9"] = {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["6", 0]},
        }
        # 100% mặc định gốc từ Comfy-Org audio_ace_music_flash.json
        prompt["10"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": seed,
                "steps": 15,
                "cfg": 1.0,
                "sampler_name": "ab3",
                "scheduler": "simple",
                "positive": ["6", 0],
                "negative": ["9", 0],
                "latent_image": ["8", 0],
                "denoise": 1.0,
            },
        }
        prompt["11"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
        }

    prompt["12"] = {
        "class_type": "SaveAudio",
        "inputs": {
            "audio": ["11", 0],
            "filename_prefix": filename_prefix,
        },
    }
    return prompt


def _read_new_comfy_logs(offset: int) -> Tuple[int, List[str]]:
    if not COMFY_LOG_PATH.is_file():
        return offset, []
    try:
        sz = COMFY_LOG_PATH.stat().st_size
        if sz <= offset:
            return offset, []
        with COMFY_LOG_PATH.open("r", encoding="utf-8", errors="ignore") as f:
            f.seek(offset)
            chunk = f.read(65536)
            new_off = f.tell()
        lines = []
        for raw in chunk.splitlines():
            clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw).strip()
            if clean:
                lines.append(clean)
        return new_off, lines
    except Exception:
        return offset, []


async def run_comfy_job(job_id: str, params: Dict[str, Any]) -> None:
    job = JOBS[job_id]
    started = time.time()
    log_offset = COMFY_LOG_PATH.stat().st_size if COMFY_LOG_PATH.is_file() else 0

    try:
        # Xả sạch bộ nhớ/model cũ trong ComfyUI trước khi nhận tác vụ mới (tránh đầy 12.7 GB RAM Colab)
        try:
            await asyncio.to_thread(_http_json, "POST", "/free", {"unload_models": True, "free_memory": True}, 10.0)
        except Exception:
            pass

        workflow = params["workflow"]
        prompt = build_comfy_prompt(
            workflow=workflow,
            caption=params["caption"],
            lyrics=params["lyrics"],
            duration=params["duration"],
            seed=params["seed"],
            audio_filename=params.get("audio_filename", ""),
            sheetsage_mode=params.get("sheetsage_mode", "melody"),
            filename_prefix=f"audio/{job_id}",
        )

        client_id = uuid.uuid4().hex
        job["stage"] = "Đang gửi workflow vào ComfyUI..."
        job["progress"] = 5
        resp = await asyncio.to_thread(
            _http_json,
            "POST",
            "/prompt",
            {"prompt": prompt, "client_id": client_id},
            30.0,
        )
        if resp.get("node_errors"):
            raise RuntimeError(f"ComfyUI báo lỗi node: {json.dumps(resp['node_errors'], ensure_ascii=False)[:1000]}")
        prompt_id = resp.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI không trả prompt_id: {resp}")

        job["prompt_id"] = prompt_id
        job["logs"].append(f"✅ ComfyUI đã nhận tác vụ (prompt_id={prompt_id[:10]} · seed={params['seed']})")
        job["stage"] = "ComfyUI đang chạy (giữ 100% mặc định gốc)..."
        job["progress"] = 12

        # Theo dõi tiến trình qua /history & /queue & log trực tiếp của ComfyUI
        history_item: Optional[Dict[str, Any]] = None
        last_tqdm_push = 0.0
        while True:
            await asyncio.sleep(1.5)
            log_offset, new_lines = _read_new_comfy_logs(log_offset)
            for ln in new_lines[-20:]:
                low = ln.lower()
                is_tqdm = "%|" in ln
                m_pct = re.search(r"(\d+)%\|", ln)
                if "sheetsage" in low:
                    job["stage"] = NODE_TITLES["5"]
                    job["progress"] = max(job["progress"], 20)
                elif "ace music flash" in low and m_pct:
                    pct_val = int(m_pct.group(1))
                    job["stage"] = f"ACE Music V1 Flash đang sinh music tokens ({pct_val}%)..."
                    job["progress"] = max(job["progress"], min(58, 22 + int(pct_val * 0.36)))
                elif "yue2temodel" in low or "yue2" in low:
                    job["stage"] = NODE_TITLES["7"]
                    job["progress"] = max(job["progress"], 62)
                elif "prompt executed" in low:
                    job["progress"] = max(job["progress"], 92)
                elif m_pct:
                    pct_val = int(m_pct.group(1))
                    if job["progress"] >= 58:
                        job["stage"] = f"KSampler đang dựng sóng âm thanh ({pct_val}%)..."
                        job["progress"] = max(job["progress"], min(90, 62 + int(pct_val * 0.28)))
                    else:
                        job["progress"] = max(job["progress"], min(55, 25 + int(pct_val * 0.30)))

                if (not is_tqdm) or (time.time() - last_tqdm_push > 4.0):
                    job["logs"].append(ln[:260])
                    if is_tqdm:
                        last_tqdm_push = time.time()
            if len(job["logs"]) > 200:
                job["logs"] = job["logs"][-200:]

            hist = await asyncio.to_thread(_http_json, "GET", f"/history/{prompt_id}", None, 15.0)
            if isinstance(hist, dict) and prompt_id in hist:
                history_item = hist[prompt_id]
                break

            q = await asyncio.to_thread(_http_json, "GET", "/queue", None, 10.0)
            running = q.get("queue_running") or []
            pending = q.get("queue_pending") or []
            in_run = any(len(x) > 1 and x[1] == prompt_id for x in running)
            in_pend = any(len(x) > 1 and x[1] == prompt_id for x in pending)
            if not in_run and not in_pend:
                # Kiểm tra lại history lần cuối trước khi báo bị hủy
                hist2 = await asyncio.to_thread(_http_json, "GET", f"/history/{prompt_id}", None, 15.0)
                if isinstance(hist2, dict) and prompt_id in hist2:
                    history_item = hist2[prompt_id]
                    break
                raise RuntimeError("Tác vụ đã bị hủy hoặc ComfyUI dừng giữa chừng.")

        status_obj = (history_item or {}).get("status") or {}
        if status_obj.get("status_str") == "error":
            msgs = status_obj.get("messages") or []
            err_detail = json.dumps(msgs, ensure_ascii=False)[:1400]
            raise RuntimeError(f"ComfyUI thực thi lỗi: {err_detail}")

        outputs = (history_item or {}).get("outputs") or {}
        audio_info = None
        for node_out in outputs.values():
            audios = node_out.get("audio") if isinstance(node_out, dict) else None
            if audios:
                audio_info = audios[0]
                break
        if not audio_info:
            raise RuntimeError("ComfyUI chạy xong nhưng không tìm thấy file audio đầu ra!")

        sub = audio_info.get("subfolder") or ""
        fname = audio_info["filename"]
        src_flac = (COMFY_OUTPUT_DIR / sub / fname) if sub else (COMFY_OUTPUT_DIR / fname)
        if not src_flac.is_file():
            raise RuntimeError(f"Không tìm thấy file đầu ra tại {src_flac}")

        job["stage"] = "Đang đóng gói FLAC 48kHz & MP3 320kbps cho điện thoại..."
        job["progress"] = 95
        job_dir = OUT_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        dst_flac = job_dir / f"{job_id}.flac"
        dst_mp3 = job_dir / f"{job_id}.mp3"
        shutil.copy2(src_flac, dst_flac)
        await asyncio.to_thread(convert_to_mp3, dst_flac, dst_mp3)
        out_dur = await asyncio.to_thread(probe_audio_duration, dst_flac)
        elapsed = round(time.time() - started, 1)

        entry = {
            "id": job_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": params.get("title") or WORKFLOW_LABELS.get(workflow, workflow),
            "workflow": workflow,
            "workflow_label": WORKFLOW_LABELS.get(workflow, workflow),
            "seed": params["seed"],
            "duration": round(out_dur, 1),
            "elapsed": elapsed,
            "files": {
                "mp3": f"/files/outputs/{job_id}/{job_id}.mp3",
                "flac": f"/files/outputs/{job_id}/{job_id}.flac",
            },
        }
        async with HISTORY_LOCK:
            hist_list = load_history()
            hist_list.insert(0, entry)
            save_history(hist_list)

        job["logs"].append(f"🎉 Hoàn tất trong {elapsed}s! Thời lượng bài hát: {out_dur:.1f}s (48kHz FLAC + MP3 320k)")
        job["result"] = entry
        job["progress"] = 100
        job["stage"] = "✅ Hoàn tất!"
        job["status"] = "done"
        try:
            await asyncio.to_thread(_http_json, "POST", "/free", {"unload_models": True, "free_memory": True}, 10.0)
        except Exception:
            pass
    except Exception as exc:
        msg = str(exc)
        if "Connection refused" in msg:
            msg += " — ComfyUI có thể vừa bị tràn RAM Colab (12.7 GB) và đang tự khởi động lại; hãy đợi ~15 giây rồi thử lại (hoặc chọn Workflow 02 Thuần Flash nhẹ RAM hơn 3.7 GB)."
        job["status"] = "error"
        job["error"] = msg
        job["stage"] = "❌ Lỗi"
        job["logs"].append(f"❌ {msg}")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = APP_DIR / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def api_health() -> JSONResponse:
    try:
        stats = await asyncio.to_thread(_http_json, "GET", "/system_stats", None, 5.0)
        devs = stats.get("devices") or []
        gpu = devs[0] if devs else {}
        vram_tot = round(float(gpu.get("vram_total", 0)) / (1024**3), 2)
        vram_free = round(float(gpu.get("vram_free", 0)) / (1024**3), 2)
        ckpt_dir = COMFY_DIR / "models" / "checkpoints"
        enc_dir = COMFY_DIR / "models" / "audio_encoders"
        return JSONResponse(
            {
                "ok": True,
                "comfy_online": True,
                "gpu": gpu.get("name", "GPU"),
                "vram_total_gb": vram_tot,
                "vram_free_gb": vram_free,
                "models": {
                    "flash": (ckpt_dir / CKPT_FLASH).is_file(),
                    "yue2": (ckpt_dir / CKPT_YUE2).is_file(),
                    "sheetsage2": (enc_dir / ENC_SHEETSAGE2).is_file(),
                },
            }
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "comfy_online": False, "error": str(exc)}, status_code=503)


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> JSONResponse:
    orig = file.filename or "song.mp3"
    ext = Path(orig).suffix.lower()
    if not re.match(r"^\.[a-z0-9]{1,8}$", ext):
        ext = ".bin"
    uid = f"src_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    raw_dst = COMFY_INPUT_DIR / f"{uid}{ext}"
    total = 0
    with raw_dst.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)

    dur = await asyncio.to_thread(probe_audio_duration, raw_dst)
    if dur <= 0.5:
        raw_dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File không chứa âm thanh hợp lệ hoặc bị hỏng.")

    # Chuẩn hóa các định dạng iOS (.m4a/.aac/.mp4/.mov/không đuôi...) sang WAV 48kHz để LoadAudio của ComfyUI đọc 100% ổn định
    if ext not in (".wav", ".flac", ".mp3", ".ogg"):
        wav_dst = COMFY_INPUT_DIR / f"{uid}.wav"
        try:
            await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(raw_dst),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2",
                    str(wav_dst),
                ],
                check=True,
                timeout=180,
            )
            raw_dst.unlink(missing_ok=True)
            final_dst = wav_dst
        except Exception as exc:
            raw_dst.unlink(missing_ok=True)
            wav_dst.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Không giải mã được file âm thanh: {exc}")
    else:
        final_dst = raw_dst

    return JSONResponse(
        {
            "ok": True,
            "filename": final_dst.name,
            "orig_name": orig,
            "size_bytes": total,
            "duration": round(dur, 1),
        }
    )


@app.post("/api/generate")
async def api_generate(
    workflow: str = Form("cover_flash_yue2"),
    audio_filename: str = Form(""),
    title: str = Form(""),
    sheetsage_mode: str = Form("melody"),
    caption: str = Form(""),
    lyrics: str = Form(""),
    duration: float = Form(180.0),
    seed: str = Form("random"),
) -> JSONResponse:
    if workflow not in WORKFLOW_LABELS:
        raise HTTPException(status_code=400, detail=f"Workflow không hợp lệ: {workflow}")
    if workflow in ("cover_flash_yue2", "cover_flash_pure") and not audio_filename.strip():
        raise HTTPException(status_code=400, detail="Hãy tải file bài hát gốc lên trước khi Cover!")
    if not caption.strip():
        raise HTTPException(status_code=400, detail="Hãy nhập mô tả phong cách (Caption)!")

    seed_clean = (seed or "").strip().lower()
    if seed_clean in ("", "random", "-1"):
        seed_val = random.randint(1, 2_147_483_647)
    else:
        try:
            seed_val = max(0, int(seed_clean))
        except Exception:
            seed_val = random.randint(1, 2_147_483_647)

    job_id = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    JOBS[job_id] = {
        "id": job_id,
        "status": "running",
        "stage": "Đang khởi tạo...",
        "progress": 2,
        "prompt_id": None,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Khởi chạy {WORKFLOW_LABELS[workflow]} (100% mặc định ComfyUI)..."],
        "result": None,
        "error": None,
    }
    params = {
        "workflow": workflow,
        "audio_filename": Path(audio_filename).name if audio_filename.strip() else "",
        "title": title.strip() or (f"Cover · {Path(audio_filename).stem}" if audio_filename else "Bài hát mới"),
        "sheetsage_mode": "full" if sheetsage_mode == "full" else "melody",
        "caption": caption.strip(),
        "lyrics": lyrics.strip(),
        "duration": max(4.0, min(600.0, float(duration))),
        "seed": seed_val,
    }
    asyncio.create_task(run_comfy_job(job_id, params))
    return JSONResponse({"ok": True, "job_id": job_id, "seed": seed_val})


@app.get("/api/job/{job_id}")
def api_job(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return JSONResponse(job)


@app.post("/api/interrupt")
async def api_interrupt() -> JSONResponse:
    try:
        await asyncio.to_thread(_http_json, "POST", "/interrupt", {}, 10.0)
        return JSONResponse({"ok": True})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/free")
async def api_free() -> JSONResponse:
    try:
        await asyncio.to_thread(_http_json, "POST", "/free", {"unload_models": True, "free_memory": True}, 15.0)
        return JSONResponse({"ok": True})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/history")
def api_history() -> JSONResponse:
    return JSONResponse({"ok": True, "items": load_history()})


@app.get("/api/download/{job_id}/{fmt}")
def api_download(job_id: str, fmt: str) -> FileResponse:
    jid = Path(job_id).name
    ext = "flac" if fmt == "flac" else "mp3"
    fpath = OUT_DIR / jid / f"{jid}.{ext}"
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh.")
    media = "audio/flac" if ext == "flac" else "audio/mpeg"
    return FileResponse(
        path=str(fpath),
        media_type=media,
        filename=f"ace_flash_{jid}.{ext}",
        headers={"Content-Disposition": f'attachment; filename="ace_flash_{jid}.{ext}"'},
    )
