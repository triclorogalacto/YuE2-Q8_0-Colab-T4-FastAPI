# AI Music & Cover Studio — Google Colab T4 (FastAPI Mobile UI + Pinggy)

Bộ 7 notebook **1 cell duy nhất** chạy mượt trên **Google Colab Free T4 GPU** (6 bản dùng giao diện **FastAPI Mobile Web UI** + **Pinggy Tunnel**, 1 bản dùng **Gradio UI gốc** kèm 5Hz LM).

## Mở trực tiếp trên Google Colab

| Notebook | Mô tả | Mở Colab |
|---|---|---|
| **`ACE_Music_V1_Flash_Colab_T4.ipynb`** | **⭐ Mới nhất (12/2026) — ACE Music V1 Flash + SheetSage2**: Model **#1 giọng hát (vượt Suno V6)**, hỗ trợ **tiếng Việt chính thức (`vi`)**, 48kHz Stereo. Tự chép giai điệu + hợp âm ABC bằng `SheetSage2` để Cover nhạc ngoại → tiếng Việt, tối ưu riêng T4 15GB (`--staged`, `LOW_VRAM`, vá FP16 SM 7.5, tự xả RAM/VRAM) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Music_V1_Flash_Colab_T4.ipynb) |
| **`Vocal_MIDI_Studio_Colab_T4.ipynb`** | **Trọn gói Cover Việt trên điện thoại (Không cần PC)**: `Demucs` tách Beat gốc + **`openvpi/GAME-1.0-large`** trích MIDI + **`DiffSinger Tiếng Việt` (`warble` + voicebank `LIEE MM2.8` + `dsdict-vi`)** tự hát khóa từng nốt → tự trộn Beat gốc | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/Vocal_MIDI_Studio_Colab_T4.ipynb) |
| **`ACE_Step_1_5_ComfyUI_T4_FastAPI.ipynb`** | ACE-Step 1.5 chạy trên ComfyUI chính chủ (4 file split `Comfy-Org`, kèm **5Hz LM 1.7B**, hỗ trợ `text2music` + `cover` qua `ReferenceTimbreAudio`, **tự xả RAM/VRAM `/free`**) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Step_1_5_ComfyUI_T4_FastAPI.ipynb) |
| **`ACE_Step_1_5_Chucky_Gradio_T4.ipynb`** | ACE-Step 1.5 Gradio UI gốc (theo AI With Chucky), **bật sẵn 5Hz LM** (`backend=pt`, `eager` attention, `acestep-v15-turbo`), link `gradio.live` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Step_1_5_Chucky_Gradio_T4.ipynb) |
| **`ACE_Step_1_5_Colab_T4_FastAPI.ipynb`** | ACE-Step 1.5 (`acestep-v15-sft`), hỗ trợ `cover` + `text2music` tiếng Việt (`vi`), chạy `torch.float32` ổn định trên T4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Step_1_5_Colab_T4_FastAPI.ipynb) |
| **`Cover_Vi_Demucs_SeedVC_Colab_T4.ipynb`** | Pipeline `Demucs` (tách beat/vocal) + `YuE2` (tự tạo vocal Việt) + `Seed-VC` (đổi màu giọng) + `ffmpeg` mix | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/Cover_Vi_Demucs_SeedVC_Colab_T4.ipynb) |
| **`YuE2_Q8_0_Colab_T4_FastAPI.ipynb`** | YuE2 Studio chạy qua backend ComfyUI FP16 headless (Text-to-Music & AI Cover với `SheetSage2`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/YuE2_Q8_0_Colab_T4_FastAPI.ipynb) |

## Cách sử dụng
1. Nhấn nút **Open In Colab** ở notebook bạn muốn dùng.
2. Vào **Runtime → Change runtime type → T4 GPU**.
3. Bấm **Play** ở **1 cell duy nhất** trong notebook.
4. Nhấn link **Mở Web UI** (`https://....free.pinggy.link` hoặc `https://....gradio.live`) hiện ra ở cuối cell.

## Cấu trúc mã nguồn
- `ACE_Music_V1_Flash_Colab_T4.ipynb` / `acemusic_flash_app.py` / `acemusic_flash_index.html` — **ACE Music V1 Flash (48kHz Stereo, tiếng Việt chính thức)** + `SheetSage2` Cover (ABC score, tái sử dụng ABC, auto-fallback FP16)
- `Vocal_MIDI_Studio_Colab_T4.ipynb` / `midi_app.py` / `midi_index.html` — Tách Beat/Vocal (`Demucs`) + Trích MIDI (`openvpi/GAME`) + **AI Hát Tiếng Việt (`DiffSinger` / `warble` + `LIEE MM2.8`)** + Trộn nhạc studio
- `ACE_Step_1_5_ComfyUI_T4_FastAPI.ipynb` / `acestep_comfy_app.py` / `acestep_comfy_index.html` — ACE-Step 1.5 trên ComfyUI (native nodes + 5Hz LM + auto `/free`)
- `ACE_Step_1_5_Chucky_Gradio_T4.ipynb` — ACE-Step 1.5 Gradio UI gốc (5Hz LM, `pt`, T4-safe)
- `ACE_Step_1_5_Colab_T4_FastAPI.ipynb` / `acestep_app.py` / `acestep_index.html` — ACE-Step 1.5 Studio
- `Cover_Vi_Demucs_SeedVC_Colab_T4.ipynb` / `seedvc_app.py` / `seedvc_index.html` — AI Cover VN (`Demucs` + `YuE2` + `Seed-VC`)
- `YuE2_Q8_0_Colab_T4_FastAPI.ipynb` / `app.py` / `index.html` — YuE2 Studio (ComfyUI FP16)
