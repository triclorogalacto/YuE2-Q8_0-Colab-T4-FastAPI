# 🎵 ACE Music V1 Flash + SheetSage2 + YuE2 — ComfyUI Native (Colab T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Music_V1_Flash_Colab_T4.ipynb)

Chạy **ACE Music V1 Flash** trực tiếp trên **ComfyUI chính hãng (`comfyanonymous/ComfyUI`)** trên Google Colab T4:
- **Không cắt đoạn:** Xử lý nguyên bài tới 600 giây với cơ chế quản lý VRAM động & CUDA Graphs mặc định của ComfyUI.
- **Không chỉnh sửa model hay tham số mặc định:** Giữ nguyên 100% thiết lập gốc của `Comfy-Org` để tránh trôi token và lệch phân phối.

## Model chính hãng tự động tải (~11.9 GB)
- `ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors` (6.92 GB — `Comfy-Org/ACE-Music-V1-Flash`)
- `ComfyUI/models/checkpoints/yue2_3b_int8_convrot.safetensors` (3.69 GB — `Comfy-Org/YuE2`)
- `ComfyUI/models/audio_encoders/sheetsage2_bf16.safetensors` (1.29 GB — `Comfy-Org/YuE2`)

## 4 Workflow nạp sẵn trong mục `Workflows` của ComfyUI
1. `01_ACE_Music_V1_Flash_YuE2_Cover.json` — Cover nguyên bài chính hãng `Comfy-Org` (`SheetSage2` → `ACE Music V1 Flash` → `YuE2 3B` render 48kHz FLAC).
2. `02_ACE_Music_V1_Flash_Pure_Cover.json` — Cover nguyên bài thuần `ACE Music V1 Flash` (`SheetSage2` → `ACE Music V1 Flash KSampler` → 48kHz FLAC).
3. `03_ACE_Music_V1_Flash_Text2Music.json` — Tạo bài hát mới thuần `ACE Music V1 Flash`.
4. `04_ACE_Music_V1_Flash_YuE2_Text2Music.json` — Tạo bài hát mới `ACE Music V1 Flash + YuE2`.

## Cách dùng nhanh
1. Bấm **Open In Colab** ở trên → chọn Runtime **T4 GPU** → chạy cell duy nhất.
2. Mở link `https://...trycloudflare.com` hiện ra ở cuối cell.
3. Vào **Workflows** → chọn `01_ACE_Music_V1_Flash_YuE2_Cover.json` (hoặc `02_ACE_Music_V1_Flash_Pure_Cover.json`).
4. Tải bài hát gốc vào **LoadAudio**, nhập **Caption** (kèm `Vietnamese vocals`), dán lời nguyên bài vào **Lyrics**, đặt **Maximum duration (seconds)** theo độ dài bài gốc → bấm **Run**.
