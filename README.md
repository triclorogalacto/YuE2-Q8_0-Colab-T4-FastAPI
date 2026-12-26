# 🎵 ACE Music V1 Flash + SheetSage2 + YuE2 — ComfyUI Core + FastAPI Mobile UI (Pinggy · Colab T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Music_V1_Flash_Colab_T4.ipynb)

Chạy **100% lõi ComfyUI chính hãng (`comfyanonymous/ComfyUI`)** phía sau và giao diện **FastAPI tối ưu điện thoại** phía trước, mở công khai qua **Pinggy SSH Tunnel**:
- **Không cắt đoạn:** Xử lý nguyên bài tới 600 giây với cơ chế quản lý VRAM động & CUDA Graphs mặc định của ComfyUI.
- **Không chỉnh sửa model hay tham số mặc định:** Mọi node gửi vào ComfyUI (`SheetSage2AudioToABC`, `TextEncodeAceMusicFlash`, `YuE2EncodeAceMusicFlashAudioCodes`, `KSampler`) đều giữ nguyên 100% thiết lập gốc của `Comfy-Org` để tránh trôi token và lệch phân phối.
- **Thao tác mượt trên iPhone / điện thoại:** Giao diện [comfy_webui_index.html](comfy_webui_index.html) + cầu nối [comfy_webui_app.py](comfy_webui_app.py) cho phép chọn workflow, tải bài hát gốc (tự chuẩn hóa file iOS `.m4a`/`.mp4`...), nhập Caption & Lyrics, theo dõi log trực tiếp, nghe thử và tải MP3 320kbps / FLAC 48kHz.
- **Pinggy tự động nối lại:** Khi đường hầm Pinggy miễn phí hết hạn sau 60 phút, cell Colab tự động mở link Pinggy mới mà **không cần khởi động lại ComfyUI** hay mất model đang nạp.

## Model chính hãng tự động tải (~11.9 GB)
- `ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors` (6.92 GB — `Comfy-Org/ACE-Music-V1-Flash`)
- `ComfyUI/models/checkpoints/yue2_3b_int8_convrot.safetensors` (3.69 GB — `Comfy-Org/YuE2`)
- `ComfyUI/models/audio_encoders/sheetsage2_bf16.safetensors` (1.29 GB — `Comfy-Org/YuE2`)

## 4 Workflow chính hãng tích hợp sẵn
1. **01 · Cover Nguyên Bài (`Comfy-Org`)**: `SheetSage2` → `ACE Music V1 Flash` → `YuE2 3B` (48kHz FLAC + MP3 320k).
2. **02 · Cover Nguyên Bài Thuần Flash**: `SheetSage2` → `ACE Music V1 Flash KSampler` (48kHz FLAC + MP3 320k).
3. **03 · Tạo Bài Mới Thuần ACE Music V1 Flash**.
4. **04 · Tạo Bài Mới (`ACE Music V1 Flash` → `YuE2 3B`)**.

## Cách dùng nhanh trên điện thoại
1. Bấm **Open In Colab** ở trên → chọn **Runtime → Change runtime type → T4 GPU** → chạy cell duy nhất.
2. Chờ link `https://...pinggy...` hiện ra ở cuối cell → chạm để mở giao diện WebUI FastAPI.
3. Chọn workflow **01** hoặc **02**, tải bài hát gốc lên, nhập **Caption** (nhớ có `Vietnamese vocals`), dán toàn bộ **Lyrics** tiếng Việt → bấm **🎵 Tạo nhạc qua ComfyUI**.
