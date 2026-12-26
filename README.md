# ⚡ ACE Music V1 Flash · Studio Cover Tiếng Việt (Colab Free T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/YuE2-Q8_0-Colab-T4-FastAPI/blob/main/ACE_Music_V1_Flash_Colab_T4.ipynb)

Notebook 1-cell chạy **ACE Music V1 Flash** (48kHz Stereo · hỗ trợ tiếng Việt chính thức `language="vi"`) kết hợp **SheetSage2**, **Demucs**, **Faster-Whisper** và **Seed-VC** tối ưu cho **Google Colab Free T4 (15GB VRAM)** & giao diện **Web UI Mobile (iPhone/Android)**.

## Tính năng chính
- **✂️ Tự chia đoạn thông minh (0% cắt ngang câu):** Demucs tách Beat gốc 100% + tự cắt đoạn theo khoảng nghỉ vocal + Faster-Whisper hiển thị lời gốc theo mốc giây.
- **🎼 Giữ giai điệu & hợp âm gốc:** SheetSage2 chép bản nhạc ABC cho từng đoạn, tự xóa bè nhạc cụ `V:Ins` để V1 Flash tuân phong cách, giữ hợp âm gốc làm khung neo nhịp.
- **🎯 Bám lời & chống lặp:** Sampling `strict` (`T=0.65, top_k=30, top_p=0.85, pen=1.05`), tự gắn thẻ đoạn (`[Verse]`, `[Chorus]`, ...), bộ đếm mật độ chữ, tuỳ chọn đệm đuôi đoạn (`0s` / `-0.6s` / `+0.8s`), và bộ lọc khử rè chính chủ **Hissyfilter**.
- **🎙️ Đồng nhất 1 giọng & chỉnh cao độ (Seed-VC):** Đồng nhất màu giọng toàn bộ các đoạn theo giọng ca sĩ gốc / 1 đoạn ưng ý / file giọng riêng, tự động **khóa quãng tám (`±12` bán cung)** và **chỉnh phô mượt theo đúng âm giai bài hát** trước khi trộn vào Beat gốc 100%.
- **🧹 Tự xả RAM & VRAM** sau mỗi tác vụ, giao diện 1 chạm tối ưu màn hình điện thoại qua Pinggy tunnel.

## Thành phần kho mã nguồn
- `ACE_Music_V1_Flash_Colab_T4.ipynb` — Notebook Colab 1-cell đầy đủ.
- `acemusic_flash_app.py` — Backend FastAPI + pipeline V1 Flash / SheetSage2 / Demucs / Whisper / Seed-VC.
- `acemusic_flash_index.html` — Giao diện Web UI Mobile.
