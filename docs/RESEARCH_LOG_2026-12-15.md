# Research log 15/12/2026: mask refinement (Infinity-2B) — từ probe cross-attention đến mask đi theo target (r20)

> **Dành cho session sau.** Đọc file này trước khi tiếp tục. Trọng tâm hôm nay là **mask refinement**: cue nào
> định vị được vật, vì sao mask cũ không đổi được tư thế, và cấu hình **r20** (mask đi theo vật mới ngay từ scale
> thô) là hướng đúng. Log hôm qua: `docs/RESEARCH_LOG_2026-12-14.md`. Thiết kế gốc: `docs/CPAM_VAR_EDITING.md`.
>
> ⚠️ `/workspace` **không phải volume**: mọi thứ trong `outputs/` mất khi recycle hoặc destroy instance.

---

## 0. Tóm tắt (đọc nếu chỉ có 1 phút)

1. **Cross-attention định vị tốt, nếu đọc theo từng token.** Map theo token (mỗi token chuẩn hoá về [0,1] trên
   ảnh rồi mean) đạt AUROC khoảng 0.90–0.93 từ **scale 2** (4×4). Map `sum` cũ (cue C hôm qua "gần như hằng số")
   tụt từ 0.89 xuống 0.70 và **bị đảo ngược** ở một số ảnh. Cue D yếu ở scale thô (0.67 ở s2).
2. **Mask bám M0 thì không đổi được tư thế, và nguyên nhân không nằm ở chất lượng cue.** Ở r0–r2, vùng ngoài M bị
   ép về source từ scale 0, nên model chỉ vẽ được trong silhouette cũ. CA chỉ "thấy" vật ở chỗ model được vẽ, nên
   mask tự xác nhận M0. Đây là vòng con gà và quả trứng.
3. **Loose bbox (r3–r5) sai**: vật bị sinh quá to rồi bị mask cắt cụt. Trước đó mình đã đọc nhầm ảnh và kết luận
   ngược lại; đã được người dùng sửa.
4. **Một số tư thế vượt quá prior của Infinity-2B.** Sinh tự do "giraffe eating the grass", "sitting giraffe"
   cũng không ra (đều đứng hoặc chụp cận). Đừng dùng các record này để so sánh config.
5. ✅ **r20 là hướng đúng**: giữ s0–s1 từ source, thả tự do s2–s3 trong M0 nở thêm, target mask lấy **chỉ từ CA
   trên các token nội dung**, blend theo M0 ∪ target. Lần đầu tiên dog ngồi, nằm, ngáp thật, vật cân đối và nằm
   đúng chỗ. gain 0.029 (cao nhất ngang r0), không còn mảng mờ ở giraffe "short neck".
6. Vấn đề còn lại của r20: **mất identity** (dog thành golden retriever, DINO khoảng 0.3–0.4) và **rác ở vùng
   M \ target**. Bật retain sớm hơn trên nền r20 (r22 từ s3, r23 từ s4) **không** đưa identity quay lại.

---

## 1. Trạng thái code (thay đổi hôm nay)

Mọi cờ mới mặc định giữ **hành vi cũ**. File: `infinity/models/cpam_editor.py`, `tools/run_cpam_edit.py`,
`scripts/edit_cpam.sh`.

| Cờ (biến môi trường) | Ý nghĩa | Dùng? |
|---|---|---|
| `REFINE_CA_TOKENS=content` (mới) | Token của `object_prompt` bỏ mạo từ/giới từ, lọc theo **từ** (gom mảnh sentencepiece "▁"). "a jumping dog" → [jumping, dog] | ✅ r20 |
| `REFINE_OBJ_SCALE` (mới, mặc định -1) | Target mask `masks.obj` chỉ lấy từ scale refine ≥ giá trị này | thử ở r17–r19, không giúp |
| `RETAIN_SRC_LOGIT` (mới, mặc định 0) | Cộng hằng số vào logit attention của key source trong soft retain (1.39 = ×4) | ❌ copy source |
| `RETAIN_SRC_ROPE=0` (mới, mặc định 1) | Logit tới key source dùng q/k **chưa xoay RoPE** (so khớp nội dung) | ❌ vỡ texture |
| `KEEP_SCALES` + `LOOSE_REGION` | Nới assert: loose dùng được khi `KEEP_SCALES ≤ REFINE_OBSERVE_START` | ✅ r20 |
| (output) `refine_mask_obj.png` | Target mask cuối được lưu cạnh `refine_mask_pred.png` (M) | sheet vẽ viền hồng |

Công cụ mới:
- `tools/compare_sweep.py <sweep_dir> <out_dir> [run1,run2,...] [scores.csv]`: sheet so sánh mỗi ảnh nguồn,
  có score dưới từng ô, ô tốt nhất được tô, viền xanh lá = M, viền hồng = target mask; kèm `summary_scores.png`.
- `tools/free_gen_check.py <out_dir>`: sinh tự do các prompt tư thế với cùng setting sampling, để kiểm prior.

## 2. Cách chạy

```bash
cd /workspace/LE-VAR && source scripts/env.sh
# 4 ảnh tuning, 15 record tư thế:
NAMES=dog2_standing,dog_01,giraffe,teddy_1 VARIANTS=refine <CỜ...> OUT_DIR=outputs/refine_sweep/<tên> bash scripts/edit_cpam.sh
python3 -I tools/score_edits.py --out outputs/refine_sweep/<x>.csv outputs/refine_sweep/<run> ...
python  -I tools/compare_sweep.py outputs/refine_sweep outputs/refine_sweep/compare_<x> <run1,run2,...> <x>.csv
```

Khoảng 5–7 phút mỗi run (15 record), cộng 1–2 phút chấm điểm. Chỉ chạy **một run một lúc** (khoảng 35 GB).
Score: `gain` = CLIP-T(edit) − CLIP-T(source); `dino_id` = DINOv2 trên crop mask. **Cả hai đều không đo tư
thế**: "sitting giraffe" vẫn đứng mà gain cao nhất. Luôn xem sheet ảnh.

## 3. Probe cross-attention (`outputs/ca_probe_gen/`, log `outputs/refine_sweep/probe.log`)

41 record, sinh tự do (mode gen), GT = CLIPSeg của `object_prompt` trên ảnh sinh ra, AUROC trên lưới token.

| scale | D | sum_obj (cũ) | tok_obj | tok_head (all heads) | tok_head (top-16 pair, held-out) |
|---|---|---|---|---|---|
| 2 (4×4) | 0.67 | 0.89 | 0.88 | **0.93** | 0.84 |
| 4 (8×8) | 0.74 | 0.80 | 0.84 | 0.91 | 0.86 |
| 6 (16×16) | 0.81 | 0.76 | 0.86 | 0.91 | 0.88 |
| 8 (24×24) | 0.81 | 0.70 | 0.84 | 0.89 | 0.88 |

- Dùng **mọi head** tốt bằng hoặc hơn top-16 pair → bỏ `REFINE_CA_SELECT`. Lưu ý held-out là mean AUROC từng pair,
  chưa phải AUROC của map trung bình.
- Thất bại: phụ kiện ("a hat" 0.67), cảnh ("busy street" tok_head 0.29), cặp hiếm ("messi and a rugby").
  CA và D bổ sung cho nhau theo từng mẫu.
- Caveat: GT từ CLIPSeg (cũng dựa trên CLIP); `cat`/`cat_3` trùng prompt và seed nên trùng record.
- **Probe đo "CA có segment được vật đã vẽ không", không đo "CA có dự đoán vùng sẽ vẽ không".**

## 4. Các run (`outputs/refine_sweep/`)

Chung: 4 ảnh tuning (dog2_standing ×5, dog_01 ×2, giraffe ×3, teddy_1 ×5), `VARIANTS=refine`, cfg 4, tau 0.5, seed 0.

| Run | Cấu hình (so với run trước/nền) | gain | DINO | Nhận xét |
|---|---|---|---|---|
| r0_base | cue `sum` + D, refine s4–7, retain tắt | 0.029 | 0.549 | mask tràn ra nền |
| r1_tokC | cue theo token, head noun, 16 pair | 0.030 | 0.544 | mask gọn hơn |
| r2_prior | r1 + prior blur(M0), observe s2, apply s4 | 0.027 | 0.525 | bám M0 nhất, tư thế gần như không đổi |
| r3_loose | r2 + loose **bbox** s0–4 | 0.031 | 0.467 | ❌ vật quá to, bị cắt |
| r4_loose_D | r3, chỉ D | 0.029 | 0.481 | ≈ r3 → cue C không quyết định |
| r5_loose_pm | r3 + prompt mask s8 | 0.032 | 0.470 | ≈ r3 |
| r6/r7/r8 | r0/r1/r2 + retain soft s8 (KV ≥ s8) | 0.025/0.024/0.023 | 0.61/0.59/0.58 | retain gần như không thấy |
| r9 | r8 với KV **toàn ảnh** (`K_OBJ_THRESH=-1`) | 0.024 | 0.579 | = r8 |
| r10/r11/r12 | r2 + retain từ s3/s5/s6, `RETAIN_SRC_MIN_SCALE=0` | 0.014/0.016/0.016 | 0.72/0.70/0.67 | giữ được giống chó; **s5 là điểm cân bằng** |
| r13/r14 | r11 + logit source +1.39/+2.77 | 0.003 | 0.93/0.92 | ❌ copy source |
| r15 | retain s8 + logit +2.77 | −0.001 | 0.853 | ❌ vẫn kéo tư thế cũ (ghost) |
| r16 | r11 + vacate (KV nền cho M \ target) | 0.017 | 0.674 | ≈ r11 |
| r17/r18 | r16, target chỉ từ s7 / + prompt mask s8 | 0.015/0.016 | 0.67/0.68 | target đúng hình nhưng rác vùng trống vẫn còn |
| r19 | r18, vacate hard | 0.009 | 0.744 | ❌ vùng trống thành hoa văn lặp |
| **r20_early** | **xem §5** | **0.029** | 0.586 | ✅ **tư thế đổi thật**, mất identity |
| r21 | r20 + `RETAIN_SRC_ROPE=0` | 0.005 | 0.516 | ❌ texture rằn ri |
| r22/r23 | r20 + retain từ s3 / s4 | 0.027/0.026 | 0.578/0.577 | ≈ r20: dog **vẫn là golden retriever**, tư thế giữ được |

Sheet: `compare/` (r0–r5), `compare_retain/`, `compare_retain_early/`, `compare_logit/`, `compare_target/`,
`compare_early/` (r20/r21), `compare_early2/` (r11, r20, r22, r23). Sinh tự do: `free_gen/free_gen_sheet.png`.

## 5. r20: mask đi theo target ngay từ đầu (hướng đúng)

Ý tưởng: muốn đổi tư thế thì mask phải đi theo vật **mới** từ các scale thô. Mà CA chỉ thấy được thứ model đang
vẽ, nên phải cho model tự do có kiểm soát ở scale thô, rồi lấy mask từ chính thứ nó vẽ ra.

| Scale | Làm gì |
|---|---|
| s0–s1 (1×1, 2×2) | `KEEP_SCALES=2`: copy residual source → **giữ bố cục và kích thước vật** (tránh lỗi phóng to của loose bbox) |
| s2–s3 (4×4, 6×6) | `LOOSE_REGION=bound`: tự do trong M0 nở thêm 0.6·sqrt(area) (không phải bbox). Quan sát CA từ s2 |
| sau s3 | Target mask = Otsu(R) trong bound, R = trung bình CA của s2 và s3 (β 0.5). Dựng lại F' = M·edit + (1−M)·source với M = M0 ∪ target |
| s4–s7 | M tiếp tục nở theo CA (chỉ nở, không co); mask cố định từ s8 |
| s5–s12 | retain soft, block ≥ 14, KV vật thể của source ở mọi scale |

Cue: **chỉ CA** (`REFINE_ALPHA=1`), theo token nội dung, mọi head của block 8–23, không D, không prior, không
chọn head.

```bash
KEEP_SCALES=2 LOOSE_REGION=bound REFINE_OBSERVE_START=2 REFINE_APPLY_START=3 REFINE_PRIOR=0 REFINE_ALPHA=1 \
REFINE_CA_MODE=token REFINE_CA_TOKENS=content REFINE_CA_SELECT= REFINE_BETA=0.5 \
RETAIN_MODE=soft RETAIN_START_SCALE=5 RETAIN_SRC_MIN_SCALE=0 bash scripts/edit_cpam.sh
```

Quan sát (`compare_early/`):
- dog: "sitting" ngồi, "laying down" nằm, "yawning" ngáp, "jumping" co chân. Viền hồng ôm sát vật mới.
- giraffe "short neck": hết mảng mờ ở thân, ảnh sạch, DINO 0.86. "sitting"/"eating grass" vẫn đứng (giới hạn prior).
- Còn lại: dog **đổi giống** (giống đã quyết định ở s2–s4, lúc chưa retain); **rác ở M \ target** (thân cũ, chân
  cũ); target mask "breakdancing" bị vỡ mảnh.

## 6. Insight (kèm mức tin cậy)

- **Cao.** Ở VAR, tư thế và bố cục được quyết định ở s2–s5. Mọi can thiệp mask/retain bắt đầu từ s5 trở đi chỉ
  sửa được chi tiết.
- **Cao.** Retain bật muộn (s8) gần như vô hiệu; bật s5 với KV mọi scale giữ được identity nhưng hạ gain khoảng
  một nửa. Tăng logit source dù ×4 đã copy source.
- **Cao.** Prior của model thoả prompt tư thế bằng cách **đổi bố cục** (vật to, ở giữa, chụp cận). Đó là lý do
  loose bbox sinh vật quá to. Giữ s0–s1 từ source chặn được việc này.
- **Trung bình.** Bỏ RoPE ở retain không dùng được trên Infinity: model được huấn luyện với RoPE nên q·k chưa
  xoay không phải độ đo tương đồng nội dung. (Khác UNet của SD, nơi MasaCtrl hoạt động.)
- **Trung bình.** Vacate/prompt mask từ s5 hoặc s8 không xoá được rác vùng trống, vì rác đã được vẽ từ scale thô.

## 7. Đã loại (đừng lặp lại)

Loose **bbox**; tăng logit source (≥ ×4); retain không RoPE; vacate hard; chọn head bằng probe; dùng record mà
sinh tự do không ra tư thế để so sánh config.

## 8. Việc tiếp theo

1. Identity trên nền r20. r22/r23 cho thấy retain từ s3 chưa đủ. Ba nguyên nhân khả dĩ, chưa kiểm chứng:
   (a) giống chó đã được quyết định ở **s2** (4×4), lúc đang tự do và chưa retain; (b) trong pha loose (s2–s3),
   query được retain chỉ là token thuộc M = M0, nên phần vật mới nằm ngoài M0 không được retain; (c) retain chỉ
   chạy ở block ≥ 14. Thử: retain từ s2 với query = cả vùng loose, và/hoặc hạ block bắt đầu retain (hôm qua: vùng
   chuyển tiếp block 7–14).
2. Rác ở M \ target: xử lý ngay từ scale thô (vd. vacate từ s3 khi target mask đã có, hoặc blend theo target
   cho vùng trống), không phải từ s5.
3. Target mask vỡ mảnh: thử gộp token bằng max, hoặc làm mượt/đóng hình thái học trước Otsu.
4. Lọc benchmark bằng `tools/free_gen_check.py` (chỉ giữ record mà prior làm được tư thế).
5. Mở rộng ra nhiều ảnh hơn 4 ảnh tuning, và thêm metric đo tư thế (vd. VQA yes/no).
