# Research log 14/12/2026: retain theo block, prompt theo mask, vùng bỏ trống (Infinity-2B)

> **Dành cho session sau.** Đọc file này trước khi tiếp tục. Nó ghi: trạng thái code, cách chạy và chấm điểm,
> mọi run đã chạy (ở đâu, cấu hình gì, kết quả ra sao), các insight kèm mức tin cậy, những gì **đã bị loại (đừng
> lặp lại)**, và việc tiếp theo. Thiết kế phương pháp gốc và log cũ hơn nằm ở `docs/CPAM_VAR_EDITING.md` (đọc §3–§5).
>
> ⚠️ `/workspace` **không phải volume** (`workspace_is_volume: false`): `outputs/` sẽ mất khi recycle hoặc destroy
> instance. Bản lưu ngoài máy: `outputs/report_20261214.zip` (người dùng tải về bằng scp).

---

## 0. Tóm tắt (đọc nếu chỉ có 1 phút)

1. **Block bắt đầu retain quyết định nhiều hơn scale bắt đầu retain.** Retain (soft) có bao gồm block 0 thì ảnh ra
   **copy source** với mọi scale bật từ 4 đến 8 (cả 24×24). Bật từ block ≥ 14 thì edit được tư thế nhưng mất
   identity. Vùng chuyển tiếp là **block 7–14**. Scale có tương tác: bật từ scale 6 thì chuyển tiếp sớm hơn
   (khoảng block 4–7) so với scale 4 (khoảng block 10).
2. **Identity và pose gắn với nhau** qua cùng các block. Chỉ chọn block hay scale thì không tách được.
3. **Thay KV cứng (hard) luôn vỡ ảnh** (sọc, vỡ khối), cả cho object lẫn vùng bỏ trống.
4. **Nút thắt lớn nhất nằm ở phần prompt + mask, không ở retain:** vùng trong mask mà object mới không phủ tới
   ("vùng bỏ trống") bị lấp nhoè hoặc ghost. `PROMPT_MASK=1` (mới) xoá ghost về cấu trúc (setting sạch nhất), nhưng vùng đó vẫn bị
   lấp màu phẳng. Kết hợp với `BLEND_START_SCALE=4` thì tệ hơn (mảng phẳng như sơn).
5. `BLEND_START_SCALE=4` (edit stream sinh tự do theo prompt target ở scale 0–3) **bám prompt mạnh nhất**, nhưng
   layout bỏ qua mask nên object bị phóng to hoặc cắt.
6. Cue cross-attention (C) dùng cho refine **gần như hằng số**. Refine hiện chỉ dựa vào cue D.

---

## 1. Trạng thái code (thay đổi trong session này)

File: `infinity/models/cpam_editor.py`, `tools/run_cpam_edit.py`, `scripts/edit_cpam.sh`. Mọi cờ mới mặc định
**tắt**, nên hành vi cũ không đổi. Bản sao trước bước 3 vùng: `/tmp/claude-0/.../scratchpad/bak/` (tạm thời, có thể mất).

| Cờ (biến môi trường) | Ý nghĩa | Vị trí trong code |
|---|---|---|
| `RETAIN_BG_KV=1` | Khi retain đang bật, query **ngoài M** attend KV nền của source (hard, độc lập với `route`) | `edited_self_attention` |
| `PROMPT_MASK=1` | Row E có trọng số prompt `w ∈ [0,1]` theo token: `w·target + (1−w)·null` ở AdaLN (mọi block + head) và cross-attention. `w` = tỉ lệ diện tích thuộc **object mới** (`masks.obj`), hoặc thuộc M khi chưa có `obj` | `EditContext.prompt_fg`, `_row_e_and_rest`, `edited_block`, `edited_logits` |
| `VACATE_BG_KV=1`, `VACATE_MODE=soft\|hard`, `VACATE_THRESH=0.5` | Token trong M nhưng tỉ lệ object mới < thresh (**vùng bỏ trống**) attend KV nền của source (soft: KV của chính nó + KV nền; hard: chỉ KV nền), và bị loại khỏi retain | `MaskPyramid.prepare`, `edited_self_attention` |
| (nội bộ) `masks.obj` | Bản đồ object mới = `(R > thr) & bound` ở scale refine gần nhất (không hợp với M_0), giữ bản cũ nếu rỗng | vòng refine trong `cpam_edit` |

`_row_e_and_rest` giờ nội suy tuyến tính thay cho `torch.where`. Với trọng số 0/1, kết quả giống hệt `route` cũ.

Mốc trước đó vẫn giữ: `RETAIN_MODE`, `RETAIN_START_SCALE`, `RETAIN_START_LAYER_FRAC` (= block/32),
`RETAIN_SRC_MIN_SCALE`, `BLEND_START_SCALE`, `ROUTE`, `KEEP_SCALES`, `SRC_BIAS`, `REFINE_*`.

## 2. Cách chạy, chấm điểm và các bẫy

```bash
cd /workspace/LE-VAR && source /venv/main/bin/activate     # BẮT BUỘC: python hệ thống không có torch
# 1 cấu hình (biến môi trường như trên):
LIMIT=5 VARIANTS=refine RETAIN_START_SCALE=99 PROMPT_MASK=1 OUT_DIR=outputs/x bash scripts/edit_cpam.sh
NAMES=dog2_standing,dog_01,giraffe,teddy_1 ...    # lọc theo stem ảnh (lấy MỌI record của stem đó)
RETAIN_START_SCALE=99                             # = tắt retain (retain_active không bao giờ đúng)
# chấm điểm (CLIP-L/14 + DINOv2-base, đã tải vào /workspace/.hf_home):
HF_HOME=/workspace/.hf_home python -I outputs/sweep_retain/score.py <run_dir> [<run_dir> ...]
```

- **Thời gian:** khoảng 15 s/record/biến thể, cộng khoảng 40 s nạp model mỗi lần gọi. 5 record × 2 biến thể ≈ 2 phút. 15 record × refine ≈ 2.7 phút.
- **GPU (A100 40 GB):** một run dùng khoảng 35 GB. **Chỉ chạy một run một lúc**, và chấm điểm sau khi run xong.
- `score.py` ghi `outputs/sweep_retain/scores.csv` (**ghi đè mỗi lần**). Cột `run` = basename của thư mục, nên hai thư mục cùng tên (`sweep_retain/s6_L0` và `sweep_other/s6_L0`) **bị trộn** khi lấy trung bình. Phân biệt bằng `idx` (dog2 là 0–4).
- Đừng chờ bằng `while pgrep -f <script>`: lệnh chờ tự khớp với chính nó và treo vĩnh viễn.
- Thứ tự cột trong `*_grid.png`: source · recon · mask input · mask dự đoán · ảnh edit. `*_maps.png`: các cue C/D/E/R/M ở scale 4–7.
- **Chỉ số:** `gain` = CLIP(edit, prompt) − CLIP(source, prompt). `dino_id` = cosine DINOv2 của crop bbox mask dự đoán. `bg_out` = sai khác ngoài mask (VAE ≈ 3.5). `dino_id` cao có thể chỉ vì không edit gì, nên luôn đọc kèm `gain` và ảnh.

## 3. Danh sách run (đều nằm trong `outputs/`)

Chung: Infinity-2B, `cfg=4`, `tau=0.5`, seed 0, `mask_dilate=0.1`, refine mặc định (scale 4–7, bound 0.3).

| Thư mục | Ảnh / biến thể | Cấu hình | Kết quả |
|---|---|---|---|
| `c2f_2b_20261214_025940` | – | – | crash (thiếu `pytz`; do không activate venv) |
| `c2f_2b_20261214_030351` | dog2 ×5, fixed+refine | **Baseline c2f**: retain soft, scale ≥ 8, block ≥ 14, key source từ scale ≥ 8 | Nền tốt, edit được, mất identity (`dino_id` ≈ 0.38), có ghost |
| `kvswap_s4`, `kvswap_s6` | dog2 ×5, f+r | retain **hard**, từ scale 4/6, **cả 32 block**, key source mọi scale, `RETAIN_BG_KV=1` | ❌ Vỡ ảnh, pose bị khoá, màu vẫn lệch |
| `kvsoft_s4` (= `sweep_retain/s4_L0`) | dog2 ×5, f+r | soft, scale 4, cả 32 block | Copy source (`dino_id` 0.95–0.97, `gain` ≈ 0) |
| `sweep_retain/s{4,5,6,7,8}_L{0,14,20}`, `s{4,6}_L{4,7,10}` | dog2 ×5, f+r | soft, `RETAIN_SRC_MIN_SCALE=0`, `RETAIN_BG_KV=1`; s = scale bật, L = block bật | Bảng §4.1 |
| `noretain` | dog2 ×5, f+r | tắt retain | Edit mạnh, `dino_id` ≈ 0.26–0.30 |
| `sweep_other/s6_L{none,0,7,10,14,20}` | dog_01 ×2, giraffe ×3, teddy_1 ×5, refine | như sweep_retain, scale 6; `none` = tắt retain | Bảng §4.2 |
| `sweep_regions/{pm, pm_vac_soft, pm_vac_hard, start4, start4_pm_vac, start4_pm_vac_ret_s6L14}` | 4 ảnh, 15 record, refine | tắt retain (trừ cấu hình cuối: s6/L14); xem tên | §4.4 (đã đánh giá cả 6) |

Ảnh ghép: `outputs/sweep_retain/montages/` (`blocks_s{4,6}_{fixed,refine}`, `grid_scale_x_block_*`,
`other_*_s6_refine`, `regions_partial`, `start4_vs_pm`). Báo cáo đóng gói: `outputs/report_20261214/`
(`REPORT.md`, `WORKING_SETTINGS.md`, `figures/`, `code/`, `data/`).

## 4. Insights (kèm bằng chứng và mức tin cậy)

### 4.1 Block quyết định nhiều hơn scale (tin cậy: cao trên 4 ảnh; mới kiểm với edit đổi tư thế)

dog2, refine, `gain / dino_id` (retain soft):

| scale \ block | 0 | 4 | 7 | 10 | 14 | 20 |
|---|---|---|---|---|---|---|
| 4 | 0.000/0.95 | −0.006/0.87 | −0.002/0.79 | 0.018/0.64 | 0.019/0.53 | 0.028/0.40 |
| 5 | −0.003/0.95 | | | | 0.028/0.45 | 0.034/0.39 |
| 6 | −0.003/0.94 | 0.007/0.80 | 0.016/0.63 | 0.028/0.52 | 0.032/0.42 | 0.043/0.34 |
| 7 | −0.002/0.92 | | | | 0.035/0.42 | 0.038/0.35 |
| 8 | 0.005/0.89 | | | | 0.037/0.40 | 0.038/0.36 |

Không retain: 0.042/0.30. Fixed có cùng xu hướng, `dino_id` cao hơn khoảng 0.1.

- **Block 0 có trong retain thì ra copy, kể cả khi bật từ 24×24.** Cấu trúc và pose vẫn bị viết lại ở scale ≥ 24×24 thông qua self-attention của block nông. Giả định "layout chỉ chốt ở scale thô" **sai** với Infinity-2B ở 1M px.
- **Chuyển tiếp từ từ, ở block 7–14.** Scale bật muộn hơn thì cần ít block hơn để thả edit (`grid_scale_x_block_jumping`: s6/L4 đã nhấc chân, s4 phải đến L10).
- Khớp với log cũ (`CPAM_VAR_EDITING.md` §5): "soft from scale 2/4/6: start scale barely matters", "blocks 24+ almost no effect".

### 4.2 Kiểm chứng trên ảnh khác (scale 6, refine, `gain / dino_id`)

| Ảnh | không retain | L0 | L7 | L10 | L14 | L20 |
|---|---|---|---|---|---|---|
| dog_01 (shiba) | 0.044/0.26 | 0.003/0.96 | 0.017/0.75 | 0.016/0.65 | 0.039/0.47 | 0.032/0.33 |
| giraffe | −0.010/0.75 | 0.010/0.91 | −0.009/0.82 | −0.011/0.83 | −0.001/0.80 | −0.011/0.78 |
| teddy_1 | 0.033/0.81 | 0.009/0.96 | 0.010/0.91 | 0.010/0.91 | 0.016/0.87 | 0.032/0.84 |

- L0 ra copy ở cả 3 ảnh.
- Teddy cân bằng tốt nhất ở L10–14: giữ hình dáng, vẫn nhảy múa và cầm cốc được.
- Shiba từ L7 có **hai con chó chồng lên nhau** (source mờ đè lên chó mới).
- Giraffe: prompt **không edit được ngay cả khi tắt retain** (cổ ngắn, cúi ăn, ngồi đều hỏng).

### 4.3 Identity và pose gắn với nhau (tin cậy: trung bình)

Chưa có ô nào vừa giữ giống chó vừa đổi được tư thế. Giả thuyết là retain match theo vị trí (RoPE): token source ở
(i, j) mang cả "giống chó" lẫn "chân ở chỗ này". **Lưu ý:** bỏ RoPE trên key source **đã thử và bị loại**
(`CPAM_VAR_EDITING.md` §5: lông chắp vá kiểu "camouflage"). Hướng đúng hơn là correspondence: gán cho key source
vị trí của token edit tương ứng (§9 của tài liệu đó), hoặc giảm trọng số λ của key source.

### 4.4 Prompt, mask và vùng bỏ trống (tin cậy: trung bình, đánh giá bằng mắt trên 15 record)

- **Chỉ prompt + mask** (`noretain`, `sweep_other/s6_Lnone`): nền luôn giữ, object đúng loại, nhưng vùng bỏ trống bị nhoè hoặc ghost. Đây là nguồn của ghost ở baseline.
- **`PROMPT_MASK=1`** ✅: hết ghost về cấu trúc (bụi cỏ hình đuôi, hai con chó chồng nhau), object gọn, giraffe hết mảng nhoè. **Còn lại:** vùng bỏ trống bị lấp màu phẳng (rõ ở shiba trên nền trời và biển). Giả thuyết: ở đó E ≈ U (đều null), nên CFG mất tác dụng và mẫu ra gần như unconditional ở tau 0.5.
- **`VACATE_MODE=soft`** 🟡: gần như không khác `pm`, vì KV của chính token lấn át trong softmax.
- **`VACATE_MODE=hard`** ❌: vỡ khối, sọc.
- **`BLEND_START_SCALE=4`** 🟡: bám prompt mạnh nhất (chó ngáp há to miệng, gấu cầm cốc), nhưng object bị phóng to hoặc cắt ở biên mask, vùng còn lại phẳng, identity mất.

Điểm (refine, `gain / dino_id / bg_out`; mốc "không retain" = `noretain` + `sweep_other/s6_Lnone`; dữ liệu `outputs/sweep_regions/scores.csv`; ảnh `figures/09_regions_full.jpg`):

| Cấu hình | dog2 | dog_01 | giraffe | teddy | Đánh giá bằng mắt |
|---|---|---|---|---|---|
| không retain | 0.042/0.30/4.0 | 0.044/0.26/7.7 | −0.010/0.75/8.9 | 0.033/0.81/10.6 | Ghost, nhoè |
| `pm` | 0.028/0.26/3.8 | 0.036/0.24/6.9 | **0.013**/0.79/8.6 | 0.034/0.72/10.8 | **Sạch nhất**, vùng bỏ trống phẳng |
| `pm_vac_soft` | 0.033/0.26/3.9 | 0.040/0.25/6.8 | 0.006/0.80/8.6 | 0.031/0.71/10.7 | ≈ `pm` |
| `pm_vac_hard` | 0.043/0.23/5.0 | 0.031/0.14/7.5 | −0.034/0.66/9.1 | 0.013/0.63/10.8 | ❌ Vỡ khối |
| `start4` | **0.056**/0.07/4.4 | 0.047/0.09/7.2 | −0.007/0.67/9.3 | 0.024/0.77/10.8 | Bám prompt mạnh nhất, object bị phóng to hoặc cắt |
| `start4_pm_vac` | 0.046/0.18/4.3 | **0.057**/0.20/7.7 | −0.032/0.75/8.7 | 0.023/0.76/10.8 | ❌ Vùng bỏ trống thành **mảng xám/xanh phẳng như sơn** |
| `start4_pm_vac_ret_s6L14` | 0.045/0.28/4.1 | 0.047/0.25/7.8 | −0.040/0.79/8.6 | 0.018/0.79/10.8 | ❌ Như trên, retain gần như không đổi gì |

- CLIP `gain` của `pm` trên dog2 thấp hơn mốc dù ảnh sạch hơn: CLIP chưa phạt ghost. Đừng chỉ dựa vào `gain`.
- `bg_out` của teddy ≈ 10.6 ở mọi cấu hình, kể cả mốc, nên đây là sai số recon của ảnh đó, không phải lỗi blend.
- **Kết hợp `start4` với `pm` và `vac` làm vùng bỏ trống tệ hơn.** Giả thuyết: scale 0–3 tự do đặt layout lệch khỏi mask, sau đó vùng bỏ trống (null prompt, E ≈ U) không còn ngữ cảnh nào để lấp.

### 4.5 Self-attention: hard và soft (tin cậy: cao)

- **Hard** (chỉ KV source) vỡ ảnh ở mọi scale và block. Mình đoán token mất KV của chính nó nên input và ngữ cảnh attention mâu thuẫn.
- **Soft** (KV của chính nó + KV source) là đúng hướng, mức độ điều khiển bằng block và scale bật.

### 4.6 Cross-attention cue (tin cậy: cao, đo trực tiếp)

`refine_maps.npz`: C ≈ 0.69 ở mọi vị trí, std ≈ 0.006 ở scale 4–7. Nghi `find_object_token_ids` lấy cả "."
(ví dụ "a sitting dog" ra `[3, 4, 5, 6]`), hoặc softmax bị token sink chi phối. Refine hiện chạy chủ yếu bằng cue D.

### 4.7 Đường đi của prompt (để suy luận tiếp)

- Row **S chạy dưới null prompt** (SOS, AdaLN, cross-attention), nên KV của source được tính dưới AdaLN khác với row E.
- `gamma1` của target nhân lên cả phần value đến từ source.
- **Row U cũng retain.** CFG chỉ khuếch đại E − U, nên retain mạnh làm E − U nhỏ đi và edit yếu đi.

## 5. Đã bị loại (ĐỪNG lặp lại)

| Thử nghiệm | Vì sao loại | Nguồn |
|---|---|---|
| Retain **hard** (thay KV) cho object, ở bất kỳ scale hay block nào | Vỡ ảnh, pose bị khoá theo source | `kvswap_*`, log cũ |
| Vacate **hard** | Vỡ khối, sọc | `sweep_regions/pm_vac_hard` |
| Retain bao gồm **block 0** | Copy source, không edit | `sweep_retain/s*_L0` |
| Key source **không RoPE** | Lông chắp vá "camouflage" | `CPAM_VAR_EDITING.md` §5 (trước session này) |
| Chỉ bỏ key source ở scale thô (`retain_src_min_scale`) | Không giúp được | log cũ |
| Retain chỉ ở block 24+ | Gần như không tác dụng | log cũ |
| `BLEND_START_SCALE=4` + `PROMPT_MASK` + `VACATE` | Vùng bỏ trống thành mảng phẳng như sơn | `sweep_regions/start4_pm_vac*` |

## 6. Việc tiếp theo (ưu tiên giảm dần)

1. ~~Đánh giá `start4_pm_vac*`~~: xong, kết quả xấu (§4.4).
2. **Lấp vùng bỏ trống (ưu tiên số 1):** cho token vùng bỏ trống dùng **prompt mô tả nền** (ví dụ caption nền, hoặc "grass field") thay vì null, để CFG có tác dụng. Hoặc thêm trọng số λ (bias `log λ` qua `attn_mask` của SDPA) cho KV nền ở `VACATE_MODE=soft`.
3. **Retain có trọng số:** λ cho key source theo scale (yếu ở scale thô, mạnh ở scale mịn) trong `_soft_source_attn`. Kết hợp `PROMPT_MASK=1` + retain soft s4–6 / L10–14 (tổ hợp này **chưa chạy**, trừ cấu hình cuối của sweep_regions).
4. **Lịch retain theo block × scale:** block sâu bật sớm, block nông chỉ bật ở scale mịn (≥ s10). Cần `retain_start_layer` thay đổi theo scale.
5. **`BLEND_START_SCALE` 2–3** (không kèm `PROMPT_MASK`) để giữ lợi thế bám prompt mà layout vẫn theo mask.
6. Sửa `find_object_token_ids` hoặc chuẩn hoá cue C. Cho row S dùng caption source.
7. **Mở rộng đánh giá:** 104 record, gồm edit đổi object/màu (`retain=False`), `alter_mask`, edit nền. Hiện mới đánh giá edit đổi tư thế.
