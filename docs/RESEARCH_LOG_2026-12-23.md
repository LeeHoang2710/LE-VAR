# Research log 23/12/2026: edit3 — vì sao retain copy lại source, và cách tách tư thế / nền / identity (Infinity-2B)

> **Dành cho session sau.** Đọc §0 và §8 trước khi chỉnh tiếp soft retain, mask hoặc scale 3.
> Phương pháp: [EDIT3_BASELINE.md](EDIT3_BASELINE.md). Log trước: [RESEARCH_LOG_2026-12-17.md](RESEARCH_LOG_2026-12-17.md).
>
> ⚠️ `outputs/` không nằm trong git, và `/workspace` không phải volume (theo log 17/12): tải các montage ở §9 về
> trước khi trả máy.

Scale đánh số từ 1 (1 = 1×1, 2 = 2×2, **3 = 4×4**, 4 = 6×6, 5 = 8×8, 6 = 12×12, …, 13 = 64×64). Block đánh số 0–31.
"Change" = sai khác pixel trung bình (0–255) so với ảnh VAE recon, trong mask M₀ đã nới 0.1. Thấp = giống source.

---

## 0. Tóm tắt

1. **Soft retain trên toàn vật thể dựng lại source, kể cả khi bắt đầu rất muộn.** Bật từ scale 4, 5, 6, 7 hay 8 đều
   cho change 16.6–18.7 (không retain: 59.1). Nguyên nhân là copy theo **vị trí**, không phải do mask.
2. **Nới mask là điều kiện cần để đổi tư thế, nhưng không chữa được việc copy.** Dilate 0.3 là vùng nhỏ nhất làm cả
   hai chó ngồi được ở 4/4 seed.
3. **Mask vật mới lấy được từ cross-attention:** token danh từ, block 3–13, scale 7–13, rồi GrabCut.
4. **Background K/V không tự xóa được vật cũ.** Lấp lỗ bằng các mảng nền thật của ảnh trước khi encode thì được.
5. **Scale 3 quyết định tư thế hay identity** (khớp log 17/12). Copy 2 scale rồi trộn **50%** scale 3 từ source
   (tuyến tính hoặc theo bit) là nền tốt nhất trước khi bật retain: 6/6 mẫu đúng tư thế, hình sạch. Vẫn chưa đúng *con đó*.
6. **Retain trong vật mới kéo identity và tư thế cũ về cùng lúc.** Dời dải muộn hơn 5–8 thì chồng hình (§7.1).
   Trên nền 50%, retain 5–8 ×1 kèm dời **và** chặn vị trí source key cho tư thế ổn định qua 3 seed (§7.3);
   identity của becgie và chim vẫn thiếu. Mask T đã sửa phần lớn chỗ cắt lẹm (§7.4).

Mức tin cậy: đa số kết quả là **1 seed**, tư thế và identity **chấm bằng mắt**. Chưa chạy `gain` / `dino_id`.

---

## 1. Vì sao edit3 baseline ra y như gốc

5 ảnh, seed 0, cfg 4, tau 0.5, source row dùng null prompt.

| Cấu hình | Change | Ghi chú |
|---|---|---|
| `noretain` | 59.1 | tư thế đổi, mất identity, còn vệt silhouette cũ |
| retain mọi scale (B) | 15.7 | dựng lại source |
| chỉ key của vật gốc (T1) | 16.0 | như B, dù mass lên source ở scale 2–4 giảm từ khoảng 0.5 còn khoảng 0.3 |
| source ×1/4 (T2, logit −1.39) | 46.8 | tư thế nhúc nhích, identity yếu đi, có vệt silhouette |
| source ×4 (T2, logit +1.39) | 8.6 | copy mạnh hơn |
| retain scale 4–13 (T3) | 16.6 | vẫn dựng lại source |
| retain scale 1–6 (T3) | 31.0 | cân bằng hơn; mèo ngáp thật |

**Thời điểm bắt đầu retain** (tới scale 13):

| Bắt đầu từ scale | 1 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| Change | 15.7 | 16.6 | 16.8 | 16.6 | 17.3 | 18.7 | 25.2 |

Mỗi scale cộng thêm một residual sửa lỗi, nên retain ở scale sau kéo running sum về source dù scale đầu đã đổi.

**Copy theo vị trí.** Retain scale 4–13, chặn các source key gần vị trí của query:

| Chặn | không | cùng ô | bán kính 0.1 cạnh ảnh |
|---|---|---|---|
| Change | 16.6 | 24.6 | 61.8 (hết copy, nhưng mất gần hết identity) |

**Mask không phải nguyên nhân.** Retain scale 4–13 với vùng blend nới thành box (14.0) hoặc cả ảnh (14.1) vẫn copy.

**Kiểm tra code:** T3 tắt retain đúng ở scale 1–3. Khi tắt cả retain và blend, vòng lặp cho ảnh gần như giống sampler
gốc của Infinity nhưng không trùng khít (MAE 17.25 trên 1 ảnh). Có thể do sai số số học, **chưa xác nhận**.

---

## 2. Vùng được phép đổi (không retain)

2 chó × 4 seed, prompt "A photo of a sitting dog."

| Vùng | Diện tích (dog2 / dog_01) | Kết quả |
|---|---|---|
| dilate 0.1 (cũ) | 24% / 37% | becgie nửa ngồi; Shiba vỡ hình, còn silhouette |
| **dilate 0.3** | 38% / 57% | **ngồi cả 8/8**; becgie vẫn nhìn nghiêng |
| bbox | 45% / 59% | ngồi 8/8, thường quay mặt về camera |
| bbox + 10% / + 20% | 63–97% | ngồi 8/8 nhưng chó to ra, mất gần hết nền |

---

## 3. Mask vật mới T

- Map theo từng token (chuẩn hoá theo vị trí) của **danh từ chính**, trung bình các head. Block **3–13** sạch hơn 8–23.
- Trung bình scale 7–13 → Otsu trong vùng blend → GrabCut trên ảnh lượt 1 → vùng liên thông lớn nhất → dilate 3%.
- Khớp sát ở chó, chim, mèo ngáp. Mèo ngủ (không copy scale nào) mất một phần thân.
- **Giới hạn thiết kế:** chỉ một danh từ và một vùng, nên ảnh hai con vật (dê và mèo) thường mất một con.

---

## 4. Khôi phục nền (`restore`)

Lượt 2 ghép ba vùng ở mọi scale: T giữ residual lượt 1; ngoài M₀ lấy residual source; phần vật cũ để lại (M₀ trừ T)
phải sinh mới.

| Cách sinh phần vật cũ để lại | Kết quả |
|---|---|
| null prompt, có hoặc không background K/V (4 kiểu) | **hỏng**: lỗ có hình con vật nên model vẽ vật khác vào |
| lấp mượt bằng màu xung quanh | hết bóng ma; ổn với nền trơn, nhòe ở cỏ / cành cây |
| lấp mượt + chỉ đọc background K/V (`hard`) | loang màu tím / hồng |
| **dời mảng nền thật vào lỗ** (`FILL=shift`) | cỏ, cành cây, gỗ gần như liền; chân trời và cảnh phức tạp còn vết ghép |

Khi đã lấp trước, đọc hay không đọc background K/V gần như không tạo khác biệt.

**Lỗi đã sửa:** bản đầu lấy cả nền ngoài mask từ ảnh đã lấp rồi encode lại, làm lệch màu tới 5–7 mức (mèo nền hồng,
pizza). Giờ ngoài mask dùng residual của source gốc (`out_bits`); độ lệch còn dưới 2 trên 8 mẫu chạy lại. **Montage của
`exp7_restore` và `exp8_many` là bản trước khi sửa.**

---

## 5. Copy N scale đầu, rồi thả theo prompt (không retain)

38 mẫu `retain_object=true` động vật / đồ vật (bỏ 4 mẫu `black_shirt` vì là đổi động tác của người thật). Copy 3 scale:

| Tư thế theo prompt | Số mẫu | Ví dụ |
|---|---|---|
| đạt | 11 | chó ngồi / nằm / nhảy, mèo ngáp, gấu bông đứng / múa, ngựa, vẹt |
| một phần | 7 | Shiba ngồi, mèo ngủ, mèo từ phía sau |
| không đạt | 18 | chim xòe cánh, hộp mở, chó ngáp, pizza ăn dở, hươu |
| không tính | 2 | gấu và voi vốn đã đứng |

- Copy 1 scale: tư thế tự do, màu vẫn sai. Copy 2: tư thế tự do hơn 3, thường ra con khác. Copy 3: giữ màu và dáng,
  khóa bố cục.
- **Hươu cao cổ (3 mẫu) nên bỏ khỏi đánh giá phương pháp:** theo các lần thử trước, Infinity tự nó không sinh được
  các tư thế này, nên đây là giới hạn của prior.

---

## 6. Copy 2 scale + trộn một phần scale 3

6 mẫu (0 chó ngồi, 4 chó ngáp, 9 chim xòe cánh, 12 hộp mở, 40 mèo ngủ, 61 ngựa nhảy), chỉ lượt 1, dilate 0.3.

`bits α`: lấy mẫu scale 3 theo prompt; trong các bit **khác source** ở vùng được đổi, trả tỉ lệ α về source, ưu tiên bit
mà prompt ít phản đối nhất (chênh lệch logit nhỏ nhất). α = 0 là copy 2, α = 1 là copy 3.

| Cấu hình | Tư thế | Giống con gốc |
|---|---|---|
| copy 2 | 6/6 | kém: ngựa trắng thành nâu, thêm người cưỡi |
| lerp 0.5 | 6/6 (hộp mở một phần) | khá hơn, ngựa còn dính người cưỡi |
| bits 0.5 | 6/6 | tương tự lerp |
| bits 0.75 | 6/6, nhưng chim mọc mảng lạ, mèo ngẩng đầu | màu gần hơn: ngựa trắng, không người cưỡi |
| copy 3 | 3/6 | màu gần gốc nhất |

**Chọn mức 0.5** (user xem lại montage): tư thế rõ và hình sạch hơn 0.75; identity để retain lo. Điểm trừ: ngựa còn dính
người cưỡi. §7 và §7.1 chạy trên nền bits 0.75, §7.2 trên nền lerp 0.5.

Còn thiếu ở bits 0.75: becgie ra nâu vàng, chim bói cá mất màu xanh-cam, mèo có vằn và mất ngực trắng.

---

## 7. Thêm retain trong vật mới

Nền: copy 2 scale + bits 0.75 (§6), cùng 6 mẫu, seed 0, chỉ lượt 1. Query retain chỉ nằm trong T (mask vật mới lấy từ
lượt không retain, cùng seed), source key chỉ của vật gốc, mọi block. Chấm bằng mắt.

| Scale retain | Trọng số source | Hàng | Mass trên source | Tư thế | Identity |
|---|---|---|---|---|---|
| 4–6 | ×1/4 | E+U | 0.10–0.12 | gần như giữ; chim mất đầu | hầu như không thêm |
| 5–8 | ×1/4 | E+U | 0.12–0.13 | giữ | thêm rất ít |
| **5–8** | **×1/4** | **chỉ E** | 0.12–0.14 | giữ 5/6; becgie nhổm mông lên, cánh chim khép bớt | **thêm rõ**: mèo có ngực trắng, ngựa có đốm lông, chim có màu xanh |
| 4–6 | ×1 | E+U | 0.29–0.36 | hỏng 4/6 | không đều, ngựa còn sẫm đi |
| 5–8 | ×1 | E+U | 0.34–0.41 | hỏng 4/6 (becgie đứng, chim khép cánh, hộp đóng, mèo ngồi) | **mạnh nhất**: đúng bói cá, mèo cam ngực trắng |

- Chó ngáp và ngựa giữ tư thế ở mọi cấu hình: tư thế đích gần tư thế gốc. Tư thế càng khác, retain càng kéo về.
- **Retain mang identity và tư thế cũ đi cùng nhau**, kể cả khi query chỉ nằm trong T. Phù hợp với copy theo vị trí (§1).
- Tắt retain ở hàng U (chỉ E) cho nhiều identity hơn ở cùng mass: với E+U, CFG (E − U) triệt tiêu phần lớn tín hiệu.
- Ở ×1, 5–8 cho identity rõ hơn 4–6, nên màu lông có vẻ đến nhiều từ scale 7–8. Dời muộn hơn thì hỏng, xem §7.1.

### 7.1 Dời retain ×1 sang scale muộn hơn: chồng hình, không phải identity

Cùng 6 mẫu, seed 0, E+U, dải 4 scale: 6–9, 7–10, 8–11, 9–12; thêm 7–10 chỉ hàng E (`outputs/exp10_retain/montage_late.png`).

- **Càng muộn càng chồng hai con lên nhau:** becgie có hai cặp tai / hai đầu, chó ngáp có hai mõm, chim có đầu gốc cạnh
  cánh mới, mèo có hai lưng / đuôi. Hộp đóng lại ở mọi dải.
- Vân và màu gần như y hệt source, nhưng nằm **đúng vị trí cũ**: đây là copy pixel theo vị trí, không phải chuyển identity.
- Chỉ hàng E ở ×1 là nặng nhất: gần như dán lại vật gốc.
- Ngựa ổn nhất trong 6 mẫu vì tư thế mới gần trùng vị trí cũ; vẫn méo đầu ở dải muộn.
- Kết luận: identity "mạnh nhất" ở 5–8 ×1 phần lớn cũng là copy theo vị trí. Đổi dải scale không tách được identity
  khỏi tư thế; phải đổi **cách ghép vị trí** giữa query và source key.

### 7.2 Đổi cách ghép vị trí (nền lerp 0.5, retain 5–8 ×1, E+U)

Cùng 6 mẫu, seed 0, lượt 1, chấm bằng mắt (`outputs/exp11_pos/montage.png`).

| Ghép vị trí | Tư thế | Identity |
|---|---|---|
| `same`: giữ nguyên | becgie gần như đứng, hộp đóng, mèo nửa ngồi; chim giữ được cánh xòe | mạnh nhất: lưng becgie sẫm, nhãn hộp, mèo cam ngực trắng |
| `SRC_POS=box`: RoPE của source key dời từ box vật gốc sang box T | hộp mở lại; becgie vẫn gần đứng; mèo ngồi, nhắm mắt | gần bằng `same`; mất nhãn hộp |
| `SRC_EXCLUDE=0.05`: query bỏ qua source key ở gần nó | **tốt nhất**: hộp mở rộng, mèo nằm, becgie gần ngồi (mông hơi nhổm) | vừa: mèo có ngực trắng, becgie nâu, chim ít màu gốc |

- Không cấu hình nào chồng hình. Chim giữ cánh xòe cả với `same`, trong khi trên nền bits 0.75 thì khép cánh: nền ảnh hưởng nhiều.
- Ngựa vẫn dính yên / người cưỡi từ nền, retain không xóa được.

### 7.3 Kết hợp, rồi chạy trọn quy trình 3 seed

Cùng nền và dải như §7.2, seed 0 (`outputs/exp11_pos/montage_combo.png`):

| Cấu hình | Kết quả |
|---|---|
| **`box` + `exclude 0.05`, E+U** | **chọn**: tư thế tốt nhất (becgie ngồi, hộp mở, mèo nằm), ngựa hết người cưỡi nhưng còn yên; identity vừa |
| `exclude 0.05`, chỉ E | becgie đứng dậy, chim bạc trắng, mèo cam hơn |
| `box` + `exclude 0.05`, chỉ E | như trên |

Chỉ hàng E có ích ở trọng số ×1/4 (§7), nhưng ở ×1 thì CFG khuếch đại quá tay.

**Trọn quy trình** (`restore_retain`, seed 0–2, 18 ảnh, `outputs/exp12_full/montage.png`), chấm bằng mắt:
- Tư thế đạt và ổn định qua cả 3 seed ở 6/6 mẫu; becgie ngồi nhưng mông còn hơi nhổm.
- Nền ngoài mask lệch màu trung bình tối đa 2.2 mức. Cỏ, cành cây và nền hồng gần như liền.
- **Hộp hỏng ở 3/3 seed:** mask T cắt mất một phần thân và nắp hộp, chỗ đó bị lấp bằng vân sàn.
- **Ngựa mất đuôi và phần lớn bờm vàng ở 3/3 seed**, cũng do T bỏ sót; người cưỡi quay lại ở seed 1 và 2.
- **Identity vẫn thiếu:** becgie thành chó nâu tai cụp, chim mất màu bói cá. Mèo và ngựa gần gốc nhất.

### 7.4 Sửa mask T bỏ sót (`grow_mask`, bật mặc định, `--obj_grow 0` để tắt)

Nguyên nhân: attention của "box" chỉ sáng ở cạnh hộp; đuôi và bờm ngựa nằm ngoài vùng sáng. Cách sửa: so ảnh edit với nền đã
khôi phục; chỗ không khác nền, hoặc quá xa T, chắc chắn là nền; phần còn lại GrabCut quyết định, rồi đóng và lấp lỗ mask.

Chạy lại 6 mẫu × 3 seed (`outputs/exp13_final`), chấm bằng mắt:
- Hộp: thân liền ở 3/3 seed; nắp nguyên ở seed 0, còn mất một phần nắp ở seed 1 và 2.
- Ngựa: bờm có lại ở 3/3 seed; đuôi rõ ở seed 1, còn thiếu ở seed 0 và 2. Người cưỡi còn ở seed 1 và 2.
- Mèo giữ đủ đuôi. Bốn mẫu kia không xấu đi.

Ảnh tổng hợp để báo cáo: `outputs/exp13_final/tong_hop_edit3.png` (tạo bằng `tools/montage_report.py`).

### 7.5 Thêm 12 mẫu, cùng cấu hình, seed 0

`outputs/exp14_more/tong_hop_them.png`; mẫu 1, 3, 10, 17, 19, 20, 43, 47, 57, 58, 94, 99. Chưa dùng để chỉnh retain, nhưng
đã xuất hiện trong §5. Chấm bằng mắt.
- **Tư thế: 10/12 đạt.** Hỏng: chim cúi xuống (10) và hồng hạc ngồi (47). Baseline: 0/12, gần như chép lại source.
- **Hồng hạc là lỗi, không phải "ngồi":** bản chỉ đổi tư thế vẫn đứng; mask T bỏ sót chân nên bước khôi phục nền xóa chân.
- Identity tốt: ngựa đứng, vẹt, mèo ngáp. Một phần: mèo nhìn thẳng, gấu bông. Yếu: becgie, Shiba (tai cụp / đổi giống).
- Shiba ngồi còn vệt trắng ở chỗ đuôi cũ.

---

## 8. Đừng lặp lại / việc tiếp theo

**Đừng lặp lại:**
- Retain trọng số đầy đủ chạy tới scale 13, dù bắt đầu từ scale nào (4–8).
- Dùng background K/V để xóa vật cũ khi chưa lấp lỗ.
- Retain ×1 ở dải muộn hơn 5–8 (6–9 … 9–12): chồng hình source lên tư thế mới.
- Retain ×1 ở scale 4–6: mất tư thế mà identity không hơn.
- Nới bbox thêm lề để dễ đổi tư thế: chỉ mất thêm nền.

**Việc tiếp theo:**
1. Mask T vẫn sót nắp hộp (seed 1, 2) và đuôi ngựa (seed 0, 2) sau §7.4.
2. Tăng identity cho ca đổi tư thế nhiều (becgie, chim): ghép từng phần theo độ giống đặc trưng (đầu với đầu, lưng với lưng) rồi mới đọc K/V.
3. Chấm §7.3 bằng `tools/score_edits.py` thay vì bằng mắt.
4. Mask cho nhiều vật thể: một map cho mỗi danh từ, giữ mọi vùng đủ lớn.
5. Chạy lại 38 mẫu với bản nền đã sửa.

---

## 9. Code và cách chạy

- [edit3_baseline.py](../infinity/models/edit3_baseline.py): vùng blend riêng, `keep_scales`, `src_mix`, map
  cross-attention, vùng query của retain (`q_hw`).
- [edit3_refine.py](../infinity/models/edit3_refine.py): mask T, lấp nền, lượt 2.
- [run_edit3_baseline.py](../tools/run_edit3_baseline.py): variant `restore`, `retain`, `restore_retain`.

```bash
# §2: chỉ tư thế
VARIANTS=noretain MASK_DILATE=0.3 OUT_DIR=outputs/pose_d03 bash scripts/edit3_baseline.sh
# §4, §5: khôi phục nền, copy 3 scale
KEEP_SCALES=3 OUT_DIR=outputs/keep3 bash scripts/edit3_restore.sh
# §6: copy 2 + 75% bit scale 3, kèm khôi phục nền
KEEP_SCALES=2 SRC_MIX=0.75 OUT_DIR=outputs/mix75 bash scripts/edit3_restore.sh
# §7.3 (cấu hình tốt nhất hiện có): nền lerp 0.5, retain 5-8, dời + chặn vị trí
VARIANTS=restore_retain KEEP_SCALES=2 SRC_MIX=0.5 SRC_MIX_MODE=lerp SRC_KEYS=object RETAIN_SCALES=5-8 \
  SRC_POS=box SRC_EXCLUDE=0.05 OUT_DIR=outputs/best bash scripts/edit3_restore.sh
# §7: thêm retain trong vật mới
VARIANTS=restore_retain KEEP_SCALES=2 SRC_MIX=0.75 SRC_KEYS=object SRC_LOGIT=-1.39 RETAIN_SCALES=5-8 RETAIN_ROWS=e \
  OUT_DIR=outputs/mix75_retain bash scripts/edit3_restore.sh
```

| Montage | Nội dung |
|---|---|
| `outputs/exp6_pose/montage.png` | §2, vùng × seed |
| `outputs/exp7_restore/montage_keep.png` | §4–5, 5 ảnh |
| `outputs/exp8_many/montage_1.png`, `montage_2.png` | §5, 38 mẫu |
| `outputs/exp8_many/fix_before_after.png` | §4, trước / sau khi sửa màu nền |
| `outputs/exp9_mix/montage.png` | §6 |
| `outputs/exp10_retain/montage.png`, `montage_late.png` | §7, §7.1 |
| `outputs/exp11_pos/montage.png`, `montage_combo.png` | §7.2, §7.3 |
| `outputs/exp12_full/montage.png` | §7.3, trọn quy trình × 3 seed |
