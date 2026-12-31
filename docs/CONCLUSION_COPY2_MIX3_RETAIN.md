# Kết luận: copy scale 1–2, trộn scale 3, retain scale 5–8 (Infinity-2B, training-free)

> **31/12/2026.** Tổng kết hướng edit3 và các cách đã thử để cứu identity (edit4–edit8).
> Scale đánh số từ 1: 1 = 1×1, 2 = 2×2, **3 = 4×4**, 4 = 6×6, 5 = 8×8, …, 13 = 64×64.

## 1. Kết luận

1. **Đổi được tư thế và giữ được nền, nhưng chưa giữ được identity khi dáng đổi nhiều.** Becgie và Shiba ngồi thì tai cụp
   và thành con chó khác; chim xòe cánh thì không còn là bói cá.
2. **Tư thế chủ yếu do scale 3 quyết định, và identity thô cũng nằm ở đó.** Tỉ lệ trộn chỉ trượt giữa hai đầu "dáng mới,
   con khác" và "đúng con, dáng cũ". Mức 50% là điểm dùng được nhất, không phải lời giải.
3. **Retain ở scale 5–8 chỉ giúp thêm một ít.** So với không retain, độ giống DINOv2 tăng từ 0.27 lên 0.34, độ lệch màu gần
   như không đổi (0.59 và 0.60; 3 mẫu, 1 seed).
4. **Sáu cách cải tiến chưa cách nào giải quyết được** (mục 4). Kéo mạnh về source thì dáng cũ về trước, tai vẫn cụp.
5. **Không nên chỉnh tiếp lực, dải scale hay vị trí của retain.** Muốn đi tiếp cần một nguồn identity khác, hoặc giới hạn bài
   toán ở các ca hiện đã làm tốt.

Đây là nhận định từ ít mẫu, phần lớn chấm bằng mắt. Chưa có so sánh với baseline trên cả tập (mục 7).

## 2. Cấu hình đang nói tới

| Scale | Trong vùng được sửa | Ngoài vùng được sửa |
|---|---|---|
| 1–2 | copy từ source | source |
| **3** | **50% source + 50% lấy mẫu theo prompt** | source |
| 4 | theo prompt | source |
| **5–8** | theo prompt, query trong vật mới **đọc thêm K/V của vật gốc** (soft retain) | source |
| 9–13 | theo prompt | source |

Chỉ scale 3 được trộn, và retain không chạy từ scale 3. Mỗi ảnh cần ba lượt sinh:

1. **Lượt tư thế,** không retain. Từ đây lấy mask vật mới T bằng cross-attention.
2. **Lượt retain,** cùng seed. Vị trí của source key được dời từ box vật gốc sang box T, và query bỏ qua source key ở quá gần
   (0.05 cạnh ảnh).
3. **Lượt khôi phục nền,** lấp chỗ vật cũ để lại bằng mảng nền thật.

Vùng được sửa là mask gốc nới 0.3. Đầu vào: ảnh, mask vật, prompt đích và tên vật trong prompt.

```bash
VARIANTS=restore_retain KEEP_SCALES=2 SRC_MIX=0.5 SRC_MIX_MODE=lerp SRC_KEYS=object RETAIN_SCALES=5-8 \
  SRC_POS=box SRC_EXCLUDE=0.05 ONLY_IDX=0,19,9,40 OUT_DIR=outputs/best bash scripts/edit3_restore.sh
```

## 3. Từng thành phần làm được gì

### Copy và trộn scale thô

| Cách | Tư thế | Identity |
|---|---|---|
| copy 2 scale | 6/6 | kém: ngựa trắng thành nâu, thêm người cưỡi |
| **copy 2 + trộn 50% scale 3** | 6/6 (hộp mở một phần) | khá hơn, chưa đúng con |
| copy 2 + 75% bit scale 3 | 6/6, bắt đầu có lỗi hình | màu gần hơn |
| copy 3 scale | 3/6 | màu gần gốc nhất |

(6 mẫu, chấm bằng mắt, [log 23/12](RESEARCH_LOG_2026-12-23.md) §6. Trên 38 mẫu, copy 3 scale chỉ đạt tư thế ở 11 mẫu.)

### Retain

| Cách | Kết quả |
|---|---|
| Trọng số đầy đủ tới scale 13, bắt đầu từ scale 4 đến 8 | dựng lại ảnh gốc |
| Dải muộn (6–9 … 9–12) | chồng hình hai con |
| Scale 5–8, giữ nguyên vị trí | identity mạnh nhất, nhưng kéo dáng cũ về |
| **Scale 5–8, dời box + bỏ key gần** | giữ được dáng mới, identity vừa phải |

### Kết quả hiện tại

- **Tư thế** (chấm bằng mắt): 6/6 mẫu, ổn định qua 3 seed; thêm 12 mẫu ở seed 0 thì đạt 10 (log 23/12). Trong 8 mẫu chạy lại ngày
  31/12, chim cúi xuống, mèo đứng và ngựa ngẩng đầu vẫn chưa đổi dáng.
- **Nền ngoài mask:** lệch màu trung bình tối đa 2.2 mức trên 6 mẫu × 3 seed (log 23/12). So thẳng với ảnh gốc, 4 mẫu ngày
  31/12 lệch 1.9–5.8 trên thang 255, gồm cả sai số của VAE.
- **Identity** (DINOv2 trên vật đã tách nền, 12 mẫu, trung bình 0.52):

| Nhóm | DINOv2 | Nhìn ảnh |
|---|---|---|
| Gấu bông đứng | 0.82 | gần gốc |
| Mèo (4 prompt) | 0.57–0.74 | đúng dáng lông, sai màu và thêm vằn |
| Ngựa ngẩng đầu, gấu đứng | 0.62, 0.60 | gấu đen thành nâu |
| Ngựa nhảy | 0.46 | đúng màu trắng, dính người cưỡi |
| Becgie, Shiba ngồi | 0.43, 0.42 | tai cụp, giống chó khác |
| Chim (2 prompt) | 0.10, 0.17 | không còn là bói cá |

## 4. Đã thử gì để cứu identity

| Cách | Ý tưởng | Kết quả | Quyết định |
|---|---|---|---|
| Ghép điểm bằng likelihood ([edit4](EDIT4_MATCH.md)) | tìm phần tương ứng giữa hai con | trúng 0.42, trong khi dời box đã 0.90 | bỏ |
| Box riêng cho đầu ([edit5](EDIT5_PARTS.md)) | từ "head" chỉ ra đầu ở cả hai ảnh | tìm đúng đầu, nhưng identity đầu không hơn: DINOv2 -0.011, tốt hơn ở 10/20 cặp | bỏ |
| Lực identity riêng `λ` ([edit6](EDIT6_GUIDANCE.md)) | tách ảnh hưởng của source khỏi CFG | `λ = 3`: becgie đứng lại, Shiba nhổm mông, cả hai vẫn tai cụp | dừng giữa chừng |
| Coarse guide ([edit4](EDIT4_MATCH.md)) | kéo bit scale 3–6 về vật gốc đã dời box | becgie gần màu hơn (lệch 0.63 → 0.45) nhưng tai cụp, mông nhổm; chim không đổi | bỏ; bản mạnh chưa chạy |
| Ghép hai ảnh cạnh nhau ([edit7](EDIT7_DIPTYCH.md)) | con mới đọc con gốc ở nửa khung bên kia | **Shiba dựng tai ở 2/2 seed**; becgie vẫn tai cụp, chim không xòe cánh | bỏ theo lựa chọn của nhóm; ý tưởng đã có ở diffusion |
| Dời source ra ngoài khung ([edit8](EDIT8_SHIFT.md)) | retain từ scale 3, source không chồng lên con mới | dáng cũ không về, không chồng hình, nhưng identity không hơn (0.39–0.40, hiện tại 0.41) | bỏ |

## 5. Vì sao bị kẹt

- **Retain chủ yếu là chép theo vị trí.** Source nằm trùng chỗ thì chép được cả con lẫn dáng cũ. Dời đi (edit8)
  thì dáng cũ không về nữa, nhưng identity cũng không hơn.
- **Retain đến muộn.** Đến scale 5, model đã vẽ xong một con chó chung chung theo chữ "dog". Các scale sau chỉ cộng thêm phần
  sửa, nên thêm được màu và vân nhưng không dựng lại được tai.
- **CFG làm yếu source.** Khi cả hai hàng E và U cùng đọc source, phép trừ của CFG triệt tiêu phần lớn tín hiệu. Chỉ cho E đọc
  thì mạnh lên, nhưng dáng cũ về theo.

Ý thứ hai là cách giải thích khớp với kết quả, chưa có thí nghiệm tách riêng để chứng minh.

## 6. Thay nền: cùng một thế kẹt

6 mẫu, seed 0. Con vật được giữ nguyên, chỉ sinh nền ([ảnh](../outputs/edit9_eval/background.png), chỉ có trên máy chạy).

| Cách | Bám prompt (CLIP tăng) | Nhìn ảnh |
|---|---|---|
| Retain mọi scale | +0.002 | nền gần như không đổi |
| Không retain, copy 2 + trộn scale 3 | +0.027 | đổi một phần; màu nền cũ còn lại, tuyết không thành cỏ |
| Không retain, không copy | +0.042 | đổi rõ nhất, nhưng mọc thêm con vật thứ hai phía sau |

Vậy với thay nền không nên dùng retain, và copy scale thô có hại một phần. Ý chưa chạy: dùng riêng phần tả nền có sẵn trong dữ liệu
("a grass field") làm prompt, để model không vẽ thêm con vật.

## 7. Những gì chưa biết

- **Hơn hay thua baseline trên cả tập.** Đánh giá 38 mẫu bị dừng: baseline được 9 mẫu, cấu hình này chưa chạy mẫu nào.
- **Độ ổn định.** Chỉ 4 mẫu có 3 seed; edit6, edit8, coarse guide và thay nền chỉ có 1 seed.
- **Điểm số có giới hạn.** DINOv2 cũng tăng khi dáng cũ quay về, nên phải xem kèm ảnh.
- **`λ = 0` của edit6 chưa trùng lượt tư thế** như lý thuyết, chưa rõ do sai số hay lỗi code. Số "không retain" ở mục 1 lấy từ đây.
- **Trộn thống kê scale 3 kiểu AdaIN** ([EDIT1_SCALE3_MIX](EDIT1_SCALE3_MIX.md)) đã có code, nhưng không thấy kết quả nào được ghi.
- **Infinity-8B** chưa thử, nên chưa biết phần nào là giới hạn của bản 2B.

## 8. Nếu làm tiếp

**Đừng lặp lại:** đổi dải scale hoặc trọng số retain, dời vị trí source key, box theo bộ phận, tăng `λ`.

**Nên làm trước khi chọn method mới:**

1. Chạy nốt 38 mẫu cho cấu hình này và baseline, chấm cùng một bộ điểm. Khi đó mới biết hướng này đáng viết hay không.
2. Tách hai nhóm khi báo cáo: dáng đổi ít (gấu bông, ngựa đứng, vẹt) và dáng đổi nhiều (chó ngồi, chim xòe cánh).
3. Chọn một trong hai: giữ cấu hình này và coi đổi dáng mạnh là giới hạn, hoặc tìm nguồn identity không đi qua K/V của source.

`outputs/` không nằm trong git và `/workspace` của máy này không phải volume, nên ảnh sẽ mất khi trả máy: tải về trước.
