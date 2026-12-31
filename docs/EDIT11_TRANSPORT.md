# edit11: lấy identity bằng bit của ảnh gốc, sau khi dáng đã chốt

> **Trạng thái (31/12/2026).** Đã chạy 3 ca (becgie, Shiba, bói cá). Mục "Kết quả" là seed 0; seed 1–2 xem
> `outputs/edit11_transport/s12`. Baseline edit10 (`3_name_both`) không đổi: tool này tái tạo nó trùng từng pixel.

Code: [edit11_transport.py](../infinity/models/edit11_transport.py) · tool:
[run_edit11_transport.py](../tools/run_edit11_transport.py) · chạy: [edit11_transport.sh](../scripts/edit11_transport.sh) ·
self-test: [test_edit11_transport.py](../tools/test_edit11_transport.py). Scale đánh số từ 1.

    RUNS=base,tone_6-13_w1,gate_6-13_w1 bash scripts/edit11_transport.sh --pose free

## Cách làm

1. **Dáng:** lượt edit3 có tên giống, không retain (`--pose free`) cho ảnh dáng mới P và mask T.
2. **Khớp:** mỗi ô của T tìm ô tương ứng ở vật gốc bằng đặc trưng của chính Infinity (block 12, 16, 20; scale 8–10), bản đồ
   trơn, xuất phát từ phép dời hộp. Không dùng mạng ngoài; DINOv2 chỉ để đối chiếu.
3. **Guide:** dựng ảnh đích từ P và ảnh gốc đã uốn theo bản đồ.
4. **Bơm bit:** chạy lại cùng seed. Từ scale 6, trong T, bit được tính lại theo guide: `sign(down(F_guide − E))`.

| Guide | Lấy gì từ ảnh gốc |
|---|---|
| `inf` | tất cả: màu và chi tiết |
| `tone` | chỉ màu cục bộ (tần số thấp); cấu trúc là của P |
| `mix` | `tone` + chi tiết ở nơi đặc trưng giống nhau |
| `gate` | `tone` + chi tiết ở nơi từ chỉ tư thế ít ảnh hưởng: KL giữa bit dự đoán với "sitting X" và "X" trên cùng ảnh P |

Hậu tố `_r`: lượt bơm bit vẫn bật retain 5–8. Các ảnh trong `edit11_probe/mix_free` và `gate_free` đều là kiểu `_r`.

## Kết quả (seed 0; Lab = độ lệch màu của vật so với gốc, thấp là gần)

| | becgie | Shiba | chim | nhìn ảnh |
|---|---|---|---|---|
| dáng P, chưa bơm bit | 12.1 | 10.7 | 14.1 | giống "điển hình" của Infinity |
| `tone_6-13` | 5.3 | 5.9 | 8.5 | đủ dáng cả 3 ca, màu gốc; mặt và sọc vai vẫn của Infinity |
| `gate_6-13` | 4.1 | 5.2 | 8.8 | hai chó gần đúng con gốc và vẫn ngồi; chim hỏng (mỏ ghép lên cánh) |

- **Retain ở lượt bơm bit có hại:** đuôi thứ hai của chim, vệt ở mũi Shiba chỉ có ở bản `_r`.
- **Retain khi đã có tên:** Lab chỉ giảm 12.1 → 11.9 (becgie), 10.7 → 10.0 (Shiba), 14.1 → 11.0 (chim), còn dáng kém đi.
- `inf` trên dáng của baseline: Lab thấp nhất nhưng đùi ngồi thành chân đứng. IoU viền vẫn 0.93 nên **không phát hiện được** lỗi này.
- `mix` chọn sai vùng: tin bụng và đùi, bỏ qua mặt.

## Giới hạn

- Tên giống vẫn viết tay. Mới 3 ca; ngưỡng của `gate` (0.4, 0.7) được chọn trên chính các ca này.
- `tone` không sửa được hình dạng: miệng há, sọc vai của becgie vẫn còn.
- Phần ảnh gốc không cho thấy (mặt dưới cánh) thì không có chi tiết để chép.
- Khớp sai thì `gate` chép sai. Ở chim, khớp lệch DINOv2 nhiều nhất (0.09, chó 0.03) và độ lệch vòng cũng cao nhất (0.13, chó 0.07).

## Bước tiếp

1. `gate` tự lùi về `tone` ở nơi khớp không tin cậy (độ lệch vòng cao), nhắm vào ca chim.
2. Chạy trên cả tập, tách nhóm đổi dáng ít và nhiều.

## edit12: đích trong latent, model được từ chối bit (đang thử)

- `ltone`, `lgate`: như `tone`, `gate` nhưng không ghép ảnh. Đích là `F_pose + blur(uốn(F_src) − F_pose)`, thêm `uốn(F_src)` ở vùng cổng.
- `_v<m>`: bit của đích bị bỏ nếu log-odds của nó theo prompt đích (trước CFG và nhiệt độ) dưới `−m`; giữ bit model tự lấy mẫu.
- **Lỗi đã sửa:** `_smooth` từng chạy ở bf16 dưới autocast nên bản đồ khớp bị làm tròn. Số và ảnh edit11 ở trên có trước khi sửa.

Kết quả: `outputs/edit12_latent/{probe,s01}` (probe = seed 2, chỉ Shiba và chim).

    RUNS=base,ltone_6-13_w1,lgate_6-13_w1_v1 OUT_DIR=outputs/edit12_latent/x bash scripts/edit11_transport.sh --pose free

### Tên giống có cần không (seed 0, `outputs/edit12_latent/montage_name_effect.png`)

Prompt gốc của dữ liệu ("a sitting dog") + sửa bit: becgie có đúng màu nhưng tai vẫn cụp, DINOv2 0.61 so với 0.85 khi có tên.
Hình dạng được chốt trước scale 6, nên bit ở scale 6–13 không dựng lại được nó. Chạy: `SETTING=1_current`.

### Infinity tự chọn tên ([probe_name.py](../tools/probe_name.py), `outputs/edit12_latent/name_probe/names.json`)

Bit gốc được chấm dưới "A photo of a X."; điểm là log-likelihood mỗi bit trên vật, chuẩn hóa z theo từng scale rồi lấy trung bình.
Scale 4–10: Shiba 1/16, bói cá 1/14, becgie 2/16 (sau Belgian Malinois). Trung bình thô ở scale 2–10, cách chấm định trước,
kém hơn: 2, 8, 3. Chuẩn hóa và dải 4–10 được chọn SAU khi xem số trên 3 ảnh này, nên cần kiểm lại trên ảnh khác.

### Chạy trên dataset ([edit12_dataset.py](../tools/edit12_dataset.py), `outputs/edit12_dataset`)

31 yêu cầu đổi dáng động vật với prompt gốc, thêm 11 yêu cầu chó/chim có tên giống; 1 seed, tham số giữ nguyên như trên 3 ca.

    python3 tools/edit12_dataset.py records
    RECORDS=outputs/edit12_dataset/records_in.json OUT_DIR=outputs/edit12_dataset \
        RUNS=base,lgate_6-13_w1,lgate_6-13_w1_v1 bash scripts/edit11_transport.sh --pose free
    python3 tools/edit12_dataset.py sheets

Chỉ dùng cho đổi dáng: nền bị khoá (scale 1–2 và một nửa scale 3 từ ảnh gốc, nền gốc được khôi phục ở cuối), nên không đổi được nền.
