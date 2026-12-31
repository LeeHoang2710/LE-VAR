# edit13: đúng giống mà prompt không có tên giống

> **Trạng thái (31/12/2026).** Thử nghiệm, 3 ca. Baseline vẫn là edit12 (`lgate`, có tên giống, [EDIT11_TRANSPORT.md](EDIT11_TRANSPORT.md)).

Code: `part_region`, `fit_part`, `part_target` trong [edit11_transport.py](../infinity/models/edit11_transport.py) · kiểu chạy `part_*`
của [run_edit11_transport.py](../tools/run_edit11_transport.py).

    SETTING=1_current RUNS=base,part_3-10_w1_v1 OUT_DIR=outputs/edit13_shape/x bash scripts/edit11_transport.sh --pose free

## Vì sao

Với "a sitting dog", dáng mới có tai cụp. Bắt đầu sửa bit từ scale 5, 4 hay 3 (`outputs/edit13_shape/early`) **không** đổi được:
đích được dựng trên con tai cụp và chỉ sửa trong mask của nó, nên bắt đầu sớm chỉ bám đích sai đó kỹ hơn. Phải đổi đích.

## Cách làm

1. **Tìm đầu:** cross-attention của từ "head" (so với "body", "legs", block 3–13, scale 7–12) ở ảnh gốc và ở dáng mới. Từ này
   không đưa vào prompt.
2. **Đặt đầu:** một phép xoay + co giãn + dời (lật gương nếu đầu đổi sang phía bên kia thân), khớp từ đặc trưng của Infinity trong vùng đầu.
   Cỡ bị giới hạn theo tỉ lệ cả con vật (±20%).
3. **Đích:** đầu = latent của ảnh gốc đã xoay/lật; thân = `lgate`, chỉ khớp thân với thân; chỗ đầu cũ thò ra = nền.
   Vùng được sửa nới theo đầu mới, nếu không tai bị cắt.
4. **Sửa bit scale 3–10**, scale 11–13 để model tự vẽ. `_v1`: model được từ chối bit ở thân, không được ở đầu.
5. Mask vật mới lấy từ bước 3, không dò lại (dò lại nhận nhầm đuôi lơ lửng và chân thừa).
6. **Viền 2 ô latent (32 px) quanh đầu** được lấy cùng với đầu, ở cả đích lẫn mask khôi phục nền (viền không đè lên thân).
   Decoder đọc cả các ô bên cạnh: chóp tai, mỏ chỉ rộng cỡ 1 ô, nằm cạnh ô nền lạ là mất. VAE giữ chúng nguyên vẹn khi ảnh
   đã xoay được encode rồi decode thẳng.

## Đã thử và bỏ

- Đặt nguyên khối từng vùng theo bản đồ tư thế: becgie được; Shiba mông nhổm lên, chim về dáng cũ vì bản đồ không coi cánh là tư thế.
- Lật/xoay thẳng latent: đầu chim nát. VAE không chịu được phép lật + xoay 60°, nên phải biến đổi ảnh rồi encode.
- Trộn latent ở rìa đầu theo diện tích, hoặc lấy trọn các ô đầu chạm vào mà không có viền: chóp tai Shiba vẫn cụt.
- Dán đầu lên ảnh nền rồi encode: rìa răng cưa.
- Sửa bit đến tận scale 13: không khác 3–10.

## Kết quả (prompt không tên, trung bình 3 seed, `outputs/edit13_shape/final`)

| | DINO becgie / Shiba / chim (cao = giống gốc) | Lab (thấp = đúng màu) |
|---|---|---|
| dáng mới, chưa sửa bit | 0.38 / 0.14 / 0.05 | 10.8 / 7.9 / 11.2 |
| `part_3-10_w1` | 0.76 / 0.82 / 0.74 | 4.3 / 5.1 / 9.0 |
| `part_3-10_w1_v1` | 0.76 / 0.80 / 0.74 | 4.1 / 4.9 / 7.5 |

Bằng mắt: cả 9 ảnh đúng giống và đúng dáng. Bản `_v1` sạch hơn ở chân (Shiba, becgie) và lông cánh chim.
Bảng ghép: `outputs/edit13_shape/montage_no_name.png`.

## Giới hạn

- 3 ca, và các ngưỡng được chỉnh trên chính 3 ca này.
- Đầu là đầu của ảnh gốc được xoay/lật/co giãn trong mặt phẳng: không quay sang góc nhìn khác được (dáng mới nhìn thẳng thì
  output vẫn nhìn nghiêng). DINO vì thế có lợi cho cách này.
- Chỉ sửa hình dạng đầu. Đuôi cuộn của Shiba không về; cánh chim xoè ra không có màu xanh của ảnh gốc; chân chim còn méo.
- Shiba còn vệt mờ nhỏ trước mũi: đã có sẵn trong ảnh dáng mới.
