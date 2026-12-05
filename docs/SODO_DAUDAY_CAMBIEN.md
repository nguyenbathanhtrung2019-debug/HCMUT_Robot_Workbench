# Sơ đồ bố trí trạm, Cảm biến nhận biết vật & Giới hạn chạm điểm 3D

## 1. Phân vùng không gian chống chồng lấp cơ khí
- **Vùng 1 (`Y = -265 .. -45 mm`)**: Bàn cấp phôi Palette (`A1..A3, B, C`), cảm biến `S_PAL`, Robot `R1 (15, -45)`, cảm biến đầu vào `S_IN_DROP (Y = -125)` và vị trí gắp `S_CONV (Y = -65)`.
- **Vùng 2 (`Y = +95 .. +154 mm`)**: Mâm xoay `A1 (-15, +95)` và Hệ cổng trượt cầu trục cố định trên cao `B1/C1` (`Z_dầm = 234 mm`, hành trình hạ nam châm `C1 = -72 mm` dừng khít tại `Z = +14 mm` mặt trên phôi).
- **Vùng 3 (`Y = +245 .. +425 mm`)**: Trạm Viền mí nắp hộp thiếc & lon đồ hộp `R2 (415, +245)` cùng cổng Laser `S_WELD (Y = +245)`, cửa đếm thành phẩm `S_EXIT (Y = +345)` và Khay chứa thành phẩm `(215, +425)`.

## 2. Cơ chế Bảo vệ Giới hạn Chạm điểm (Signed-Distance Contact Guard)
- Mọi khâu của `R1`, `R2` và trục đứng `C1` được kiểm tra khoảng cách có dấu 3D (`app/plant.py`) ở mỗi chu kỳ `25 ms`.
- Khi chạm bề mặt bàn, băng tải, thành chắn, cọc cảm biến, dầm/trục Gantry, hộp phôi hoặc cánh tay robot đối diện, thuật toán chia đôi nhị phân 8 bước giữ khâu robot dừng ngay tại bề mặt tiếp xúc (`<= 0.8 mm`) và hiển thị cảnh báo trực quan trên màn hình 3D & Teach Pendant.
