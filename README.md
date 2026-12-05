# MotoMINI 6-DOF Digital Lab — Programmable Multi-Robot Tin Can & Box Seaming Line

Mô phỏng giáo dục dây chuyền cấp phôi, đóng nắp, viền mí kín nắp và phân loại **Hộp thiếc bánh kẹo** & **Lon đồ hộp thiếc** với ba robot công nghiệp **Yaskawa MotoMINI 6-DOF** (`R1`, `R2`, `R3`), cầu trục **Gantry B1–C1**, hệ thống **Camera AI** kiểm tra ngoại quan và xe tự hành **AGV**. Hệ thống tích hợp bộ điều khiển ảo **YRC1000micro** hỗ trợ lập trình trực tiếp bằng ngôn ngữ **INFORM III**, kiểm tra va chạm 3D theo thời gian thực và giám sát tín hiệu I/O.

---

## 1. Chạy project

1. Giải nén toàn bộ thư mục dự án `RobotSim_Workbench` ra ổ đĩa cục bộ (không chạy trực tiếp bên trong trình xem file `.zip`).
2. Trên Windows, cài đặt **Python 3.10+** và các thư viện giao diện đồ họa 3D cần thiết (`PySide6`, `PyOpenGL`, `numpy`):
   ```bash
   pip install PySide6 PyOpenGL numpy
   ```
3. Mở Terminal / Command Prompt tại thư mục gốc `RobotSim_Workbench` và khởi chạy chương trình:
   ```bash
   python motomini_6dof_sim.py
   ```
4. Đảm bảo card đồ họa hỗ trợ **OpenGL 2.0+** để hiển thị mượt khung cảnh nhà xưởng 3D, quỹ đạo TCP và các mô hình CAD `.STL`.
5. Trên **Bảng điều khiển Nhà máy Thông minh** (bên phải màn hình), nhấn **`SERVO ON`**, chọn chế độ **`Dây chuyền Khép kín`** rồi bấm **`Cấp lô Phôi rỗng (A1–A3)`** hoặc tích chọn **`Tự cấp lại lô phôi mới`** để dây chuyền vận hành tự động. Kéo chuột trái để xoay 3D, chuột phải để dịch chuyển (Pan) và con lăn để phóng to/thu nhỏ.

Toàn bộ mô hình 3D chuẩn của cánh tay robot MotoMINI, đầu kẹp, cảm biến và phôi kim loại ánh bạc `RGB(0.82, 0.85, 0.88)` đã được đóng gói sẵn trong thư mục `models/stl/`. Không cần kết nối Internet để vận hành mô phỏng.

---

## 2. Kiến trúc dây chuyền & Các trạm công nghệ

Dây chuyền hoạt động khép kín qua 4 công đoạn liên hoàn:

* **Trạm 1 — Cấp phôi & Đóng nắp tự động (`Robot R1` + `Mâm xoay A1` + `Gantry B1–C1`):**
  * Cảm biến `S_PAL` (`IN#(13)`) phát hiện thân hộp thiếc rỗng hoặc lon đồ hộp rỗng tại khay cấp `Palette A1–A3`.
  * **Robot R1** gắp thân phôi đặt lên **Mâm xoay định vị A1**; mâm xoay phân độ $180^\circ$ đưa phôi vào vị trí lắp nắp.
  * Cầu trục **Gantry B1–C1** kích hoạt đầu hút điện từ (`OT#(03)`) lấy nắp thiếc từ ổ chứa, ép khít lên miệng phôi rồi đẩy sang băng tải chính (`S_IN_DROP` / `IN#(14)`).
* **Trạm 2 — Viền mí kín nắp tự động (`Robot R2`):**
  * Khi phôi chạm cảm biến `S_WELD` (`IN#(15)`), băng tải dừng và **Robot R2** bật đầu con lăn viền mí (`OT#(02)`).
  * Chạy nội suy đường thẳng **`MOVL`** dọc 4 cạnh nắp đối với **Hộp thiếc bánh kẹo** ($44 \times 58 \times 34\text{ mm}$).
  * Chạy nội suy cung tròn **`MOVC`** $360^\circ$ quanh miệng nắp đối với **Lon đồ hộp thiếc** có 3 gân tăng cứng ($\varnothing 39 \times 41\text{ mm}$).
* **Trạm 3 — Kiểm tra ngoại quan bằng `Camera AI` & Phân loại (`Robot R3`):**
  * Tại cuối băng tải `S_EXIT` (`IN#(07)`), **Camera AI** quét chất lượng đường viền mí:
    * `IN#(05)` (`CAM_SQ`): Hộp thiếc đạt chuẩn `OK` $\rightarrow$ **Robot R3** xếp vào **Thùng Hộp Thiếc (bên trái)**.
    * `IN#(06)` (`CAM_CYL`): Lon đồ hộp đạt chuẩn `OK` $\rightarrow$ **Robot R3** xếp vào **Thùng Lon Đồ Hộp (bên phải)**.
    * `IN#(08)` (`CAM_NG`): Phát hiện lỗi hở mí/lệch nắp `NG` $\rightarrow$ **Robot R3** loại bỏ vào **Thùng Phế Phẩm NG (màu đỏ)**.
* **Trạm 4 — Đóng thùng & Vận chuyển kho tự động (`Xe tự hành AGV`):**
  * Khi mỗi thùng chứa đủ **4 sản phẩm** ($2 \times 2$), băng tải con lăn xuất thùng ra điểm đón để **Xe tự hành AGV** vận chuyển về xếp lên **Kệ Kho Thành Phẩm** (Tầng 1: Hộp thiếc, Tầng 2: Lon đồ hộp).

---

## 3. Hướng dẫn lập trình & Dạy điểm trên Teach Pendant (`YRC1000micro`)

1. **Chuyển chế độ & Bật Servo:** Nhấn **`TEACH`** trên thanh chế độ $\rightarrow$ nhấn **`SERVO ON READY`** $\rightarrow$ giữ phím **`ENABLE (SPACE)`** (hoặc giữ phím `Space` trên bàn phím) để cấp nguồn cho động cơ.
2. **Điều khiển tay (Jogging):** Nhấn **`COORD`** để chuyển đổi giữa hệ tọa độ **`JOINT`** (từng khớp `S, L, U, R, B, T`), **`CARTESIAN`** (`X, Y, Z, Rx, Ry, Rz`) và **`TOOL`**. Dùng **`FAST` / `SLOW`** để chọn cấp tốc độ (`INCH`, `LOW`, `MED`, `HIGH`).
3. **Dạy điểm & Lưu tọa độ (`VARIABLE`):**
   * Mở thẻ **`VARIABLE`** (hoặc `POS/VAR`), dùng phím mũi tên **`▲` / `▼`** chọn biến vị trí cần sửa (`P000`–`P005`).
   * Điều khiển tay máy tới đúng vị trí mục tiêu và nhấn **`MODIFY`** để lưu đè tọa độ hiện tại vào biến `Pxxx`.
4. **Chạy thử & Chạy tự động:**
   * Chạy từng điểm kiểm tra va chạm bằng phím **`FWD` / `BWD`**, hoặc giữ **`INTERLOCK` + `TEST START`** để chạy thử chuỗi lệnh.
   * Chuyển sang chế độ **`PLAY`**, bật **`SERVO ON`** và nhấn **`START`** để chạy tự động toàn bộ chương trình `.JBI`.

---

## 4. Cấu trúc thư mục dự án

```text
RobotSim_Workbench/
├── motomini_6dof_sim.py          # Tệp khởi chạy chính của phần mềm mô phỏng
├── README.md                     # Tài liệu giới thiệu & hướng dẫn nhanh trên GitHub
├── app/
│   ├── gui.py                    # Giao diện chính, Teach Pendant YRC1000micro & Bảng điều khiển
│   ├── scene.py                  # Dựng cảnh 3D OpenGL, vật liệu ánh kim loại & quỹ đạo TCP
│   ├── station.py                # Logic điều khiển trạm, Gantry C1, R2 viền mí, Camera AI & AGV
│   ├── kin.py                    # Động học thuận/ngược (FK/IK) 6-DOF MotoMINI & kiểm tra va chạm
│   └── inform.py                 # Bộ phân tích cú pháp & thông dịch tập lệnh INFORM III
├── programs/
│   ├── R1_GAP_SP.jbi             # Chương trình mẫu cấp phôi cho Robot R1
│   ├── R2_HAN_VUONG.jbi          # Chương trình mẫu viền mí nắp cho Robot R2
│   └── R3_PHANLOAI.jbi           # Chương trình mẫu phân loại OK/NG & đóng thùng cho Robot R3
├── models/stl/                   # Thư viện mô hình CAD 3D (.STL) của robot, thiết bị & phôi thiếc
├── docs/                         # Tài liệu hướng dẫn chi tiết (.docx), sơ đồ đấu dây & hình ảnh
└── tests/                        # Bộ kiểm thử tự động động học và va chạm trạm
```
