/* Cách điều khiển bằng tay cầm Meta Quest, dùng chung cho các ca có chế
 * độ kính. Lấy từ neurosim/docs/HUONG-DAN-KINH-VR.md. */

export const HEADSET_RIGHT: { control: string; does: string }[] = [
  { control: 'Chỉ tay cầm', does: 'Đưa dụng cụ, thay cho chuột' },
  { control: 'Cò (trigger)', does: 'Giữ để cắt, hút, đốt, nghe Doppler, mở lưỡi clip' },
  { control: 'Nắm (grip)', does: 'Rời kìm khỏi clip' },
  { control: 'A', does: 'Sang bước tiếp; ở bảng nhận xét: mổ lại' },
  { control: 'B', does: 'Bật hoặc tắt gợi ý' },
  { control: 'Cần gạt lên, xuống', does: 'Phóng kính; khi cầm clip: tiến, lùi clip' },
  { control: 'Cần gạt trái, phải', does: 'Xoay kính quanh điểm ngắm' },
];

export const HEADSET_LEFT: { control: string; does: string }[] = [
  { control: 'Chỉ tay cầm', does: 'Ống hút tay trái đi theo' },
  { control: 'Cần gạt trái, phải', does: 'Đổi dụng cụ' },
  { control: 'Cần gạt lên', does: 'Chụp ICG' },
  { control: 'Cò (trigger)', does: 'Mở bảng chọn clip, lấy clip đang chọn' },
  { control: 'Nắm (grip)', does: 'Dừng demo, đóng bảng chọn clip' },
  { control: 'X', does: 'Bật hoặc dừng demo tự mổ' },
  { control: 'Y', does: 'Đặt lại điểm nhìn' },
];

export const HEADSET_NOTES: string[] = [
  'Trong kính, mô phỏng tự chuyển sang đồ hoạ nhẹ để giữ tốc độ khung hình.',
  'Nhãn tên cấu trúc (ICA, M1…) là chữ trên màn hình nên không hiện trong kính; việc đã xác định vẫn được tích trong bảng bên trái.',
  'Phẫu trường không nằm thẳng trước mặt thì nhìn vào chỗ muốn đặt rồi bấm Y.',
  'Thoát kính: nắm cả hai tay cầm và giữ một giây, hoặc bấm nút Meta rồi chọn Exit.',
];
