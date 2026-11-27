import type { Dossier } from './types';

/* Hồ sơ ca "Kẹp clip túi phình IC-PC phải" (NeuroSim).
 * Nội dung lấy nguyên từ mô phỏng: neurosim/src/sim/stages.ts (bệnh án,
 * dụng cụ), README.md (tình huống sai, phím, giới hạn) và
 * docs/tung-buoc (lời mô tả từng bước, ảnh chụp). */

export const kepClipTuiPhinh: Dossier = {
  slug: 'kep-clip-tui-phinh-ic-pc',
  patient: 'Nữ 58 tuổi · chưa vỡ · 6,5 mm · vòm hướng sau – ngoài – dưới',
  approach: 'Pterional phải',
  brief: [
    'Bệnh nhân nữ 58 tuổi, tình cờ phát hiện túi phình động mạch cảnh trong – thông sau (IC-PC) bên phải, chưa vỡ, kích thước 6,5 mm, có bleb ở vòm.',
    'Đường mổ: mở sọ trán – thái dương (pterional) phải. Xương và màng cứng đã mở xong; bạn bắt đầu từ lúc đặt kính vi phẫu lên khe Sylvius.',
    'Khi mở sọ còn thấy một u màng não nhỏ (khoảng 1 cm) dính trên mặt vỏ thùy thái dương, cách khe Sylvius hơn 2 cm.',
  ],
  objectives: [
    'Kẹp kín cổ túi phình.',
    'Giữ nguyên dòng chảy của động mạch thông sau (PCom) và động mạch mạch mạc trước (AChA); không chạm thần kinh vận nhãn.',
    'Cắt bỏ u màng não, cầm máu giường u, rồi khâu đóng màng cứng.',
  ],
  steps: [
    {
      n: 1,
      title: 'Mở khe Sylvius',
      body: 'Kéo vi phẫu cắt màng nhện nông ở bờ trán của tĩnh mạch Sylvius theo đường chấm, rồi bấm cắt từng dải màng nhện sâu. Khe há dần ra.',
      image: '/mo-phong/steps/step-01.jpg',
      alt: 'Mặt vỏ não với khe Sylvius đã hé, các dải màng nhện lộ ra',
    },
    {
      n: 2,
      title: 'Xác định M1',
      body: 'Lần theo M2 về phía gần, chỉ M1 bằng que bóc tách, rồi cắt màng nhện dọc M1 tới chỗ chia đôi ICA.',
      image: '/mo-phong/steps/step-02.jpg',
      alt: 'Kính vi phẫu chui vào khe, thấy các nhánh M2',
    },
    {
      n: 3,
      title: 'Xác định ICA và thần kinh thị',
      body: 'Đặt vén não lên thùy trán, mở bể cảnh và bể thị – cảnh, hút dịch não tủy cho não chùng, chỉ ra ICA và thần kinh thị.',
      image: '/mo-phong/steps/step-03.jpg',
      alt: 'Vùng mổ chính với ICA, túi phình và thần kinh thị, đang đặt vén não',
    },
    {
      n: 4,
      title: 'Kiểm tra PCom, bóc tách cổ túi',
      body: 'Cắt màng nhện quanh cổ túi, chỉ gốc PCom và AChA, tách dính giữa cổ túi với hai mạch này, chỉ thần kinh vận nhãn. Không chạm bleb ở vòm.',
      image: '/mo-phong/steps/step-04.jpg',
      alt: 'Cận cảnh cổ túi phình, kéo vi phẫu đang cắt dây dính',
    },
    {
      n: 5,
      title: 'Kẹp clip',
      body: 'Chọn clip, đưa tới cổ túi, mở lưỡi, ôm trọn cổ sát thành ICA rồi đóng lại và rời kìm. Túi ngừng đập, đổi màu.',
      image: '/mo-phong/steps/step-05.jpg',
      alt: 'Kìm mang clip tiến vào cổ túi phình',
    },
    {
      n: 6,
      title: 'Xác nhận bảo tồn PCom',
      body: 'Chụp mạch huỳnh quang ICG, nghe Doppler PCom và AChA, nội soi mặt sau ICA, chọc vòm túi xác nhận đã xẹp.',
      image: '/mo-phong/steps/step-06.jpg',
      alt: 'Ảnh chụp mạch huỳnh quang ICG: mạch sáng dần, túi đã kẹp không ngấm thuốc',
    },
    {
      n: 7,
      title: 'Cắt bỏ khối u',
      body: 'Cắt theo vòng chấm quanh u, nhấc u ra bằng que bóc tách, đốt cầm máu giường u bằng dao lưỡng cực.',
      image: '/mo-phong/steps/step-07.jpg',
      alt: 'Khối u đã được nhấc ra, giường u lộ ra và đang cầm máu',
    },
    {
      n: 8,
      title: 'Khâu đóng màng cứng',
      body: 'Kính lùi ra, hai vạt màng cứng phủ phẫu trường. Kim khâu lần lượt 7 mũi rời dọc mép, hai mép khép kín dần.',
      image: '/mo-phong/steps/step-08.jpg',
      alt: 'Hai vạt màng cứng đang được khâu, mép khép lại quanh từng mũi',
    },
  ],
  debrief: {
    title: 'Nhận xét sau mổ',
    body: 'Điểm, kết luận và từng mục đúng hay sai, kèm lời giải thích vì sao.',
    image: '/mo-phong/steps/step-09.jpg',
    alt: 'Bảng nhận xét cuối ca với điểm và từng mục đánh giá',
  },
  tools: [
    { key: '1', name: 'Ống hút', tip: 'Giữ chuột để hút dịch, hút máu' },
    { key: '2', name: 'Kéo vi phẫu', tip: 'Giữ và rê để cắt màng; bấm để cắt dải' },
    { key: '3', name: 'Dao lưỡng cực', tip: 'Bấm vào điểm chảy máu để đốt cầm máu' },
    { key: '4', name: 'Que bóc tách', tip: 'Bấm vào cấu trúc để chỉ ra, xác nhận' },
    { key: '5', name: 'Vén não', tip: 'Bấm lên thùy trán để đặt; bấm lại để gỡ' },
    { key: '6', name: 'Clip', tip: 'Chọn clip rồi đặt; bấm lên clip đã đặt để gắp ra' },
    { key: '7', name: 'ICG', tip: 'Tiêm ICG, chụp mạch huỳnh quang' },
    { key: '8', name: 'Doppler', tip: 'Đặt đầu dò lên mạch máu và giữ' },
    { key: '9', name: 'Nội soi', tip: 'Giữ chuột để nhìn mặt sau ICA' },
    { key: '0', name: 'Kim', tip: 'Chọc vòm túi sau khi kẹp kín; khâu màng cứng ở bước đóng' },
  ],
  mistakes: [
    { wrong: 'Cắt vào tĩnh mạch Sylvius', cost: 'Chảy máu, phải đốt lưỡng cực.' },
    { wrong: 'Đặt vén não lên thùy thái dương', cost: 'Bị chặn, kèm lời giải thích vì sao.' },
    {
      wrong: 'Chạm vào vòm túi, hoặc chọc kim khi chưa kẹp kín',
      cost: 'Vỡ túi: máu tràn phẫu trường, phải hút, chặn ICA đoạn gần bằng clip tạm thời, rồi kẹp cổ túi.',
    },
    {
      wrong: 'Clip kẹp nhầm PCom hoặc AChA',
      cost: 'Không báo ngay. Người học phải tự phát hiện bằng Doppler, ICG, nội soi, hoặc thấy MEP tụt.',
    },
    {
      wrong: 'Clip đặt cao, không vượt hết cổ, quá dài, hoặc quên tháo clip tạm',
      cost: 'Sót cổ túi hoặc túi còn ngấm thuốc; ghi trong bảng nhận xét.',
    },
    {
      wrong: 'Cắt vào khối u, kéo u ra khi chưa cắt rời, quên cầm máu giường u, khâu thiếu mũi',
      cost: 'Từng lỗi được ghi trong bảng nhận xét, kèm lý do.',
    },
  ],
  controls: [
    { keys: '1 – 0', does: 'Chọn dụng cụ' },
    { keys: 'Chuột', does: 'Đưa dụng cụ; giữ để cắt, hút, đốt, nghe Doppler' },
    { keys: 'Con lăn', does: 'Phóng kính (khi cầm clip: tiến, lùi clip)' },
    { keys: '← → ↑ ↓', does: 'Xoay kính quanh điểm ngắm' },
    { keys: 'A D · Q E · R F', does: 'Xoay lưỡi clip, nghiêng kìm' },
    { keys: 'Enter', does: 'Rời kìm khỏi clip' },
    { keys: 'C', does: 'Mở bảng chọn clip' },
    { keys: 'Space', does: 'Sang bước tiếp' },
    { keys: 'H', does: 'Bật hoặc tắt gợi ý' },
    { keys: 'Esc', does: 'Dừng demo, tự làm tiếp' },
  ],
  limits: [
    'Giải phẫu là mô hình sơ đồ dựng bằng code, không dựng từ ảnh chụp của bệnh nhân.',
    'Lời hướng dẫn và cách chấm điểm soạn theo sách vi phẫu, chưa được bác sĩ ngoại thần kinh duyệt.',
    'Không có vật lý mô mềm và không có phản hồi lực.',
    'Chỉ có một biến thể giải phẫu.',
  ],
  launch: { run: '/neurosim', demo: '/neurosim?mode=demo' },
};
