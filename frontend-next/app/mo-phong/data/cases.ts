import type { CaseKind, CaseStatus, SimCase, SpecialtyId } from './types';

/* THƯ VIỆN CA MÔ PHỎNG
 *
 * Thêm một ca mới = thêm một phần tử vào CASES.
 *  - Ca mới chỉ là kế hoạch: status 'planned', không cần gì thêm.
 *  - Ca đã chạy được: status 'ready', hasDossier true, rồi viết hồ sơ
 *    trong data/<tên-ca>.ts và đăng ký ở data/dossiers.ts.
 *
 * Bốn ca 'planned' bên dưới là ĐỀ XUẤT, đặt theo bốn chuyên khoa mà
 * phòng đọc AI đang có. Sửa tên hoặc xoá tuỳ kế hoạch thật. */

export const SPECIALTIES: { id: SpecialtyId; name: string }[] = [
  { id: 'neuro', name: 'Thần kinh' },
  { id: 'lung', name: 'Phổi' },
  { id: 'spine', name: 'Cột sống' },
  { id: 'breast', name: 'Vú' },
];

export const KINDS: Record<CaseKind, string> = {
  'ca-mo': 'Ca mổ',
  'thu-thuat': 'Thủ thuật',
  'giai-phau': 'Giải phẫu 3D',
};

export const STATUS: Record<CaseStatus, string> = {
  ready: 'Sẵn sàng',
  planned: 'Sắp có',
};

export const CASES: SimCase[] = [
  {
    slug: 'kep-clip-tui-phinh-ic-pc',
    title: 'Kẹp clip túi phình IC-PC phải',
    summary: 'Đường mổ pterional: mở khe Sylvius, bóc tách cổ túi, kẹp clip, xác nhận, rồi cắt u màng não và khâu màng cứng.',
    specialty: 'neuro',
    kind: 'ca-mo',
    status: 'ready',
    headset: true,
    scale: '8 bước · 10 dụng cụ',
    thumbnail: '/mo-phong/steps/step-04.jpg',
    hasDossier: true,
  },
  {
    slug: 'nao-3d-vi-tri-khoi-u',
    title: 'Não 3D và vị trí khối u',
    summary: 'Mô hình não xoay được, chọn từng thuỳ, đánh dấu vị trí khối u sau khi AI phân đoạn MRI.',
    specialty: 'neuro',
    kind: 'giai-phau',
    status: 'ready',
    headset: false,
    scale: 'Mô hình GLB',
    linkedModule: 'Case 02 · MRI não',
    externalHref: '/legacy.html#brain',
    externalLabel: 'Mở phòng đọc',
  },
  {
    slug: 'lay-u-nao-theo-duong-mo',
    title: 'Lấy u não theo đường mổ đã lập',
    summary: 'Mở nắp sọ, tiếp cận khối u theo đường mổ đã chọn, lấy u, đóng vết mổ.',
    specialty: 'neuro',
    kind: 'ca-mo',
    status: 'planned',
    headset: true,
    linkedModule: 'Case 02 · MRI não',
  },
  {
    slug: 'sinh-thiet-not-phoi',
    title: 'Sinh thiết nốt phổi dưới hướng dẫn CT',
    summary: 'Chọn đường kim và đưa kim tới nốt phổi mà AI đã định vị trên CT.',
    specialty: 'lung',
    kind: 'thu-thuat',
    status: 'planned',
    headset: true,
    linkedModule: 'Case 03 · CT phổi',
  },
  {
    slug: 'bom-xi-mang-than-dot-song',
    title: 'Bơm xi măng thân đốt sống',
    summary: 'Đặt kim qua cuống vào thân đốt sống bị xẹp mà AI đã gắn cờ trên CT.',
    specialty: 'spine',
    kind: 'thu-thuat',
    status: 'planned',
    headset: true,
    linkedModule: 'Case 05 · CT cột sống',
  },
  {
    slug: 'sinh-thiet-loi-u-vu',
    title: 'Sinh thiết lõi khối u vú dưới siêu âm',
    summary: 'Đưa kim sinh thiết tới khối u vú mà AI đã khoanh trên ảnh siêu âm.',
    specialty: 'breast',
    kind: 'thu-thuat',
    status: 'planned',
    headset: true,
    linkedModule: 'Case 06 · Siêu âm vú',
  },
];

export const specialtyName = (id: SpecialtyId) => SPECIALTIES.find((s) => s.id === id)?.name ?? id;

export const findCase = (slug: string) => CASES.find((c) => c.slug === slug);
