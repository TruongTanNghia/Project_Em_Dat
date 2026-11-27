/* Kiểu dữ liệu của Phòng mô phỏng.
 *
 * SimCase   = một dòng trong thư viện (mọi ca đều có).
 * Dossier   = hồ sơ đầy đủ của một ca đã chạy được (bệnh án, các bước,
 *             dụng cụ...). Ca còn "Sắp có" thì chưa có hồ sơ. */

export type SpecialtyId = 'neuro' | 'lung' | 'spine' | 'breast';

/** ca-mo: mổ từng bước · thu-thuat: thủ thuật ngắn · giai-phau: mô hình 3D để xem */
export type CaseKind = 'ca-mo' | 'thu-thuat' | 'giai-phau';

export type CaseStatus = 'ready' | 'planned';

export type SimCase = {
  /** Dùng làm đường dẫn /mo-phong/<slug> và khoá lưu kết quả. */
  slug: string;
  title: string;
  /** Một câu, hiện trong thư viện. */
  summary: string;
  specialty: SpecialtyId;
  kind: CaseKind;
  status: CaseStatus;
  /** Có chế độ kính (WebXR). */
  headset: boolean;
  /** Quy mô, ví dụ "8 bước · 10 dụng cụ". Bỏ trống nếu chưa biết. */
  scale?: string;
  /** Module AI trong phòng đọc mà ca này nối tới (nếu có). */
  linkedModule?: string;
  /** Ảnh đại diện trong public/. */
  thumbnail?: string;
  /** Có trang hồ sơ /mo-phong/<slug>. */
  hasDossier?: boolean;
  /** Ca không có hồ sơ nhưng mở được ngay ở nơi khác (ví dụ trong phòng đọc). */
  externalHref?: string;
  externalLabel?: string;
};

export type Step = {
  n: number;
  title: string;
  body: string;
  image: string;
  alt: string;
};

export type Dossier = {
  slug: string;
  /** Dòng tóm tắt bệnh nhân dưới tiêu đề. */
  patient: string;
  approach: string;
  /** Bệnh án, mỗi phần tử một đoạn. */
  brief: string[];
  objectives: string[];
  steps: Step[];
  /** Màn hình sau bước cuối. */
  debrief: Omit<Step, 'n'>;
  tools: { key: string; name: string; tip: string }[];
  mistakes: { wrong: string; cost: string }[];
  controls: { keys: string; does: string }[];
  limits: string[];
  /** Đường dẫn mở mô phỏng. */
  launch: { run: string; demo: string };
};
