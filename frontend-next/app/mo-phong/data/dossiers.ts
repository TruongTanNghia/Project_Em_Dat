import { kepClipTuiPhinh } from './kep-clip-tui-phinh-ic-pc';
import type { Dossier } from './types';

/* Sổ đăng ký hồ sơ: ca nào có trang /mo-phong/<slug> thì có mặt ở đây.
 * Viết hồ sơ mới trong data/<tên-ca>.ts rồi thêm một dòng. */
export const DOSSIERS: Record<string, Dossier> = {
  [kepClipTuiPhinh.slug]: kepClipTuiPhinh,
};
