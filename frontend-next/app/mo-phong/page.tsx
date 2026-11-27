import type { Metadata } from 'next';
import { CaseLibrary } from './components/CaseLibrary';
import { NextUp } from './components/NextUp';
import { CASES, SPECIALTIES } from './data/cases';
import { DOSSIERS } from './data/dossiers';

export const metadata: Metadata = {
  title: 'Thư viện ca mô phỏng · ADA Group',
  description:
    'Phòng mô phỏng phẫu thuật: chọn ca theo chuyên khoa, đọc hồ sơ, vào mổ trên trình duyệt hoặc bằng kính Meta Quest, rồi xem lại kết quả.',
};

export default function Library() {
  const ready = CASES.filter((c) => c.status === 'ready').length;
  const planned = CASES.length - ready;
  // ca đầu tiên có hồ sơ là ca được mời mổ
  const featured = CASES.find((c) => c.hasDossier && DOSSIERS[c.slug]);

  return (
    <>
      <header className="lab-pagehead">
        <h1>Thư viện ca mô phỏng</h1>
        <p>
          {ready} ca sẵn sàng, {planned} ca sắp có, {SPECIALTIES.length} chuyên khoa. Chọn một ca
          để đọc hồ sơ rồi vào mổ.
        </p>
      </header>

      {featured && <NextUp c={featured} launchHref={DOSSIERS[featured.slug].launch.run} />}

      <CaseLibrary />
    </>
  );
}
