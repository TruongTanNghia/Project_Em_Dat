import Link from 'next/link';
import { Ocular } from './mo-phong/components/Ocular';
import { CASES, SPECIALTIES } from './mo-phong/data/cases';
import './simlab-teaser.css';

/* SimLabTeaser — dải giới thiệu Phòng mô phỏng trên trang chính, đặt
 * ngay sau sáu case. Sáu case là AI đọc ảnh; dải này là bước kế tiếp:
 * tự tay mổ thử. Nền luôn tối (token --canvas) ở cả hai theme để đoạn
 * quay phẫu trường nổi lên. Số liệu đọc thẳng từ thư viện ca. */
export function SimLabTeaser() {
  const ready = CASES.filter((c) => c.status === 'ready').length;
  const planned = CASES.length - ready;
  const first = CASES.find((c) => c.hasDossier);

  return (
    <section className="sim-teaser" id="phong-mo-phong" aria-labelledby="sim-teaser-title">
      <div className="sim-teaser-lens fx-reveal">
        <Ocular />
      </div>

      <div className="sim-teaser-copy fx-reveal">
        <p className="sim-teaser-kicker">Mới · Mô phỏng giải phẫu</p>
        <h2 id="sim-teaser-title">
          Đọc phim xong, <em>vào phòng mổ thử.</em>
        </h2>
        <p className="sim-teaser-lede">
          Một thư viện ca mô phỏng theo chuyên khoa: chọn ca, đọc hồ sơ, vào mổ từng bước, làm sai
          có hậu quả, cuối ca có bảng nhận xét. Chạy trên trình duyệt và trên kính Meta Quest.
        </p>

        <div className="sim-teaser-actions">
          <Link href="/mo-phong" className="sim-teaser-cta">
            Mở thư viện ca
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" aria-hidden="true">
              <path d="M5 12h14M13 6l6 6-6 6" />
            </svg>
          </Link>
          {first && (
            <Link href={`/mo-phong/${first.slug}`} className="sim-teaser-link">
              Xem ca đầu tiên
            </Link>
          )}
        </div>

        <dl className="sim-teaser-spec">
          <div><dt>Thư viện</dt><dd>{ready} ca sẵn sàng · {planned} ca sắp có</dd></div>
          <div><dt>Chuyên khoa</dt><dd>{SPECIALTIES.map((s) => s.name).join(' · ')}</dd></div>
          <div><dt>Kính</dt><dd>Meta Quest 3 / 3S · WebXR</dd></div>
        </dl>
      </div>
    </section>
  );
}
