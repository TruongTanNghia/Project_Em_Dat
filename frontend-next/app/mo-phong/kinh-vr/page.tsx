import type { Metadata } from 'next';
import Link from 'next/link';
import { HeadsetAddress } from '../components/HeadsetAddress';
import { CASES } from '../data/cases';
import { HEADSET_LEFT, HEADSET_NOTES, HEADSET_RIGHT } from '../data/headset';

/* Kết nối kính: một trang dùng chung cho mọi ca có chế độ kính. */

export const metadata: Metadata = {
  title: 'Kính VR · Phòng mô phỏng',
  description: 'Cách vào ca mổ bằng kính Meta Quest 3 / 3S qua WebXR, và bảng nút tay cầm.',
};

export default function HeadsetGuide() {
  const ready = CASES.filter((c) => c.headset && c.status === 'ready');

  return (
    <>
      <nav className="crumbs" aria-label="Đường dẫn">
        <Link href="/mo-phong">Thư viện ca</Link>
        <span aria-hidden="true">/</span>
        <span aria-current="page">Kính VR</span>
      </nav>

      <header className="lab-pagehead">
        <h1>Mổ bằng kính Meta Quest</h1>
        <p>
          Không cần cài ứng dụng: mô phỏng chạy trong trình duyệt của kính. Phẫu trường hiện trước
          mặt, tay cầm phải là dụng cụ, tay cầm trái là ống hút.
        </p>
      </header>

      <div className="vr">
        <section className="sec">
          <h2>Kết nối</h2>
          <ol className="howto">
            <li>
              <b>Đeo kính Meta Quest 3 hoặc 3S, mở Browser.</b>
              <span>Kính và máy chủ phải truy cập được nhau qua mạng.</span>
            </li>
            <li>
              <b>Gõ địa chỉ thư viện ca:</b>
              <HeadsetAddress />
            </li>
            <li>
              <b>Chọn một ca có nhãn Kính VR, bấm Vào phòng mổ.</b>
              <span>
                Hiện có {ready.length} ca:{' '}
                {ready.map((c, i) => (
                  <span key={c.slug}>
                    {i > 0 && ', '}
                    <Link href={`/mo-phong/${c.slug}`}>{c.title}</Link>
                  </span>
                ))}
                .
              </span>
            </li>
            <li>
              <b>Bấm Mổ trong kính VR.</b>
              <span>Hoặc Hiện giữa phòng thật (AR) để phẫu trường nổi giữa phòng. Kính hỏi quyền thì chọn Allow.</span>
            </li>
          </ol>
        </section>

        <figure className="vr-view">
          <img
            src="/mo-phong/vr-headset-view.jpg"
            alt="Góc nhìn trong kính: phẫu trường nổi trước mặt, bảng bước mổ bên trái, sinh hiệu bên phải"
            width={1280}
            height={720}
          />
          <figcaption>Góc nhìn trong kính, chụp từ bộ giả lập Quest 3.</figcaption>
        </figure>
      </div>

      <section className="sec">
        <h2>Tay cầm</h2>
        <div className="hands">
          <table className="dt">
            <caption>Tay phải</caption>
            <tbody>
              {HEADSET_RIGHT.map((r) => (
                <tr key={r.control}><th scope="row">{r.control}</th><td>{r.does}</td></tr>
              ))}
            </tbody>
          </table>
          <table className="dt">
            <caption>Tay trái</caption>
            <tbody>
              {HEADSET_LEFT.map((r) => (
                <tr key={r.control}><th scope="row">{r.control}</th><td>{r.does}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="sec">
        <h2>Lưu ý</h2>
        <ul className="limits">
          {HEADSET_NOTES.map((n) => <li key={n}>{n}</li>)}
          <li>
            Chế độ kính mới được kiểm thử bằng bộ giả lập Quest 3 trên máy tính, chưa chạy trên kính
            thật.
          </li>
        </ul>
      </section>
    </>
  );
}
