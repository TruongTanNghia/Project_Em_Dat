import Image from 'next/image';
import Link from 'next/link';
import { LabNav } from './components/LabNav';
import './simlab.css';

/* Khung chung của Phòng mô phỏng: thanh trên cùng + nội dung + chân trang.
 * Mọi trang con (/mo-phong, /mo-phong/<ca>, /mo-phong/kinh-vr) dùng khung này.
 *
 * Phòng mô phỏng luôn tối (data-theme="dark"): đây là phòng kỹ năng đã
 * giảm đèn để nhìn rõ phẫu trường, không đổi theo nút sáng/tối của trang chính. */
export default function SimLabLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="simlab" data-theme="dark">
      <header className="lab-top">
        <div className="lab-wrap lab-top-in">
          <Link href="/mo-phong" className="lab-brand" aria-label="Phòng mô phỏng, về thư viện ca">
            <Image src="/img/logo.png" alt="ADA Group" width={1264} height={843} priority />
            <span>Phòng mô phỏng</span>
          </Link>
          <LabNav />
          <div className="lab-top-links">
            <Link href="/legacy.html">Phòng đọc AI</Link>
            <Link href="/">Trang chính</Link>
          </div>
        </div>
      </header>

      <main className="lab-wrap lab-main">{children}</main>

      <footer className="lab-wrap lab-foot">
        <span>© 2026 ADA Group · TruongTanNghia</span>
        <span>Dùng để trình diễn và dạy trình tự. Không dùng để ra quyết định lâm sàng.</span>
      </footer>
    </div>
  );
}
