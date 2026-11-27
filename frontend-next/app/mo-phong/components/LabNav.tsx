'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';

/* Thanh điều hướng của Phòng mô phỏng. Mục đang mở được đánh dấu. */

const TABS = [
  { href: '/mo-phong', label: 'Thư viện ca' },
  { href: '/mo-phong/kinh-vr', label: 'Kính VR' },
];

export function LabNav() {
  const path = usePathname();
  // hồ sơ ca (/mo-phong/<slug>) thuộc về "Thư viện ca"
  const current = path.startsWith('/mo-phong/kinh-vr') ? '/mo-phong/kinh-vr' : '/mo-phong';
  return (
    <nav className="lab-tabs" aria-label="Phòng mô phỏng">
      {TABS.map((t) => (
        <Link key={t.href} href={t.href} className="lab-tab" aria-current={t.href === current ? 'page' : undefined}>
          {t.label}
        </Link>
      ))}
    </nav>
  );
}
