'use client';

import { useEffect, useState } from 'react';

/* Kết quả các lần mổ. Mô phỏng (ví dụ NeuroSim ở /neurosim) tự ghi vào
 * localStorage khi ca kết thúc; phòng mô phỏng chỉ đọc lại. Không có
 * tài khoản: kết quả nằm trên trình duyệt này.
 *
 * Khoá và hình dạng phải khớp bên ghi: neurosim/src/sim/Sim.ts (saveResult). */

export type Outcome = 'success' | 'partial' | 'fail';

export type Result = {
  at: number;
  outcome: Outcome;
  score: number;
  /** giây */
  opTime: number;
  /** mL */
  bloodLoss: number;
  stepsDone: number;
  totalSteps: number;
  endedEarly: boolean;
  /** chuột ảo đã mổ hộ một phần hoặc cả ca */
  usedDemo: boolean;
};

export const OUTCOME_LABEL: Record<Outcome, string> = {
  success: 'Đạt',
  partial: 'Đạt một phần',
  fail: 'Chưa đạt',
};

const key = (slug: string) => `simlab:results:${slug}`;

function read(slug: string): Result[] {
  try {
    const raw = JSON.parse(localStorage.getItem(key(slug)) ?? '[]');
    return Array.isArray(raw) ? raw.filter((r) => r && typeof r.score === 'number' && typeof r.at === 'number') : [];
  } catch {
    return [];
  }
}

/** Kết quả của một ca, mới nhất trước. `null` = chưa đọc xong (lúc SSR và ngay sau khi tải trang). */
export function useResults(slug: string): Result[] | null {
  const [results, setResults] = useState<Result[] | null>(null);
  useEffect(() => {
    const load = () => setResults(read(slug));
    load();
    // quay lại từ tab mô phỏng, hoặc tab khác vừa ghi: đọc lại
    window.addEventListener('storage', load);
    window.addEventListener('pageshow', load);
    document.addEventListener('visibilitychange', load);
    return () => {
      window.removeEventListener('storage', load);
      window.removeEventListener('pageshow', load);
      document.removeEventListener('visibilitychange', load);
    };
  }, [slug]);
  return results;
}

/** Kết quả mới nhất của nhiều ca, cho thư viện. */
export function useLatestResults(slugs: string[]): Record<string, Result | undefined> | null {
  const [map, setMap] = useState<Record<string, Result | undefined> | null>(null);
  const joined = slugs.join('|');
  useEffect(() => {
    const load = () => setMap(Object.fromEntries(joined.split('|').map((s) => [s, read(s)[0]])));
    load();
    window.addEventListener('storage', load);
    window.addEventListener('pageshow', load);
    document.addEventListener('visibilitychange', load);
    return () => {
      window.removeEventListener('storage', load);
      window.removeEventListener('pageshow', load);
      document.removeEventListener('visibilitychange', load);
    };
  }, [joined]);
  return map;
}

export function clearResults(slug: string) {
  try {
    localStorage.removeItem(key(slug));
    window.dispatchEvent(new Event('storage'));
  } catch {
    /* bỏ qua */
  }
}

export const fmtDuration = (sec: number) => `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`;

export function fmtWhen(at: number) {
  const d = new Date(at);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  const time = d.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' });
  return sameDay ? `Hôm nay ${time}` : `${d.toLocaleDateString('vi-VN', { day: '2-digit', month: '2-digit' })} ${time}`;
}
