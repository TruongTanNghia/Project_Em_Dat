'use client';

import Link from 'next/link';
import { useMemo, useState } from 'react';
import { CASES, KINDS, SPECIALTIES, STATUS, specialtyName } from '../data/cases';
import type { CaseKind, CaseStatus, SimCase, SpecialtyId } from '../data/types';
import { OUTCOME_LABEL, fmtWhen, useLatestResults, type Result } from '../lib/results';

/* Thư viện ca: lọc theo chuyên khoa và loại (cột trái), theo trạng thái,
 * kính VR và từ khoá (thanh trên), rồi liệt kê các ca. Ca đã chạy được
 * thì mở hồ sơ; ca "Sắp có" chỉ hiển thị. Cột "Lần gần nhất" đọc kết
 * quả mà mô phỏng ghi lại trên trình duyệt này. */

type StatusFilter = 'all' | CaseStatus;

const norm = (s: string) =>
  s
    .toLowerCase()
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/đ/g, 'd');

export function CaseLibrary() {
  const [specialty, setSpecialty] = useState<SpecialtyId | 'all'>('all');
  const [kind, setKind] = useState<CaseKind | 'all'>('all');
  const [status, setStatus] = useState<StatusFilter>('all');
  const [headsetOnly, setHeadsetOnly] = useState(false);
  const [query, setQuery] = useState('');

  const latest = useLatestResults(useMemo(() => CASES.filter((c) => c.hasDossier).map((c) => c.slug), []));

  const shown = useMemo(() => {
    const q = norm(query.trim());
    return CASES.filter(
      (c) =>
        (specialty === 'all' || c.specialty === specialty) &&
        (kind === 'all' || c.kind === kind) &&
        (status === 'all' || c.status === status) &&
        (!headsetOnly || c.headset) &&
        (!q || norm(`${c.title} ${c.summary} ${specialtyName(c.specialty)}`).includes(q))
    ).sort((a, b) => Number(b.status === 'ready') - Number(a.status === 'ready'));
  }, [specialty, kind, status, headsetOnly, query]);

  const filtered = specialty !== 'all' || kind !== 'all' || status !== 'all' || headsetOnly || query.trim() !== '';
  const reset = () => {
    setSpecialty('all');
    setKind('all');
    setStatus('all');
    setHeadsetOnly(false);
    setQuery('');
  };

  return (
    <div className="lib">
      <aside className="lib-rail" aria-label="Bộ lọc">
        <RailGroup<SpecialtyId | 'all'>
          title="Chuyên khoa"
          value={specialty}
          onChange={setSpecialty}
          items={[
            { id: 'all', name: 'Tất cả', count: CASES.length },
            ...SPECIALTIES.map((s) => ({ ...s, count: CASES.filter((c) => c.specialty === s.id).length })),
          ]}
        />
        <RailGroup<CaseKind | 'all'>
          title="Loại"
          value={kind}
          onChange={setKind}
          items={[
            { id: 'all', name: 'Tất cả', count: CASES.length },
            ...(Object.keys(KINDS) as CaseKind[]).map((k) => ({
              id: k,
              name: KINDS[k],
              count: CASES.filter((c) => c.kind === k).length,
            })),
          ]}
        />
      </aside>

      <section className="lib-main" aria-label="Danh sách ca">
        <div className="lib-toolbar">
          <label className="lib-search">
            <span className="sr-only">Tìm ca</span>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="m20 20-3.5-3.5" />
            </svg>
            <input
              type="search"
              placeholder="Tìm theo tên ca, chuyên khoa"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>

          <div className="seg" role="group" aria-label="Trạng thái">
            {(['all', 'ready', 'planned'] as StatusFilter[]).map((s) => (
              <button key={s} type="button" aria-pressed={status === s} onClick={() => setStatus(s)}>
                {s === 'all' ? 'Tất cả' : STATUS[s]}
              </button>
            ))}
          </div>

          <label className="lib-check">
            <input type="checkbox" checked={headsetOnly} onChange={(e) => setHeadsetOnly(e.target.checked)} />
            Có kính VR
          </label>

          <span className="lib-count" role="status">
            {shown.length} / {CASES.length} ca
          </span>
        </div>

        <div className="caselist" role="table" aria-label="Các ca mô phỏng">
          <div className="caselist-head" role="row">
            <span role="columnheader">Ca mô phỏng</span>
            <span role="columnheader">Chuyên khoa</span>
            <span role="columnheader">Loại</span>
            <span role="columnheader">Quy mô</span>
            <span role="columnheader">Thiết bị</span>
            <span role="columnheader">Lần gần nhất</span>
            <span role="columnheader" className="sr-only">Mở</span>
          </div>

          {shown.map((c) => (
            <CaseRow key={c.slug} c={c} latest={latest ? latest[c.slug] : undefined} loading={latest === null} />
          ))}

          {shown.length === 0 && (
            <div className="caselist-empty">
              <p>Không có ca nào khớp bộ lọc đang chọn.</p>
              <button type="button" className="btn btn-secondary" onClick={reset}>
                Bỏ hết bộ lọc
              </button>
            </div>
          )}
        </div>

        {filtered && shown.length > 0 && (
          <button type="button" className="lib-reset" onClick={reset}>
            Bỏ hết bộ lọc
          </button>
        )}
      </section>
    </div>
  );
}

function RailGroup<T extends string>({
  title,
  items,
  value,
  onChange,
}: {
  title: string;
  items: { id: T; name: string; count: number }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="rail-group">
      <h2>{title}</h2>
      <ul>
        {items.map((it) => (
          <li key={it.id}>
            <button type="button" className="rail-item" aria-pressed={value === it.id} onClick={() => onChange(it.id)}>
              <span>{it.name}</span>
              <span className="rail-count">{it.count}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function CaseRow({ c, latest, loading }: { c: SimCase; latest?: Result; loading: boolean }) {
  const planned = c.status === 'planned';

  const cells = (
    <>
      <span className="case-name" role="cell">
        <span className={`dot dot-${c.status}`} title={STATUS[c.status]} />
        <span>
          <strong>{c.title}</strong>
          <small>{c.summary}</small>
          {c.linkedModule && <small className="case-linked">Nối với {c.linkedModule}</small>}
        </span>
      </span>
      <span role="cell" data-label="Chuyên khoa">{specialtyName(c.specialty)}</span>
      <span role="cell" data-label="Loại">{KINDS[c.kind]}</span>
      <span role="cell" data-label="Quy mô">{c.scale ?? '–'}</span>
      <span role="cell" data-label="Thiết bị" className="case-devices">
        <span>Trình duyệt</span>
        {c.headset && <span className="is-headset">{planned ? 'Kính VR (dự kiến)' : 'Kính VR / AR'}</span>}
      </span>
      <span role="cell" data-label="Lần gần nhất" className="case-last">
        {!c.hasDossier ? (
          '–'
        ) : loading ? (
          <span className="skeleton" aria-hidden="true" />
        ) : latest ? (
          <>
            <b className={`outcome outcome-${latest.outcome}`}>
              {latest.score} điểm · {OUTCOME_LABEL[latest.outcome]}
            </b>
            <small>{fmtWhen(latest.at)}</small>
          </>
        ) : (
          'Chưa mổ'
        )}
      </span>
      <span role="cell" className="case-go">
        {planned ? STATUS.planned : c.hasDossier ? 'Mở hồ sơ' : c.externalLabel}
        {!planned && (
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
            <path d="M5 12h14M13 6l6 6-6 6" />
          </svg>
        )}
      </span>
    </>
  );

  if (c.hasDossier) {
    return (
      <Link href={`/mo-phong/${c.slug}`} className="case-row" role="row">
        {cells}
      </Link>
    );
  }
  if (c.externalHref) {
    return (
      <a href={c.externalHref} className="case-row" role="row">
        {cells}
      </a>
    );
  }
  return (
    <div className="case-row is-planned" role="row" aria-disabled="true">
      {cells}
    </div>
  );
}
