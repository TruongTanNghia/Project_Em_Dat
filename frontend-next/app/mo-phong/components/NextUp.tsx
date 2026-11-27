'use client';

import Link from 'next/link';
import type { SimCase } from '../data/types';
import { OUTCOME_LABEL, fmtDuration, fmtWhen, useResults } from '../lib/results';

/* NextUp — dải đầu thư viện: việc nên làm tiếp. Chưa mổ lần nào thì mời
 * bắt đầu ca này; đã mổ rồi thì hiện kết quả lần gần nhất và mời mổ lại. */
export function NextUp({ c, launchHref }: { c: SimCase; launchHref: string }) {
  const results = useResults(c.slug);
  const last = results?.[0];

  return (
    <section className="nextup" aria-label={last ? 'Tiếp tục' : 'Bắt đầu'}>
      {c.thumbnail && <img src={c.thumbnail} alt="" width={1280} height={720} />}
      <div className="nextup-body">
        <p className="nextup-kicker">{results === null ? ' ' : last ? 'Lần mổ gần nhất của bạn' : 'Bắt đầu từ ca này'}</p>
        <h2>{c.title}</h2>
        {results === null ? (
          <span className="skeleton skeleton-line" aria-hidden="true" />
        ) : last ? (
          <dl className="nextup-stats">
            <div>
              <dt>Kết quả</dt>
              <dd className={`outcome outcome-${last.outcome}`}>
                {last.score} điểm · {OUTCOME_LABEL[last.outcome]}
              </dd>
            </div>
            <div>
              <dt>Tiến độ</dt>
              <dd>{last.stepsDone}/{last.totalSteps} bước</dd>
            </div>
            <div>
              <dt>Thời gian mổ</dt>
              <dd>{fmtDuration(last.opTime)}</dd>
            </div>
            <div>
              <dt>Lúc</dt>
              <dd>{fmtWhen(last.at)}</dd>
            </div>
          </dl>
        ) : (
          <p className="nextup-text">{c.summary}</p>
        )}
      </div>
      <div className="nextup-actions">
        <a href={launchHref} className="btn btn-primary">
          {last ? 'Mổ lại' : 'Vào phòng mổ'}
        </a>
        <Link href={`/mo-phong/${c.slug}`} className="btn btn-secondary">
          Xem hồ sơ ca
        </Link>
      </div>
    </section>
  );
}
