'use client';

import Link from 'next/link';
import { OUTCOME_LABEL, clearResults, fmtDuration, fmtWhen, useResults } from '../lib/results';

/* LaunchPanel — cột phải của hồ sơ ca: ba cách vào ca (tự mổ, xem demo,
 * kính VR) và lịch sử các lần mổ trên trình duyệt này. */
export function LaunchPanel({
  slug,
  thumbnail,
  run,
  demo,
  headset,
}: {
  slug: string;
  thumbnail?: string;
  run: string;
  demo: string;
  headset: boolean;
}) {
  const results = useResults(slug);

  return (
    <aside className="launch" aria-label="Vào ca mổ">
      {thumbnail && <img src={thumbnail} alt="" width={1280} height={720} />}

      <div className="launch-actions">
        <a href={run} className="btn btn-primary btn-lg">
          Vào phòng mổ
        </a>
        <a href={demo} className="btn btn-secondary">
          Xem demo tự mổ
        </a>
        {headset && (
          <Link href="/mo-phong/kinh-vr" className="btn btn-secondary">
            Mổ bằng kính VR
          </Link>
        )}
        <p className="launch-note">
          Demo là chuột ảo mổ hết ca cho bạn xem. Bấm chuột bất cứ lúc nào để giành lại và tự làm tiếp.
        </p>
      </div>

      <div className="launch-history">
        <h2>Các lần mổ của bạn</h2>

        {results === null && (
          <div aria-hidden="true">
            <span className="skeleton skeleton-line" />
            <span className="skeleton skeleton-line" />
          </div>
        )}

        {results && results.length === 0 && (
          <p className="launch-empty">
            Chưa có lần nào. Khi bạn kết thúc ca, điểm và kết luận sẽ hiện ở đây để so sánh giữa các lần.
          </p>
        )}

        {results && results.length > 0 && (
          <>
            <ol className="runs">
              {results.slice(0, 5).map((r) => (
                <li key={r.at}>
                  <span className="runs-score">{r.score}</span>
                  <span className="runs-main">
                    <b className={`outcome outcome-${r.outcome}`}>{OUTCOME_LABEL[r.outcome]}</b>
                    <small>
                      {r.stepsDone}/{r.totalSteps} bước · {fmtDuration(r.opTime)} · mất {r.bloodLoss} mL
                      {r.usedDemo ? ' · có dùng demo' : ''}
                    </small>
                  </span>
                  <time dateTime={new Date(r.at).toISOString()}>{fmtWhen(r.at)}</time>
                </li>
              ))}
            </ol>
            <button type="button" className="launch-clear" onClick={() => clearResults(slug)}>
              Xoá lịch sử
            </button>
          </>
        )}

        <p className="launch-note">Kết quả lưu trên trình duyệt này, không gửi đi đâu.</p>
      </div>
    </aside>
  );
}
