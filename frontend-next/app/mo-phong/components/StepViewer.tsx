'use client';

import { useState } from 'react';
import type { Step } from '../data/types';

/* StepViewer — xem trước các bước của một ca: chọn bước ở cột trái,
 * màn hình bên phải hiện ảnh chụp thật và lời mô tả của bước đó. */
export function StepViewer({ steps, debrief }: { steps: Step[]; debrief: Omit<Step, 'n'> }) {
  const frames = [...steps.map((s) => ({ ...s, tag: String(s.n).padStart(2, '0') })), { ...debrief, n: 0, tag: '✓' }];
  const [active, setActive] = useState(0);
  const f = frames[active];

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      e.preventDefault();
      setActive((i) => Math.min(frames.length - 1, i + 1));
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      e.preventDefault();
      setActive((i) => Math.max(0, i - 1));
    }
  };

  return (
    <div className="stepv">
      <div className="stepv-list" role="tablist" aria-label="Các bước" aria-orientation="vertical" onKeyDown={onKey}>
        {frames.map((s, i) => (
          <button
            key={s.tag}
            type="button"
            role="tab"
            id={`step-tab-${i}`}
            aria-selected={i === active}
            aria-controls="step-panel"
            tabIndex={i === active ? 0 : -1}
            onClick={() => setActive(i)}
          >
            <span className="stepv-n">{s.tag}</span>
            <span>{s.title}</span>
          </button>
        ))}
      </div>

      <div className="stepv-panel" role="tabpanel" id="step-panel" aria-labelledby={`step-tab-${active}`}>
        <img key={f.image} src={f.image} alt={f.alt} width={1280} height={720} />
        <div className="stepv-text">
          <h3>
            <span className="stepv-n">{f.tag}</span> {f.title}
          </h3>
          <p>{f.body}</p>
        </div>
      </div>
    </div>
  );
}
