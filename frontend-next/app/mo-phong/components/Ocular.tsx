'use client';

import { useEffect, useRef } from 'react';
import './ocular.css';

/* Ocular — một thị kính tròn chiếu đoạn quay thật từ chế độ demo của
 * NeuroSim. Dùng ở hero của /mo-phong (hai thị kính, như nhìn qua kính
 * vi phẫu hoặc kính VR) và ở dải giới thiệu trên trang chính.
 *
 * Video chỉ chạy khi thị kính nằm trong khung nhìn, và đứng yên ở ảnh
 * poster nếu người dùng bật "giảm chuyển động". */

const VIDEO = '/mo-phong/neurosim-ocular.mp4';
const POSTER = '/mo-phong/neurosim-ocular.jpg';

/* 24 vạch chia quanh vành, vạch dài mỗi 90°. */
const TICKS = Array.from({ length: 24 }, (_, i) => i * 15);

export function Ocular({
  label,
  shift = 0,
  className = '',
}: {
  /** Chữ nhỏ dưới vành, ví dụ "Trái". */
  label?: string;
  /** Lệch ngang (%) so với tâm, để hai thị kính có thị sai nhẹ. */
  shift?: number;
  className?: string;
}) {
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    v.muted = true; // React không ghi thuộc tính muted lúc SSR; thiếu nó trình duyệt chặn autoplay
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) v.play().catch(() => {});
        else v.pause();
      },
      { threshold: 0.15 }
    );
    io.observe(v);
    return () => io.disconnect();
  }, []);

  return (
    <figure className={`ocular ${className}`}>
      <div className="ocular-lens">
        <video
          ref={ref}
          src={VIDEO}
          poster={POSTER}
          loop
          muted
          playsInline
          preload="metadata"
          aria-label="Đoạn quay chế độ demo của NeuroSim: bóc tách và kẹp clip túi phình"
          style={{ objectPosition: `${50 + shift}% 50%` }}
        />
        <svg className="ocular-reticle" viewBox="0 0 200 200" aria-hidden="true">
          {TICKS.map((deg) => (
            <line
              key={deg}
              x1="100"
              y1="4"
              x2="100"
              y2={deg % 90 === 0 ? 16 : 9}
              transform={`rotate(${deg} 100 100)`}
            />
          ))}
          <path d="M100 92v16M92 100h16" />
        </svg>
      </div>
      {label && <figcaption className="ocular-label">{label}</figcaption>}
    </figure>
  );
}
