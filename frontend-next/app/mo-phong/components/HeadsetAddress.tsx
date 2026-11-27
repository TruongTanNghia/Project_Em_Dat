'use client';

import { useEffect, useState } from 'react';

/* HeadsetAddress — hiện đúng địa chỉ cần gõ trong trình duyệt của kính
 * (thư viện ca, để chọn ca ngay trong kính) và cho biết trình duyệt đang
 * mở trang này có vào được VR hay không. Kính chỉ cho vào chế độ VR qua
 * HTTPS (hoặc localhost). */

type Support = 'checking' | 'vr' | 'none' | 'insecure';

const NOTE: Record<Support, string> = {
  checking: 'Đang kiểm tra trình duyệt này…',
  vr: 'Trình duyệt này vào được VR. Chọn một ca có nhãn Kính VR, vào phòng mổ rồi bấm "Mổ trong kính VR".',
  none: 'Trình duyệt này không có chế độ VR. Trên máy tính vẫn mổ được bằng chuột và bàn phím.',
  insecure: 'Trang đang mở qua HTTP nên kính sẽ không cho vào VR. Hãy mở bằng địa chỉ HTTPS.',
};

export function HeadsetAddress({ path = '/mo-phong' }: { path?: string }) {
  const [address, setAddress] = useState(`…${path}`);
  const [support, setSupport] = useState<Support>('checking');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setAddress(`${window.location.origin}${path}`);

    if (!window.isSecureContext) {
      setSupport('insecure');
      return;
    }
    const xr = (navigator as Navigator & { xr?: { isSessionSupported(mode: string): Promise<boolean> } }).xr;
    if (!xr) {
      setSupport('none');
      return;
    }
    // Có trình duyệt không bao giờ trả lời câu hỏi này: sau 3 giây coi như không có VR.
    let settled = false;
    const settle = (s: Support) => {
      if (!settled) {
        settled = true;
        setSupport(s);
      }
    };
    const timer = window.setTimeout(() => settle('none'), 3000);
    xr.isSessionSupported('immersive-vr')
      .then((ok) => settle(ok ? 'vr' : 'none'))
      .catch(() => settle('none'));
    return () => window.clearTimeout(timer);
  }, [path]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(address);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* trình duyệt chặn clipboard: người dùng vẫn đọc và gõ tay được */
    }
  };

  return (
    <div className="headset-address">
      <div className="headset-url">
        <code>{address}</code>
        <button type="button" className="btn btn-secondary" onClick={copy}>
          {copied ? 'Đã chép' : 'Chép'}
        </button>
      </div>
      <p className={`headset-support is-${support}`} role="status">
        <span className="dot" aria-hidden="true" />
        {NOTE[support]}
      </p>
    </div>
  );
}
