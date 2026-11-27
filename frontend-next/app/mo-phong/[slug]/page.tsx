import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { LaunchPanel } from '../components/LaunchPanel';
import { StepViewer } from '../components/StepViewer';
import { KINDS, findCase, specialtyName } from '../data/cases';
import { DOSSIERS } from '../data/dossiers';

/* Hồ sơ một ca mô phỏng: bệnh án, mục tiêu, các bước, dụng cụ, tình
 * huống sai, điều khiển. Cột phải là bảng vào mổ và lịch sử kết quả. */

type Props = { params: Promise<{ slug: string }> };

export const dynamicParams = false;
export const generateStaticParams = () => Object.keys(DOSSIERS).map((slug) => ({ slug }));

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const c = findCase((await params).slug);
  return c ? { title: `${c.title} · Phòng mô phỏng`, description: c.summary } : {};
}

const SECTIONS = [
  { id: 'benh-an', label: 'Bệnh án' },
  { id: 'cac-buoc', label: 'Các bước' },
  { id: 'dung-cu', label: 'Dụng cụ' },
  { id: 'tinh-huong-sai', label: 'Tình huống sai' },
  { id: 'dieu-khien', label: 'Điều khiển' },
  { id: 'gioi-han', label: 'Giới hạn' },
];

export default async function CaseDossier({ params }: Props) {
  const { slug } = await params;
  const c = findCase(slug);
  const d = DOSSIERS[slug];
  if (!c || !d) notFound();

  return (
    <>
      <nav className="crumbs" aria-label="Đường dẫn">
        <Link href="/mo-phong">Thư viện ca</Link>
        <span aria-hidden="true">/</span>
        <span>{specialtyName(c.specialty)}</span>
        <span aria-hidden="true">/</span>
        <span aria-current="page">{c.title}</span>
      </nav>

      <header className="dossier-head">
        <h1>{c.title}</h1>
        <p>{d.patient}</p>
        <ul className="chips">
          <li>{specialtyName(c.specialty)}</li>
          <li>{KINDS[c.kind]}</li>
          <li>Đường mổ: {d.approach}</li>
          {c.scale && <li>{c.scale}</li>}
          {c.headset && <li className="is-accent">Kính VR / AR</li>}
        </ul>
      </header>

      <div className="dossier">
        <div className="dossier-main">
          <nav className="subnav" aria-label="Mục trong hồ sơ">
            {SECTIONS.map((s) => (
              <a key={s.id} href={`#${s.id}`}>{s.label}</a>
            ))}
          </nav>

          <section id="benh-an" className="sec">
            <h2>Bệnh án</h2>
            <div className="prose">
              {d.brief.map((p) => <p key={p}>{p}</p>)}
            </div>
            <h3>Mục tiêu của ca</h3>
            <ol className="goals">
              {d.objectives.map((o) => <li key={o}>{o}</li>)}
            </ol>
          </section>

          <section id="cac-buoc" className="sec">
            <h2>Các bước</h2>
            <p className="sec-lede">
              {d.steps.length} bước theo đúng trình tự trong phòng mổ, rồi một bảng nhận xét. Ảnh là
              màn hình thật của mô phỏng.
            </p>
            <StepViewer steps={d.steps} debrief={d.debrief} />
          </section>

          <section id="dung-cu" className="sec">
            <h2>Dụng cụ</h2>
            <table className="dt">
              <thead>
                <tr><th scope="col">Phím</th><th scope="col">Dụng cụ</th><th scope="col">Cách dùng</th></tr>
              </thead>
              <tbody>
                {d.tools.map((t) => (
                  <tr key={t.key}><td><kbd>{t.key}</kbd></td><th scope="row">{t.name}</th><td>{t.tip}</td></tr>
                ))}
              </tbody>
            </table>
          </section>

          <section id="tinh-huong-sai" className="sec">
            <h2>Tình huống sai và hậu quả</h2>
            <p className="sec-lede">Mô phỏng không chỉ có đường đi đúng. Đây là những lỗi nó để bạn mắc.</p>
            <table className="dt">
              <thead>
                <tr><th scope="col">Nếu bạn</th><th scope="col">Thì</th></tr>
              </thead>
              <tbody>
                {d.mistakes.map((m) => (
                  <tr key={m.wrong}><th scope="row">{m.wrong}</th><td>{m.cost}</td></tr>
                ))}
              </tbody>
            </table>
          </section>

          <section id="dieu-khien" className="sec">
            <h2>Điều khiển trên máy tính</h2>
            <table className="dt">
              <thead>
                <tr><th scope="col">Phím / chuột</th><th scope="col">Tác dụng</th></tr>
              </thead>
              <tbody>
                {d.controls.map((k) => (
                  <tr key={k.keys}><td><kbd>{k.keys}</kbd></td><td>{k.does}</td></tr>
                ))}
              </tbody>
            </table>
            {c.headset && (
              <p className="sec-foot">
                Dùng kính thì tay cầm thay chuột. Xem bảng nút ở trang <Link href="/mo-phong/kinh-vr">Kính VR</Link>.
              </p>
            )}
          </section>

          <section id="gioi-han" className="sec">
            <h2>Giới hạn của ca này</h2>
            <ul className="limits">
              {d.limits.map((l) => <li key={l}>{l}</li>)}
            </ul>
          </section>
        </div>

        <LaunchPanel slug={slug} thumbnail={c.thumbnail} run={d.launch.run} demo={d.launch.demo} headset={c.headset} />
      </div>
    </>
  );
}
