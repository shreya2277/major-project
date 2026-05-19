import { Link, useNavigate } from 'react-router-dom';
import Button from '../components/common/Button';

const bullets = [
  'Audio screening from short speech samples',
  'Live attention monitoring via webcam',
  'Combined dashboard & downloadable report',
];

function HomePage() {
  const navigate = useNavigate();

  return (
    <div className="grid gap-10 lg:grid-cols-2 lg:items-center">
      <div className="space-y-6">
        <div className="space-y-3">
          <p className="inline-flex rounded-full border border-slate-700/80 bg-slate-800/50 px-3 py-1 text-xs font-semibold text-slate-300">
            NeuroTrack Portal
          </p>
          <h1 className="text-3xl font-bold leading-tight text-white sm:text-4xl">
            NeuroTrack: Audio biomarkers & real-time attention tracking
          </h1>
          <p className="max-w-xl text-lg text-slate-300">
            Screen ASD / depression risk from speech, monitor attention live via webcam, and combine results in a
            single, modern dashboard experience.
          </p>
        </div>

        <ul className="space-y-2 text-slate-200">
          {bullets.map((item) => (
            <li key={item} className="flex items-start gap-3">
              <span className="mt-1 h-2.5 w-2.5 rounded-full bg-gradient-to-r from-primary to-accent" />
              <span>{item}</span>
            </li>
          ))}
        </ul>

        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={() => navigate('/audio')}>Start Audio Screening</Button>
          <Button variant="secondary" onClick={() => navigate('/monitor')}>
            Launch Live Monitor
          </Button>
          <Link to="/dashboard" className="text-sm text-slate-300 underline-offset-4 hover:text-white hover:underline">
            View Dashboard &amp; Reports
          </Link>
        </div>
      </div>

      <div className="relative">
        <div className="gradient-card relative overflow-hidden rounded-3xl p-8 text-white shadow-card">
          <div className="absolute -right-10 -top-10 h-48 w-48 rounded-full bg-primary/20 blur-3xl" />
          <div className="absolute -bottom-12 -left-6 h-40 w-40 rounded-full bg-accent/25 blur-3xl" />
          <div className="relative space-y-6">
            <p className="text-sm uppercase tracking-[0.2em] text-slate-300">Live Intelligence</p>
            <h2 className="text-2xl font-semibold">Unified neuro-behavioral signals</h2>
            <p className="max-w-md text-slate-200">
              Upload speech, stream attention scores, and synthesize insights. NeuroTrack keeps results organized for
              fast decision-making.
            </p>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-2xl border border-white/10 bg-white/5 p-4 backdrop-blur">
                <p className="text-xs uppercase tracking-wide text-slate-200">Screening</p>
                <p className="text-3xl font-semibold">ASD / MDD</p>
                <p className="text-sm text-slate-200">Inference-ready scaffolding</p>
              </div>
              <div className="rounded-2xl border border-white/10 bg-white/5 p-4 backdrop-blur">
                <p className="text-xs uppercase tracking-wide text-slate-200">Attention</p>
                <p className="text-3xl font-semibold">0.00</p>
                <p className="text-sm text-slate-200">Live score placeholder</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default HomePage;
