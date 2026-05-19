import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import jsPDF from 'jspdf';
import Card from '../components/common/Card';
import StatCard from '../components/common/StatCard';
import Button from '../components/common/Button';
import Alert from '../components/common/Alert';
import { useNeuroTrack } from '../context/NeuroTrackContext';

const palette = ['#38bdf8', '#a855f7', '#fbbf24', '#22c55e', '#ef4444'];

function DashboardPage() {
  const { lastAudioSession, lastMonitorSession } = useNeuroTrack();
  const [reportMessage, setReportMessage] = useState<string | null>(null);

  const attentionTrend = useMemo(
    () =>
      lastMonitorSession?.history?.map((p, idx) => ({
        ...p,
        label:
          lastMonitorSession.history.length < 15
            ? new Date(p.timestamp).toLocaleTimeString()
            : `T+${idx}s`,
      })) ?? [],
    [lastMonitorSession],
  );

  const audioProbabilities = useMemo(() => {
    if (!lastAudioSession) return [];
    const base = Math.round((lastAudioSession.confidence ?? 0) * 100);
    const remainder = Math.max(0, 100 - base);
    const neutral = Math.round(remainder * 0.4);
    const other = Math.max(0, remainder - neutral);
    const label = lastAudioSession.predictionLabel.toLowerCase();
    return [
      { label: 'ASD', value: label.includes('asd') ? base : other },
      { label: 'Depression', value: label.includes('depress') ? base : other },
      { label: 'Neutral', value: label.includes('neutral') ? base : neutral },
    ];
  }, [lastAudioSession]);

  const focusDistribution = useMemo(() => {
    if (!lastMonitorSession?.history?.length) return [];
    let high = 0;
    let moderate = 0;
    let low = 0;
    lastMonitorSession.history.forEach((p) => {
      if (p.attentionScore > 0.8) high += 1;
      else if (p.attentionScore > 0.6) moderate += 1;
      else low += 1;
    });
    return [
      { name: 'Highly Focused', value: high },
      { name: 'Moderately Focused', value: moderate },
      { name: 'Distracted', value: low },
    ];
  }, [lastMonitorSession]);

  const combinedSummary = useMemo(() => {
    if (lastAudioSession && lastMonitorSession) {
      return `Audio suggests ${lastAudioSession.predictionLabel} (${Math.round(
        lastAudioSession.confidence * 100,
      )}% confidence). Last attention session was ${lastMonitorSession.statusLabel.toLowerCase()} with an average score of ${
        lastMonitorSession.avgAttention
      }.`;
    }
    if (!lastAudioSession && !lastMonitorSession) {
      return 'Run audio screening and start a live monitor session to see combined insights here.';
    }
    if (!lastAudioSession) {
      return 'Run audio screening to pair with your latest attention monitor session.';
    }
    return 'Start the live monitor to generate a paired attention summary.';
  }, [lastAudioSession, lastMonitorSession]);

  const generateReport = () => {
    if (!lastAudioSession && !lastMonitorSession) {
      setReportMessage('Please run at least one audio or monitor session before generating a report.');
      return;
    }
    const doc = new jsPDF();
    doc.setFontSize(18);
    doc.text('NeuroTrack Report', 14, 20);
    doc.setFontSize(11);
    doc.text(`Generated: ${new Date().toLocaleString()}`, 14, 30);

    let cursor = 42;

    const addSection = (title: string) => {
      doc.setFontSize(14);
      doc.text(title, 14, cursor);
      cursor += 8;
      doc.setFontSize(11);
    };

    if (lastAudioSession) {
      addSection('Audio Screening Summary');
      doc.text(`Prediction: ${lastAudioSession.predictionLabel}`, 14, cursor);
      cursor += 6;
      doc.text(`Confidence: ${Math.round(lastAudioSession.confidence * 100)}%`, 14, cursor);
      cursor += 6;
      doc.text(`Timestamp: ${new Date(lastAudioSession.timestamp).toLocaleString()}`, 14, cursor);
      cursor += 6;
      doc.text(`MFCC variance: ${lastAudioSession.mfccVariance ?? '--'}`, 14, cursor);
      cursor += 10;
    }

    if (lastMonitorSession) {
      addSection('Attention Monitor Summary');
      doc.text(`Average attention: ${lastMonitorSession.avgAttention}`, 14, cursor);
      cursor += 6;
      doc.text(`Max attention: ${lastMonitorSession.maxAttention}`, 14, cursor);
      cursor += 6;
      doc.text(`Min attention: ${lastMonitorSession.minAttention}`, 14, cursor);
      cursor += 6;
      doc.text(`Status: ${lastMonitorSession.statusLabel}`, 14, cursor);
      cursor += 6;
      doc.text(`Duration: ${lastMonitorSession.durationSeconds}s`, 14, cursor);
      cursor += 10;
    }

    addSection('Combined Interpretation (non-clinical)');
    doc.text(doc.splitTextToSize(combinedSummary, 180), 14, cursor);
    cursor += 14;

    addSection('Suggested next steps');
    doc.text('- Re-run audio screening with a fresh sample if context changed.', 14, cursor);
    cursor += 6;
    doc.text('- Collect a longer attention session to stabilize averages.', 14, cursor);
    cursor += 6;
    doc.text('- Share the PDF with your clinical supervisor for review.', 14, cursor);

    doc.save(`NeuroTrack_Report_${new Date().toISOString().split('T')[0]}.pdf`);
    setReportMessage('Report generated and downloaded.');
  };

  return (
    <div className="space-y-8">
      <div>
        <p className="text-sm uppercase tracking-[0.2em] text-slate-400">Dashboard</p>
        <h1 className="text-3xl font-semibold text-white">Dashboard &amp; Reports</h1>
        <p className="mt-2 max-w-3xl text-slate-300">
          Combined view of your latest audio screening and live attention monitor sessions. Charts refresh automatically
          as you capture new data.
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <StatCard
          label="Last Audio Result"
          value={lastAudioSession ? lastAudioSession.predictionLabel : 'No data'}
          hint={
            lastAudioSession
              ? `${Math.round(lastAudioSession.confidence * 100)}% • ${new Date(
                  lastAudioSession.timestamp,
                ).toLocaleString()}`
              : 'Upload audio on the Audio Screening page.'
          }
        />
        <StatCard
          label="Last Monitor Session"
          value={lastMonitorSession ? `${lastMonitorSession.avgAttention}` : 'No data'}
          hint={
            lastMonitorSession
              ? `${lastMonitorSession.durationSeconds}s • ${lastMonitorSession.statusLabel}`
              : 'Start the live monitor to capture attention scores.'
          }
        />
        <StatCard label="Summary" value="Combined insights" hint={combinedSummary} />
      </div>

      <Card title="Summary" subtitle="Quick interpretation">
        <p className="text-slate-200">{combinedSummary}</p>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Attention over time" subtitle="Latest monitor session">
          {attentionTrend.length === 0 ? (
            <p className="text-sm text-slate-400">No monitor data yet.</p>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={attentionTrend}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ background: '#0f172a', border: '1px solid #1f2937' }}
                    formatter={(value: number) => value.toFixed(2)}
                  />
                  <Line type="monotone" dataKey="attentionScore" stroke={palette[0]} strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card title="Audio probabilities" subtitle="ASD vs Depression vs Neutral">
          {!lastAudioSession ? (
            <p className="text-sm text-slate-400">Run audio screening to see probabilities.</p>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={audioProbabilities}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="label" tick={{ fill: '#94a3b8' }} />
                  <YAxis tick={{ fill: '#94a3b8' }} />
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #1f2937' }} />
                  <Bar dataKey="value" fill={palette[1]} radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Focus distribution" subtitle="Portion of time in each attention band">
          {!focusDistribution.length ? (
            <p className="text-sm text-slate-400">Start a monitor session to populate this chart.</p>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={focusDistribution} dataKey="value" nameKey="name" innerRadius={50} outerRadius={90} paddingAngle={2}>
                    {focusDistribution.map((entry, idx) => (
                      <Cell key={entry.name} fill={palette[idx % palette.length]} />
                    ))}
                  </Pie>
                  <Legend />
                  <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #1f2937' }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card title="Generate Report" subtitle="Download a combined NeuroTrack PDF (non-medical)">
          <p className="mb-4 text-sm text-slate-300">
            Generate a combined NeuroTrack report based on your latest audio and attention monitor sessions. This is not
            a medical diagnosis.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={generateReport}>Generate Report</Button>
            <Button
              variant="secondary"
              onClick={() => {
                setReportMessage('Print view triggered.');
                window.print();
              }}
            >
              Print View
            </Button>
          </div>
          {reportMessage && (
            <Alert tone="info" className="mt-4">
              {reportMessage}
            </Alert>
          )}
        </Card>
      </div>
    </div>
  );
}

export default DashboardPage;
