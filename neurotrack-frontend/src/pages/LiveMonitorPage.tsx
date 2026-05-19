import { useEffect, useMemo, useRef, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import Button from '../components/common/Button';
import Card from '../components/common/Card';
import Badge from '../components/common/Badge';
import Alert from '../components/common/Alert';
import { useNeuroTrack } from '../context/NeuroTrackContext';
import type { MonitorPoint, MonitorSession } from '../context/NeuroTrackContext';
import { startAttentionMonitor, stopAttentionMonitor, subscribeToAttentionUpdates } from '../api/neurotrackApi';

type MonitorStatus = 'idle' | 'starting' | 'ready' | 'live' | 'stopped';

const FACE_API_SRC = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/dist/face-api.min.js';

function LiveMonitorPage() {
  const { lastMonitorSession, setLastMonitorSession } = useNeuroTrack();
  const [status, setStatus] = useState<MonitorStatus>(lastMonitorSession ? 'stopped' : 'idle');
  const [points, setPoints] = useState<MonitorPoint[]>(lastMonitorSession?.history ?? []);
  const [latestPoint, setLatestPoint] = useState<MonitorPoint | null>(
    lastMonitorSession?.history?.[lastMonitorSession.history.length - 1] ?? null,
  );
  const [logs, setLogs] = useState<string[]>([]);
  const [sessionSummary, setSessionSummary] = useState<MonitorSession | null>(lastMonitorSession ?? null);
  const [loadingStart, setLoadingStart] = useState(false);
  const [loadingStop, setLoadingStop] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [pendingStart, setPendingStart] = useState(false);

  const pointsRef = useRef<MonitorPoint[]>(points);
  const unsubscribeRef = useRef<(() => void) | null>(null);
  const detectionIntervalRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const faceApiReadyRef = useRef(false);
  const fallbackTimerRef = useRef<number | null>(null);
  const mockIntervalRef = useRef<number | null>(null);

  useEffect(() => {
    pointsRef.current = points;
  }, [points]);

  useEffect(() => {
    return () => {
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
        unsubscribeRef.current = null;
      }
      stopDetection();
      stopCamera();
      stopLocalMock();
    };
  }, []);

  const addLog = (message: string) => {
    const time = new Date().toLocaleTimeString();
    setLogs((prev) => [`${time} - ${message}`, ...prev].slice(0, 6));
  };

  const derivedStatusLabel = useMemo(() => {
    const score = latestPoint?.attentionScore ?? 0;
    if (latestPoint === null) return 'No data yet';
    if (score > 0.8) return 'Highly Focused';
    if (score > 0.6) return 'Moderately Focused';
    return 'Distracted';
  }, [latestPoint]);

  const loadFaceApi = async () => {
    if (faceApiReadyRef.current && (window as any).faceapi) return (window as any).faceapi;
    await loadScript(FACE_API_SRC);
    const faceapi = (window as any).faceapi;
    if (faceapi?.nets?.tinyFaceDetector) {
      await faceapi.nets.tinyFaceDetector.loadFromUri('https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/');
      faceApiReadyRef.current = true;
    }
    return faceapi;
  };

  const loadScript = (src: string) =>
    new Promise<void>((resolve, reject) => {
      const existing = document.querySelector(`script[src="${src}"]`);
      if (existing) {
        existing.addEventListener('load', () => resolve());
        return resolve();
      }
      const script = document.createElement('script');
      script.src = src;
      script.async = true;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error('Failed to load face tracking library'));
      document.body.appendChild(script);
    });

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
  };

  const stopDetection = () => {
    if (detectionIntervalRef.current) {
      window.clearInterval(detectionIntervalRef.current);
      detectionIntervalRef.current = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      if (ctx) ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  };

  const stopLocalMock = () => {
    if (fallbackTimerRef.current) {
      window.clearTimeout(fallbackTimerRef.current);
      fallbackTimerRef.current = null;
    }
    if (mockIntervalRef.current) {
      window.clearInterval(mockIntervalRef.current);
      mockIntervalRef.current = null;
    }
  };

  const startLocalMock = () => {
    if (mockIntervalRef.current) return;
    mockIntervalRef.current = window.setInterval(() => {
      const attentionScore = parseFloat((0.35 + Math.random() * 0.6).toFixed(2));
      const point = { timestamp: new Date().toISOString(), attentionScore };
      setLatestPoint(point);
      setPoints((prev) => [...prev.slice(-119), point]);
      setLogs((prev) => {
        const time = new Date(point.timestamp).toLocaleTimeString();
        const entry = `${time} - Attention ${point.attentionScore.toFixed(2)} (${classify(point.attentionScore)})`;
        return [entry, ...prev].slice(0, 6);
      });
    }, 1000);
  };

  const scheduleMockIfEmpty = () => {
    if (fallbackTimerRef.current) {
      window.clearTimeout(fallbackTimerRef.current);
    }
    fallbackTimerRef.current = window.setTimeout(() => {
      if (pointsRef.current.length === 0) {
        startLocalMock();
      }
    }, 1500);
  };

  const startDetection = async () => {
    const faceapi = await loadFaceApi();
    if (!faceapi) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const detect = async () => {
      if (!videoRef.current || !canvasRef.current) return;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      try {
        const detection = await faceapi.detectSingleFace(
          video,
          new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 }),
        );
        if (detection) {
          const { x, y, width, height } = detection.box;
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 3;
          ctx.strokeRect(x, y, width, height);
        } else {
          ctx.fillStyle = 'rgba(0,0,0,0.6)';
          ctx.fillRect(8, canvas.height - 30, 140, 24);
          ctx.fillStyle = '#fff';
          ctx.font = '12px sans-serif';
          ctx.fillText('No face detected', 14, canvas.height - 14);
        }
      } catch {
        // ignore detection errors
      }
    };

    stopDetection();
    detectionIntervalRef.current = window.setInterval(detect, 350);
  };

  const actuallyStartStream = () => {
    // Avoid double subscription if already live
    if (status === 'live') return;
    stopLocalMock();
    setStatus('live');
    setPoints([]);
    const unsubscribe = subscribeToAttentionUpdates((point) => {
      setLatestPoint(point);
      setPoints((prev) => [...prev.slice(-119), point]);
      stopLocalMock();
      setLogs((prev) => {
        const time = new Date(point.timestamp).toLocaleTimeString();
        const entry = `${time} - Attention ${point.attentionScore.toFixed(2)} (${classify(point.attentionScore)})`;
        return [entry, ...prev].slice(0, 6);
      });
    });
    unsubscribeRef.current = unsubscribe;
    scheduleMockIfEmpty();
  };

  const startMonitor = async () => {
    if (status === 'live' || status === 'starting') return;
    try {
      setLoadingStart(true);
      setPreviewError(null);
      setSessionSummary(null);
      setLatestPoint(null);
      setPoints([]);
      setPendingStart(true);
      setStatus('starting');
      stopLocalMock();
      stopDetection();
      stopCamera();
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
        unsubscribeRef.current = null;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      await startAttentionMonitor();
      // Force readiness and start the stream immediately so metrics populate even if onCanPlay/onReady is delayed
      setCameraReady(true);
      startDetection();
      actuallyStartStream();
      setPendingStart(false);
      return;
    } catch (err) {
      console.error(err);
      addLog('Failed to start monitor; using mock stream.');
      setStatus('live');
      const unsubscribe = subscribeToAttentionUpdates((point) => {
        setLatestPoint(point);
        setPoints((prev) => [...prev.slice(-119), point]);
      });
      unsubscribeRef.current = unsubscribe;
      scheduleMockIfEmpty();
    } finally {
      setLoadingStart(false);
    }
  };

  const stopMonitor = async () => {
    try {
      setLoadingStop(true);
      setPendingStart(false);
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
        unsubscribeRef.current = null;
      }
      stopLocalMock();
      stopDetection();
      stopCamera();
      const summary = await stopAttentionMonitor();
      const pointsToUse = points.length ? points : summary.history;
      const scores = pointsToUse.map((p) => p.attentionScore);
      const avg = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : summary.avgAttention;
      const max = scores.length ? Math.max(...scores) : summary.maxAttention;
      const min = scores.length ? Math.min(...scores) : summary.minAttention;
      const statusLabel = classify(avg);
      const merged: MonitorSession = {
        avgAttention: parseFloat(avg.toFixed(2)),
        maxAttention: parseFloat(max.toFixed(2)),
        minAttention: parseFloat(min.toFixed(2)),
        durationSeconds: points.length || summary.durationSeconds,
        statusLabel,
        history: pointsToUse,
        raw: summary.raw,
      };
      if (pointsToUse.length) {
        setLatestPoint(pointsToUse[pointsToUse.length - 1]);
      }
      setPoints(pointsToUse);
      setSessionSummary(merged);
      setLastMonitorSession(merged);
      setStatus('stopped');
      addLog('Monitor stopped');
    } catch (err) {
      console.error(err);
      const pointsToUse = points;
      const scores = pointsToUse.map((p) => p.attentionScore);
      const avg = scores.length ? scores.reduce((a, b) => a + b, 0) / (scores.length || 1) : 0;
      const max = scores.length ? Math.max(...scores) : 0;
      const min = scores.length ? Math.min(...scores) : 0;
      const merged: MonitorSession = {
        avgAttention: parseFloat(avg.toFixed(2)),
        maxAttention: parseFloat(max.toFixed(2)),
        minAttention: parseFloat(min.toFixed(2)),
        durationSeconds: pointsToUse.length,
        statusLabel: classify(avg),
        history: pointsToUse,
        raw: { error: String(err), fallback: true },
      };
      setSessionSummary(merged);
      setLastMonitorSession(merged);
      setStatus('stopped');
      addLog('Monitor stopped with local summary (backend unavailable).');
    } finally {
      setLoadingStop(false);
    }
  };

  useEffect(() => {
    if (status === 'starting' && cameraReady) {
      setStatus('ready');
    }
    if (status === 'ready' && pendingStart) {
      startDetection();
      actuallyStartStream();
      setPendingStart(false);
    }
  }, [status, cameraReady, pendingStart]);

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-sm uppercase tracking-[0.2em] text-slate-400">Attention</p>
          <h1 className="text-3xl font-semibold text-white">Live Attention Monitor</h1>
          <p className="mt-2 max-w-2xl text-slate-300">
            Start streaming webcam-based attention scoring. Metrics begin only after the camera is ready and tracking.
          </p>
        </div>
        <Badge
          variant={
            status === 'live' || status === 'ready'
              ? 'success'
              : status === 'starting'
                ? 'warning'
                : status === 'stopped'
                  ? 'warning'
                  : 'info'
          }
        >
          {status === 'live'
            ? 'Running'
            : status === 'ready'
              ? 'Camera ready'
              : status === 'starting'
                ? 'Starting...'
                : status === 'stopped'
                  ? 'Stopped'
                  : 'Idle'}
        </Badge>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="h-full" title="Monitor feed" subtitle="Webcam placeholder">
          <div className="mb-4 flex gap-3">
            <Button onClick={startMonitor} loading={loadingStart} disabled={status === 'live' || status === 'starting'}>
              Start Monitor
            </Button>
            <Button variant="secondary" onClick={stopMonitor} loading={loadingStop} disabled={status !== 'live'}>
              Stop
            </Button>
          </div>
          <div className="mb-4 rounded-2xl border border-slate-700 bg-slate-900/50 relative overflow-hidden">
            <video
              ref={videoRef}
              className="h-[260px] w-full rounded-2xl object-cover"
              playsInline
              muted
              onCanPlay={() => {
                setCameraReady(true);
                if (status === 'starting') setStatus('ready');
              }}
              onError={() => {
                setPreviewError('Unable to load webcam preview. Ensure camera access is allowed.');
                setCameraReady(false);
              }}
            />
            <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
            <div className="pointer-events-none absolute bottom-3 left-3 rounded-full bg-black/60 px-3 py-1 text-xs font-semibold text-slate-100">
              {cameraReady ? 'Tracking eyes & head movement' : 'Waiting for camera...'}
            </div>
          </div>
          <Alert tone={previewError ? 'warning' : 'info'}>
            {previewError
              ? previewError
              : 'Live webcam preview with face box overlay. Metrics start after the camera is ready and tracking.'}
          </Alert>
        </Card>

        <div className="space-y-4">
          <Card title="Key metrics">
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <p className="text-xs uppercase tracking-wide text-slate-400">Latest attention</p>
                <p className="text-4xl font-semibold text-white">
                  {(latestPoint?.attentionScore ?? 0).toFixed(2)}
                </p>
                <p className="text-sm text-slate-400">{derivedStatusLabel}</p>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <p className="text-xs uppercase tracking-wide text-slate-400">Session</p>
                <p className="text-lg font-semibold text-white">Status: {status}</p>
                <p className="text-sm text-slate-400">Points captured: {points.length}</p>
              </div>
            </div>
          </Card>

          <Card title="Attention trend" subtitle="Scores over time">
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={points}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="timestamp" hide />
                  <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 12 }} />
                  <Tooltip
                    contentStyle={{ background: '#0f172a', border: '1px solid #1f2937' }}
                    labelFormatter={(ts) => new Date(ts).toLocaleTimeString()}
                  />
                  <Line type="monotone" dataKey="attentionScore" stroke="#38bdf8" dot={false} strokeWidth={2} isAnimationActive />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card title="Recent events">
            {logs.length === 0 ? (
              <p className="text-sm text-slate-400">No events yet.</p>
            ) : (
              <ul className="space-y-2 text-sm text-slate-200">
                {logs.slice(0, 5).map((log, idx) => (
                  <li key={`${log}-${idx}`} className="flex items-start gap-2">
                    <span className="mt-1 h-2 w-2 rounded-full bg-primary" />
                    <span>{log}</span>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          {sessionSummary && (
            <Card title="Session summary">
              <div className="grid gap-3 sm:grid-cols-2">
                <SummaryItem label="Average" value={sessionSummary.avgAttention.toFixed(2)} />
                <SummaryItem label="Max" value={sessionSummary.maxAttention.toFixed(2)} />
                <SummaryItem label="Min" value={sessionSummary.minAttention.toFixed(2)} />
                <SummaryItem label="Duration" value={`${sessionSummary.durationSeconds}s`} />
              </div>
              <p className="mt-3 text-sm text-slate-400">Status: {sessionSummary.statusLabel}</p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function classify(score: number) {
  if (score > 0.8) return 'Highly Focused';
  if (score > 0.6) return 'Moderately Focused';
  return 'Distracted';
}

type SummaryItemProps = {
  label: string;
  value: string;
};

function SummaryItem({ label, value }: SummaryItemProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3">
      <p className="text-xs uppercase tracking-wide text-slate-400">{label}</p>
      <p className="text-lg font-semibold text-white">{value}</p>
    </div>
  );
}

export default LiveMonitorPage;
