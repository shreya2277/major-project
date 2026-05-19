import type { AudioSession, MonitorPoint, MonitorSession } from '../context/NeuroTrackContext';

const API_BASE = import.meta.env.VITE_NEUROFOCUS_API || 'http://localhost:8001';
const WS_BASE = API_BASE.replace(/^http/i, 'ws');
export const FRAME_URL = `${API_BASE}/monitor/frame.jpg`;
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export async function uploadAudioForInference(file: File): Promise<AudioSession> {
  // TODO: Replace with real API call to FastAPI backend
  await wait(900 + Math.random() * 900);
  const predictions = ['ASD risk', 'Depression risk', 'Neutral'];
  const predictionLabel = predictions[Math.floor(Math.random() * predictions.length)];
  const confidence = parseFloat((0.68 + Math.random() * 0.3).toFixed(2));
  const mfccVariance = parseFloat((20 + Math.random() * 25).toFixed(2));
  const tempo = Math.floor(70 + Math.random() * 40);

  return {
    predictionLabel,
    confidence,
    timestamp: new Date().toISOString(),
    mfccVariance,
    tempo,
    beatsPerMin: tempo,
    raw: {
      note: 'Mock payload. TODO: connect to backend.',
      fileName: file.name,
      inferenceDurationMs: Math.floor(800 + Math.random() * 500),
      modelVersion: 'placeholder-v0',
    },
  };
}

export async function startAttentionMonitor(): Promise<void> {
  try {
    const res = await fetch(`${API_BASE}/monitor/start`, { method: 'POST' });
    if (!res.ok) {
      throw new Error(`Failed to start attention monitor: ${res.status}`);
    }
  } catch (err) {
    console.warn('startAttentionMonitor falling back to mock stream', err);
  }
}

export async function stopAttentionMonitor(): Promise<MonitorSession> {
  try {
    const res = await fetch(`${API_BASE}/monitor/stop`, { method: 'POST' });
    if (!res.ok) {
      throw new Error(`Failed to stop attention monitor: ${res.status}`);
    }
    const data = await res.json();
    const history: MonitorPoint[] = (data.history ?? []).map((p: any) => ({
      timestamp: p.timestamp,
      attentionScore: Number(p.attention_score ?? p.attentionScore ?? 0),
    }));
    const summary: MonitorSession = {
      avgAttention: Number(data.avgAttention ?? 0),
      maxAttention: Number(data.maxAttention ?? 0),
      minAttention: Number(data.minAttention ?? 0),
      durationSeconds: Number(data.durationSeconds ?? history.length),
      statusLabel: data.statusLabel ?? 'Unknown',
      history,
      raw: data,
    };
    return summary;
  } catch (err) {
    console.warn('stopAttentionMonitor falling back to local summary', err);
    return {
      avgAttention: 0,
      maxAttention: 0,
      minAttention: 0,
      durationSeconds: 0,
      statusLabel: 'Unknown',
      history: [],
      raw: { fallback: true, error: String(err) },
    };
  }
}

export function subscribeToAttentionUpdates(onData: (point: MonitorPoint) => void): () => void {
  let closed = false;
  let interval: number | null = null;
  let ws: WebSocket | null = null;

  const emitMock = () => {
    if (closed) return;
    const attentionScore = parseFloat((0.35 + Math.random() * 0.6).toFixed(2));
    onData({ timestamp: new Date().toISOString(), attentionScore });
  };

  const startMock = () => {
    if (interval !== null) return;
    interval = window.setInterval(emitMock, 1000);
  };

  try {
    ws = new WebSocket(`${WS_BASE}/monitor/stream`);
    const fallbackTimer = window.setTimeout(() => {
      startMock();
    }, 1200);

    ws.onopen = () => {
      window.clearTimeout(fallbackTimer);
    };

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data);
        const score = parsed.attention_score ?? parsed.attentionScore;
        if (typeof score === 'number') {
          onData({ timestamp: parsed.timestamp ?? new Date().toISOString(), attentionScore: Number(score) });
        }
      } catch (err) {
        console.error('WebSocket parse error', err);
      }
    };

    ws.onerror = (err) => {
      console.error('WebSocket error; falling back to mock stream', err);
      startMock();
    };

    ws.onclose = () => {
      startMock();
    };
  } catch (err) {
    console.warn('WebSocket init failed; using mock stream', err);
    startMock();
  }

  return () => {
    closed = true;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close(1000, 'user-stop');
    }
    if (interval !== null) {
      window.clearInterval(interval);
    }
  };
}
