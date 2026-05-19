import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';

export type AudioSession = {
  predictionLabel: string;
  confidence: number;
  timestamp: string;
  mfccVariance?: number;
  tempo?: number;
  beatsPerMin?: number;
  raw?: any;
};

export type MonitorPoint = {
  timestamp: string;
  attentionScore: number;
};

export type MonitorSession = {
  avgAttention: number;
  maxAttention: number;
  minAttention: number;
  durationSeconds: number;
  statusLabel: string;
  history: MonitorPoint[];
  raw?: any;
};

export type NeuroTrackContextValue = {
  lastAudioSession: AudioSession | null;
  setLastAudioSession: (s: AudioSession | null) => void;
  lastMonitorSession: MonitorSession | null;
  setLastMonitorSession: (s: MonitorSession | null) => void;
};

const NeuroTrackContext = createContext<NeuroTrackContextValue | undefined>(undefined);

type ProviderProps = {
  children: ReactNode;
};

export function NeuroTrackProvider({ children }: ProviderProps) {
  const [lastAudioSession, setLastAudioSession] = useState<AudioSession | null>(null);
  const [lastMonitorSession, setLastMonitorSession] = useState<MonitorSession | null>(null);

  return (
    <NeuroTrackContext.Provider
      value={{ lastAudioSession, setLastAudioSession, lastMonitorSession, setLastMonitorSession }}
    >
      {children}
    </NeuroTrackContext.Provider>
  );
}

export function useNeuroTrack() {
  const ctx = useContext(NeuroTrackContext);
  if (!ctx) {
    throw new Error('useNeuroTrack must be used inside NeuroTrackProvider');
  }
  return ctx;
}
