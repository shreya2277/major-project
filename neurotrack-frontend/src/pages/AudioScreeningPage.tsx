import { useState } from 'react';
import Button from '../components/common/Button';
import Card from '../components/common/Card';
import Modal from '../components/common/Modal';
import Alert from '../components/common/Alert';
import { uploadAudioForInference } from '../api/neurotrackApi';
import { useNeuroTrack } from '../context/NeuroTrackContext';
import type { AudioSession } from '../context/NeuroTrackContext';

function AudioScreeningPage() {
  const { lastAudioSession, setLastAudioSession } = useNeuroTrack();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<AudioSession | null>(lastAudioSession);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showModal, setShowModal] = useState(false);

  const handleFileSelect = (fileList: FileList | null) => {
    if (fileList?.[0]) {
      setSelectedFile(fileList[0]);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError('Please select an audio file first.');
      return;
    }
    try {
      setLoading(true);
      setError(null);
      const response = await uploadAudioForInference(selectedFile);
      setResult(response);
      setLastAudioSession(response);
    } catch (err) {
      console.error(err);
      setError('Upload failed. Please try again or connect the real API.');
    } finally {
      setLoading(false);
    }
  };

  const confidencePercent = result ? Math.round(result.confidence * 100) : null;

  return (
    <div className="space-y-8">
      <div>
        <p className="text-sm uppercase tracking-[0.2em] text-slate-400">Screening</p>
        <h1 className="text-3xl font-semibold text-white">Audio Screening</h1>
        <p className="mt-2 max-w-2xl text-slate-300">
          Upload a short speech sample to run ASD / depression inference. You will get a quick classification along with
          a few feature snapshots.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Upload audio"
          subtitle="Drag & drop a file or browse from your computer. WAV / MP3 preferred."
          className="h-full"
        >
          <div
            className="flex min-h-[220px] cursor-pointer flex-col items-center justify-center gap-4 rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/50 px-6 text-center transition hover:border-primary/80"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFileSelect(e.dataTransfer.files);
            }}
            onClick={() => document.getElementById('audio-input')?.click()}
          >
            <div className="grid h-12 w-12 place-items-center rounded-full bg-primary/20 text-primary">🎙️</div>
            <div>
              <p className="text-lg font-semibold text-white">Drag &amp; drop audio here</p>
              <p className="text-sm text-slate-400">or click to browse files</p>
            </div>
            {selectedFile ? (
              <p className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-200">
                Selected: {selectedFile.name}
              </p>
            ) : (
              <p className="text-xs text-slate-500">No file selected</p>
            )}
            <input
              id="audio-input"
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => handleFileSelect(e.target.files)}
            />
            <Button onClick={handleUpload} loading={loading} className="mt-2">
              Upload &amp; Analyze
            </Button>
            <p className="text-xs text-slate-500">Mock inference ~1-2 seconds. Replace with FastAPI later.</p>
          </div>
          {error && <Alert tone="error" className="mt-4">{error}</Alert>}
        </Card>

        <Card title="Result" subtitle="ASD / depression inference output and features" className="h-full">
          {!result && (
            <div className="flex h-full min-h-[220px] flex-col items-start justify-center gap-2 text-slate-400">
              <p className="text-base">No analysis yet.</p>
              <p className="text-sm">Upload an audio file to get started.</p>
            </div>
          )}

          {result && (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <div className="h-12 w-12 rounded-xl bg-primary/20 text-3xl text-primary">✔</div>
                <div>
                  <p className="text-sm uppercase tracking-wide text-slate-400">Prediction</p>
                  <p className="text-2xl font-semibold text-white">{result.predictionLabel}</p>
                  <p className="text-sm text-slate-400">Confidence: {confidencePercent}%</p>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-3">
                <FeaturePill label="MFCC variance" value={result.mfccVariance ? result.mfccVariance.toFixed(2) : '--'} />
                <FeaturePill label="Tempo" value={result.tempo ? `${result.tempo} BPM` : '--'} />
                <FeaturePill label="Beats per min" value={result.beatsPerMin ? `${result.beatsPerMin}` : '--'} />
              </div>

              <div className="flex flex-wrap items-center gap-3 text-sm text-slate-400">
                <span className="rounded-full bg-slate-800 px-3 py-1">Timestamp: {new Date(result.timestamp).toLocaleString()}</span>
                <Button variant="secondary" onClick={() => setShowModal(true)}>
                  View details
                </Button>
              </div>
            </div>
          )}
        </Card>
      </div>

      <Modal title="Audio session details" open={showModal} onClose={() => setShowModal(false)}>
        {result ? (
          <pre className="whitespace-pre-wrap text-slate-100">
            {JSON.stringify(result.raw ?? result, null, 2)}
          </pre>
        ) : (
          <p className="text-slate-300">No analysis yet.</p>
        )}
      </Modal>
    </div>
  );
}

type FeaturePillProps = {
  label: string;
  value: string;
};

function FeaturePill({ label, value }: FeaturePillProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3">
      <p className="text-xs uppercase tracking-wide text-slate-400">{label}</p>
      <p className="text-lg font-semibold text-white">{value}</p>
    </div>
  );
}

export default AudioScreeningPage;
