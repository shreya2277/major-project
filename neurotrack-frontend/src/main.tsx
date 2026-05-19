import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';
import { NeuroTrackProvider } from './context/NeuroTrackContext';

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(
  <React.StrictMode>
    <NeuroTrackProvider>
      <App />
    </NeuroTrackProvider>
  </React.StrictMode>,
);
