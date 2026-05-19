import { createBrowserRouter } from 'react-router-dom';
import AppLayout from './layout/AppLayout';
import HomePage from './pages/HomePage';
import AudioScreeningPage from './pages/AudioScreeningPage';
import LiveMonitorPage from './pages/LiveMonitorPage';
import DashboardPage from './pages/DashboardPage';

const router = createBrowserRouter([
  {
    element: <AppLayout />,
    children: [
      { path: '/', element: <HomePage /> },
      { path: '/audio', element: <AudioScreeningPage /> },
      { path: '/monitor', element: <LiveMonitorPage /> },
      { path: '/dashboard', element: <DashboardPage /> },
    ],
  },
]);

export default router;
