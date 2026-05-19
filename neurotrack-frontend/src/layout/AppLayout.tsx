import { NavLink, Outlet } from 'react-router-dom';
import clsx from 'clsx';

const navItems = [
  { to: '/', label: 'Home' },
  { to: '/audio', label: 'Audio Screening' },
  { to: '/monitor', label: 'Live Monitor' },
  { to: '/dashboard', label: 'Dashboard & Reports' },
];

function AppLayout() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-background via-[#0c1427] to-background">
      <header className="sticky top-0 z-30 border-b border-slate-800/60 bg-background/80 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-primary via-accent to-primary text-sm font-black text-slate-950 shadow-card">
              NT
            </div>
            <div>
              <p className="text-lg font-semibold leading-none text-white">NeuroTrack</p>
              <p className="text-xs text-slate-400">Biomarkers & Attention</p>
            </div>
          </div>
          <nav className="flex items-center gap-1 sm:gap-2 text-sm">
            {navItems.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  clsx(
                    'rounded-lg px-3 py-2 text-slate-300 transition hover:bg-slate-800/70 hover:text-white',
                    isActive && 'bg-slate-800 text-white shadow-card',
                  )
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10">
        <Outlet />
      </main>
    </div>
  );
}

export default AppLayout;
