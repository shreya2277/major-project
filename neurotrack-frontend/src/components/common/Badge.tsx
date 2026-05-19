import clsx from 'clsx';
import type { ReactNode } from 'react';

type BadgeProps = {
  children: ReactNode;
  variant?: 'success' | 'warning' | 'danger' | 'info';
};

function Badge({ children, variant = 'info' }: BadgeProps) {
  const styles = {
    success: 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30',
    warning: 'bg-amber-500/15 text-amber-200 border border-amber-500/30',
    danger: 'bg-red-500/15 text-red-200 border border-red-500/30',
    info: 'bg-slate-700/40 text-slate-200 border border-slate-600/70',
  }[variant];

  return <span className={clsx('rounded-full px-3 py-1 text-xs font-semibold', styles)}>{children}</span>;
}

export default Badge;
