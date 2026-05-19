import clsx from 'clsx';
import type { ReactNode } from 'react';

type AlertProps = {
  tone?: 'info' | 'success' | 'warning' | 'error';
  children: ReactNode;
  className?: string;
};

function Alert({ tone = 'info', children, className }: AlertProps) {
  const styles = {
    info: 'bg-slate-800/60 border-slate-700 text-slate-100',
    success: 'bg-emerald-900/40 border-emerald-700 text-emerald-100',
    warning: 'bg-amber-900/40 border-amber-700 text-amber-100',
    error: 'bg-red-900/40 border-red-700 text-red-100',
  }[tone];

  return (
    <div className={clsx('rounded-xl border px-4 py-3 text-sm', styles, className)} role="alert">
      {children}
    </div>
  );
}

export default Alert;
