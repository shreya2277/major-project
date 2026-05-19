import type { ReactNode } from 'react';
import clsx from 'clsx';

type CardProps = {
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
};

function Card({ title, subtitle, actions, children, className }: CardProps) {
  return (
    <div className={clsx('rounded-2xl border border-slate-800/80 bg-panel/80 p-5 shadow-card', className)}>
      {(title || actions) && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            {title && <h3 className="text-lg font-semibold text-white">{title}</h3>}
            {subtitle && <p className="text-sm text-slate-400">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </div>
  );
}

export default Card;
