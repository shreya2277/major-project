import type { ReactNode } from 'react';
import Card from './Card';

type StatCardProps = {
  label: string;
  value: string;
  hint?: string;
  icon?: ReactNode;
};

function StatCard({ label, value, hint, icon }: StatCardProps) {
  return (
    <Card>
      <div className="flex items-center gap-3">
        {icon && <div className="text-primary">{icon}</div>}
        <div className="space-y-1">
          <p className="text-xs uppercase tracking-wide text-slate-400">{label}</p>
          <p className="text-2xl font-semibold text-white">{value}</p>
          {hint && <p className="text-sm text-slate-400">{hint}</p>}
        </div>
      </div>
    </Card>
  );
}

export default StatCard;
