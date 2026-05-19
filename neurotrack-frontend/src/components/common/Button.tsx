import clsx from 'clsx';
import type { ButtonHTMLAttributes, ReactNode } from 'react';

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  loading?: boolean;
  icon?: ReactNode;
};

function Button({ children, className, variant = 'primary', loading, icon, disabled, ...rest }: ButtonProps) {
  const base =
    'inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:cursor-not-allowed';

  const styles = {
    primary: 'bg-gradient-to-r from-primary to-accent text-slate-950 shadow-card hover:brightness-110',
    secondary:
      'border border-slate-700 bg-slate-900 text-white hover:border-slate-500 hover:text-white shadow-inner',
    ghost: 'text-slate-200 hover:bg-slate-800/80 border border-transparent',
    danger: 'bg-danger text-white hover:bg-danger/90',
  }[variant];

  return (
    <button
      className={clsx(base, styles, className)}
      disabled={disabled || loading}
      type={rest.type ?? 'button'}
      {...rest}
    >
      {loading && <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />}
      {icon}
      <span>{children}</span>
    </button>
  );
}

export default Button;
