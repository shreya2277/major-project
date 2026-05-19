import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        background: '#0b1220',
        surface: '#0f172a',
        panel: '#111827',
        primary: '#38bdf8',
        accent: '#a855f7',
        success: '#22c55e',
        warning: '#f59e0b',
        danger: '#ef4444',
        muted: '#94a3b8',
      },
      boxShadow: {
        card: '0 20px 70px -35px rgba(0,0,0,0.65)',
      },
      fontFamily: {
        sans: ['"Inter"', '"SF Pro Display"', 'system-ui', '-apple-system', 'sans-serif'],
      },
    },
  },
  plugins: [],
};

export default config;
