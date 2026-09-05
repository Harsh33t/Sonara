import React, { createContext, useContext, useEffect, useState, useCallback } from 'react';
import { HealthResponse, ToastItem } from '../types/sonara';
import { api } from '../lib/api';
import { CheckCircle2, AlertTriangle, XCircle, Info, X } from 'lucide-react';

export type ThemeMode = 'light' | 'dark';

interface AppContextType {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
  theme: ThemeMode;
  toggleTheme: () => void;
  setTheme: (mode: ThemeMode) => void;
  toasts: ToastItem[];
  showToast: (message: string, type?: 'info' | 'success' | 'warn' | 'error', duration?: number) => void;
  removeToast: (id: string) => void;
}

const AppContext = createContext<AppContextType | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Theme state: defaults to dark (OLED black), reads from localStorage
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    try {
      const saved = localStorage.getItem('sonara-theme') || localStorage.getItem('kavach-theme');
      if (saved === 'dark' || saved === 'light') return saved;
      return 'dark';
    } catch {
      return 'dark';
    }
  });

  const setTheme = useCallback((mode: ThemeMode) => {
    setThemeState(mode);
    try {
      localStorage.setItem('sonara-theme', mode);
      if (mode === 'dark') {
        document.documentElement.classList.add('dark');
      } else {
        document.documentElement.classList.remove('dark');
      }
    } catch {}
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme(theme === 'light' ? 'dark' : 'light');
  }, [theme, setTheme]);

  // Sync initial theme
  useEffect(() => {
    if (theme === 'dark') {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  }, [theme]);

  const refreshHealth = useCallback(async () => {
    try {
      setHealthLoading(true);
      const data = await api.getHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Server unreachable';
      setHealthError(msg);
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const interval = setInterval(refreshHealth, 30000);
    return () => clearInterval(interval);
  }, [refreshHealth]);

  const removeToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const showToast = useCallback((message: string, type: 'info' | 'success' | 'warn' | 'error' = 'info', duration: number = 3600) => {
    const id = typeof crypto !== 'undefined' && crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36);
    setToasts((prev) => [...prev, { id, message, type, duration }]);

    if (duration > 0) {
      setTimeout(() => {
        removeToast(id);
      }, duration);
    }
  }, [removeToast]);

  return (
    <AppContext.Provider
      value={{
        health,
        healthLoading,
        healthError,
        refreshHealth,
        theme,
        toggleTheme,
        setTheme,
        toasts,
        showToast,
        removeToast,
      }}
    >
      {children}
      {/* Toast viewport */}
      <aside
        aria-live="polite"
        aria-atomic="true"
        className="fixed bottom-6 right-6 z-50 flex flex-col gap-2 max-w-sm pointer-events-none"
      >
        {toasts.map((toast) => {
          const Icon = {
            info: Info,
            success: CheckCircle2,
            warn: AlertTriangle,
            error: XCircle,
          }[toast.type];

          const colorClasses = {
            info: 'border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-lg',
            success: 'border-[var(--badge-green-border)] bg-[var(--bg-surface)] text-[var(--signal-green)] shadow-lg',
            warn: 'border-[var(--badge-amber-border)] bg-[var(--bg-surface)] text-[var(--signal-amber)] shadow-lg',
            error: 'border-[var(--badge-coral-border)] bg-[var(--bg-surface)] text-[var(--signal-coral)] shadow-lg',
          }[toast.type];

          return (
            <div
              key={toast.id}
              role="status"
              className={`pointer-events-auto flex items-start gap-3 p-3.5 rounded-2xl border backdrop-blur-xl transition-all duration-200 animate-in fade-in slide-in-from-bottom-2 ${colorClasses}`}
            >
              <Icon className="w-4 h-4 flex-shrink-0 mt-0.5" aria-hidden="true" />
              <div className="text-sm font-normal text-[var(--text-primary)] leading-snug flex-1">
                {toast.message}
              </div>
              <button
                onClick={() => removeToast(toast.id)}
                className="text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors p-1 -mr-1 -mt-1 rounded-full hover:bg-white/10"
                aria-label="Dismiss notification"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}
      </aside>
    </AppContext.Provider>
  );
}

export function useApp(): AppContextType {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
}
