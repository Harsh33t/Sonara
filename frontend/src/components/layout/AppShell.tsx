import React, { useState, useEffect } from 'react';
import { Outlet } from 'react-router-dom';
import { TopNav } from '../navigation/TopNav';
import { Prism } from '../ui/Prism';
import { CommandPalette } from '../navigation/CommandPalette';
import { useApp } from '../../app/providers';

export const AppShell: React.FC = () => {
  const { theme } = useApp();
  const isLight = theme === 'light';
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);

  // Global Cmd+K / Ctrl+K keyboard shortcut listener
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((prev) => !prev);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)] flex flex-col antialiased relative overflow-x-hidden selection:bg-[var(--accent-blue)] selection:text-white">
      {/* ─── Exact React Bits Prism Background Atmosphere (Both Modes) ─── */}
      <div className="fixed inset-0 w-full h-full pointer-events-none z-0 overflow-hidden">
        <Prism
          animationType="rotate"
          timeScale={0.5}
          height={3.5}
          baseWidth={5.5}
          scale={3.6}
          hueShift={0}
          colorFrequency={1}
          noise={0.025}
          glow={0.72}
          lightMode={isLight}
          transparent={true}
        />
      </div>

      {/* Pinned Floating Navigation Bar */}
      <TopNav onOpenCommandPalette={() => setCommandPaletteOpen(true)} />

      {/* Global Command Palette Dialog */}
      <CommandPalette
        isOpen={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
      />

      {/* Main Content Canvas */}
      <main className="flex-1 w-full pt-20 pb-16 px-4 sm:px-6 lg:px-8 max-w-6xl mx-auto relative z-10">
        <Outlet />
      </main>

      {/* Minimal Apple-Style Footer */}
      <footer className="w-full border-t border-[var(--border-hairline)] py-8 px-4 sm:px-6 lg:px-8 text-xs text-[var(--text-muted)] select-none relative z-10 backdrop-blur-md bg-[var(--bg-surface)]/80">
        <div className="max-w-6xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-3 text-[13px] tracking-tight">
          <div className="font-medium text-[var(--text-secondary)]">
            <span>Kavach Voice Impersonation Defense</span>
          </div>
          <div>
            <span>In-memory acoustic scoring &middot; Zero raw audio retention</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
