import React, { useState, useEffect } from 'react';
import { Outlet } from 'react-router-dom';
import { TopNav } from '../navigation/TopNav';
import { CommandPalette } from '../navigation/CommandPalette';
import { GhostFibers } from '../ui/GhostFibers';
import { useApp } from '../../app/providers';

export const AppShell: React.FC = () => {
  const { theme } = useApp();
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

      {/* GhostFibers WebGL Animated Spectrum Background (All Over Website) */}
      <div 
        className="fixed inset-0 pointer-events-none z-0 overflow-hidden" 
        aria-hidden="true"
      >
        <GhostFibers
          lineColor={theme === 'light' ? '#0066cc' : '#140E35'}
          glowColor={theme === 'light' ? '#087F91' : '#3437A0'}
          speed={0.2}
          scale={2}
          rotation={0}
          rotationSpeed={0.25}
          layers={4}
          waveAmplitude={0.015}
          waveFrequency={3}
          waveSpeed={0.15}
          layerSpeed={0.08}
          twist={0.1}
          twistFrequency={5}
          twistSpeed={1.2}
          lineFrequency={5}
          lineSpacing={2}
          lineSharpness={16}
          glowFalloff={10}
          glowIntensity={1.6}
          brightness={2}
          blueBoost={1.25}
          vignette={0.8}
          grain={0.05}
          dpr={1}
          lightMode={theme === 'light'}
        />
      </div>

      {/* Tactical Precision Ground Overlay (Palantir Grid) */}
      <div 
        className="fixed inset-0 pointer-events-none z-0 opacity-20 dark:opacity-30"
        style={{
          backgroundImage: 'radial-gradient(rgba(255, 255, 255, 0.05) 1px, transparent 1px)',
          backgroundSize: '24px 24px',
        }}
        aria-hidden="true" 
      />

      {/* Pinned Floating Navigation Bar */}
      <TopNav onOpenCommandPalette={() => setCommandPaletteOpen(true)} />

      {/* Global Command Palette Dialog */}
      <CommandPalette
        isOpen={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
      />

      {/* Main Content Canvas */}
      <main className="flex-1 w-full pt-20 pb-16 px-4 sm:px-6 lg:px-8 max-w-[1440px] mx-auto relative z-10">
        <Outlet />
      </main>

      {/* Minimal Apple-Style Footer */}
      <footer className="w-full border-t border-[var(--border-hairline)] py-8 px-4 sm:px-6 lg:px-8 text-xs text-[var(--text-muted)] select-none relative z-10 backdrop-blur-md bg-[var(--bg-surface)]/80">
        <div className="max-w-[1440px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-3 text-[13px] tracking-tight">
          <div className="font-medium text-[var(--text-secondary)]">
            <span>Sonara Voice Impersonation Defense</span>
          </div>
          <div>
            <span>In-memory acoustic scoring &middot; Zero raw audio retention</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
