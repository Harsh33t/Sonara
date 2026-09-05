import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import { Menu, X, Command } from 'lucide-react';
import { useApp } from '../../app/providers';
import { GlassButton } from '../buttons/GlassButton';
import { AnimatedThemeToggler } from '../ui/animated-theme-toggler';
import logoImage from '../../assets/logo.png';
import { motion, useScroll, useMotionValueEvent } from 'motion/react';

export interface TopNavProps {
  onOpenCommandPalette?: () => void;
}

export const TopNav: React.FC<TopNavProps> = ({ onOpenCommandPalette }) => {
  const { theme, setTheme } = useApp();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [isScrolled, setIsScrolled] = useState(false);

  const { scrollY } = useScroll();

  useMotionValueEvent(scrollY, 'change', (latest) => {
    const scrolled = latest > 50;
    setIsScrolled((prev) => (prev !== scrolled ? scrolled : prev));
  });

  const navLinks = [
    { to: '/', label: 'Home' },
    { to: '/live', label: 'Live' },
    { to: '/call', label: 'Call Defense' },
    { to: '/ops', label: 'Operator' },
    { to: '/evidence', label: 'Evidence' },
    { to: '/history', label: 'History' },
    { to: '/settings', label: 'Settings' },
  ];

  return (
    <div className="fixed top-0 left-0 right-0 z-50 flex justify-center pointer-events-none select-none px-4 pt-3">
      <motion.header
        animate={{
          width: isScrolled ? '92%' : '100%',
          maxWidth: isScrolled ? '980px' : '1180px',
          borderRadius: '20px',
          boxShadow: isScrolled
            ? '0 10px 30px rgba(0, 0, 0, 0.16), 0 1px 2px rgba(0, 0, 0, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.35)'
            : '0 2px 10px rgba(0, 0, 0, 0.04)',
          y: isScrolled ? 6 : 0,
        }}
        transition={{
          type: 'spring',
          stiffness: 220,
          damping: 40,
        }}
        className="pointer-events-auto frosted-nav h-14 px-4 sm:px-6 flex items-center justify-between border border-[var(--border-hairline)]"
      >
        {/* Brand Identity */}
        <div className="flex items-center gap-3 shrink-0">
          <NavLink to="/" className="flex items-center gap-2.5 group">
            <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-xl overflow-hidden flex items-center justify-center group-hover:scale-105 transition-transform flex-shrink-0 drop-shadow-sm">
              <img
                src={logoImage}
                alt="Sonara"
                className="w-full h-full object-contain"
              />
            </div>
            <span className="font-display font-semibold text-[17px] tracking-tight text-[var(--text-primary)]">
              Sonara
            </span>
          </NavLink>
        </div>

        {/* Center Navigation Tabs */}
        <nav className="hidden md:flex items-center gap-0.5 sm:gap-1 p-1 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] shrink-0 flex-nowrap" aria-label="Main Navigation">
          {navLinks.map((link) => (
            <NavLink
              key={link.to}
              to={link.to}
              className={({ isActive }) =>
                `px-2.5 sm:px-3 py-1 rounded-lg text-[13px] font-medium transition-all duration-150 whitespace-nowrap ${
                  isActive
                    ? 'bg-[var(--bg-surface-elevated)] text-[var(--text-primary)] border border-[var(--border-hairline)] shadow-[0_1px_3px_rgba(0,0,0,0.12),inset_0_1px_0_rgba(255,255,255,0.1)]'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--border-subtle)] border border-transparent'
                }`
              }
            >
              {link.label}
            </NavLink>
          ))}
        </nav>

        {/* Right Utility Controls */}
        <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
          {/* Command Palette Entrypoint Button */}
          {onOpenCommandPalette && (
            <button
              onClick={onOpenCommandPalette}
              title="Open Command Palette (Cmd + K / Ctrl + K)"
              className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium glass-btn-secondary text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer select-none transition-all border border-[var(--border-hairline)] active:scale-[0.97]"
            >
              <Command className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
              <span className="font-mono text-[11px] text-[var(--text-secondary)]">⌘K</span>
            </button>
          )}

          {/* Animated View Transition Theme Toggle Button */}
          <AnimatedThemeToggler
            theme={theme}
            onThemeChange={(newTheme) => setTheme(newTheme)}
            variant="circle"
            duration={450}
            className="glass-btn-secondary w-8 h-8 rounded-full flex items-center justify-center cursor-pointer transition-all border border-[var(--border-hairline)] active:scale-[0.97]"
          />

          {/* Mobile Hamburger Toggle */}
          <div className="md:hidden">
            <GlassButton
              variant="icon"
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              aria-label={mobileMenuOpen ? 'Close navigation' : 'Open navigation'}
              icon={mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            />
          </div>
        </div>
      </motion.header>

      {/* Mobile Menu Dropdown */}
      {mobileMenuOpen && (
        <div className="md:hidden fixed top-20 left-4 right-4 z-50 border border-[var(--border-divider)] bg-[var(--bg-surface)] rounded-2xl p-4 space-y-2 shadow-2xl animate-in fade-in slide-in-from-top-2 pointer-events-auto">
          {navLinks.map((link) => (
            <NavLink
              key={link.to}
              to={link.to}
              onClick={() => setMobileMenuOpen(false)}
              className={({ isActive }) =>
                `block px-4 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                  isActive
                    ? 'glass-btn-secondary text-[var(--text-primary)] font-medium'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--border-subtle)]'
                }`
              }
            >
              {link.label}
            </NavLink>
          ))}
          {onOpenCommandPalette && (
            <button
              onClick={() => {
                setMobileMenuOpen(false);
                onOpenCommandPalette();
              }}
              className="w-full flex items-center justify-between px-4 py-2.5 rounded-xl text-sm font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--border-subtle)] transition-colors"
            >
              <div className="flex items-center gap-2">
                <Command className="w-4 h-4 text-[var(--accent-blue)]" />
                <span>Command Hub</span>
              </div>
              <span className="font-mono text-xs text-[var(--text-muted)]">⌘K</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
};
