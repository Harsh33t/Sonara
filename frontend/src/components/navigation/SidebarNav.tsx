import React from 'react';
import { NavLink } from 'react-router-dom';
import { Shield, PhoneCall, History, Settings, Lock } from 'lucide-react';
import { useApp } from '../../app/providers';

interface SidebarNavProps {
  onNavClick?: () => void;
}

export const SidebarNav: React.FC<SidebarNavProps> = ({ onNavClick }) => {
  const { health } = useApp();
  const isReady = health?.status === 'ready';

  const navItems = [
    {
      to: '/live',
      label: 'Live Protection',
      description: 'Active call analysis & stream',
      icon: Shield,
    },
    {
      to: '/call',
      label: 'Live Call Defense',
      description: 'WebRTC call & QR pairing',
      icon: PhoneCall,
    },
    {
      to: '/history',
      label: 'Call History',
      description: 'Recent calls & band logs',
      icon: History,
    },
    {
      to: '/settings',
      label: 'Settings & Privacy',
      description: 'Trust center & model state',
      icon: Settings,
    },
  ];

  return (
    <div className="flex flex-col h-full bg-surface border-r border-divider select-none">
      {/* Brand header */}
      <div className="p-6 border-b border-divider flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-action-blue/15 border border-action-blue/30 flex items-center justify-center text-action-blue shadow-[0_0_12px_rgba(41,151,255,0.2)]">
            <Shield className="w-5 h-5" />
          </div>
          <div>
            <div className="font-display font-semibold text-base tracking-tight text-text-primary flex items-center gap-2">
              <span>Kavach</span>
              <span
                className={`w-2 h-2 rounded-full ${
                  isReady ? 'bg-success-green shadow-[0_0_8px_rgba(107,196,141,0.6)]' : 'bg-coral-urgent'
                }`}
                title={isReady ? 'Engine connected' : 'Engine offline'}
                aria-hidden="true"
              />
            </div>
            <div className="text-[11px] font-mono text-text-muted">Voice Defense Ops</div>
          </div>
        </div>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 px-3 py-6 space-y-1.5 overflow-y-auto" aria-label="Primary navigation">
        {navItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            onClick={onNavClick}
            className={({ isActive }) =>
              `group flex items-center gap-3.5 px-3.5 py-3 rounded-xl transition-all duration-150 ${
                isActive
                  ? 'bg-white/[0.08] text-text-primary border border-white/[0.12] shadow-[inset_0_1px_0_rgba(255,255,255,0.1)]'
                  : 'text-text-secondary hover:text-text-primary hover:bg-white/[0.04] border border-transparent'
              }`
            }
          >
            {({ isActive }) => (
              <>
                <item.icon
                  className={`w-5 h-5 transition-colors ${
                    isActive ? 'text-action-blue' : 'text-text-muted group-hover:text-text-secondary'
                  }`}
                  aria-hidden="true"
                />
                <div className="flex-1 min-w-0">
                  <div className="text-sm font-medium tracking-tight truncate">{item.label}</div>
                  <div className="text-[11px] text-text-muted truncate font-normal">{item.description}</div>
                </div>
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Privacy guarantee pill */}
      <div className="p-4 border-t border-divider">
        <div className="bg-surface-subtle/70 rounded-xl p-3 border border-divider-subtle text-xs text-text-muted space-y-1">
          <div className="flex items-center gap-1.5 text-text-secondary font-medium">
            <Lock className="w-3.5 h-3.5 text-action-blue" aria-hidden="true" />
            <span>Zero-Retention Policy</span>
          </div>
          <p className="text-[11px] leading-relaxed text-text-muted">
            Raw speech is processed in-memory and discarded. Features and scores only.
          </p>
        </div>
      </div>
    </div>
  );
};
