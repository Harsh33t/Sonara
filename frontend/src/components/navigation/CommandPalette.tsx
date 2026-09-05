import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { useApp } from '../../app/providers';
import { api } from '../../lib/api';
import {
  Search,
  Mic,
  MicOff,
  UploadCloud,
  ShieldCheck,
  History,
  Settings,
  Sun,
  Moon,
  Terminal,
  FileText,
  X,
  Command,
  Headphones,
  Activity,
  Smartphone,
  PhoneCall,
  Printer,
  Download,
} from 'lucide-react';

export interface CommandPaletteProps {
  isOpen: boolean;
  onClose: () => void;
  onStartLive?: () => void;
  onStopLive?: () => void;
  isLiveActive?: boolean;
  onOpenUpload?: () => void;
  onOpenChallenge?: () => void;
  onOpenOOB?: () => void;
  onOpenDossier?: () => void;
}

export interface CommandItem {
  id: string;
  title: string;
  category: 'Actions' | 'Navigation' | 'System';
  shortcut?: string;
  icon: React.ReactNode;
  perform: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  isOpen,
  onClose,
  onStartLive,
  onStopLive,
  isLiveActive = false,
  onOpenUpload,
  onOpenChallenge,
  onOpenOOB,
  onOpenDossier,
}) => {
  const navigate = useNavigate();
  const { theme, setTheme, showToast } = useApp();
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  // Focus input on open
  useEffect(() => {
    if (isOpen) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  }, [isOpen]);

  const items: CommandItem[] = useMemo(() => {
    const list: CommandItem[] = [
      {
        id: 'toggle-live',
        title: isLiveActive ? 'Stop Live Audio Stream' : 'Start Live Voice Protection',
        category: 'Actions',
        shortcut: 'Space',
        icon: isLiveActive ? <MicOff className="w-4 h-4 text-[var(--signal-coral)]" /> : <Mic className="w-4 h-4 text-[var(--signal-green)]" />,
        perform: () => {
          if (isLiveActive) {
            onStopLive?.();
          } else {
            navigate('/live');
            onStartLive?.();
          }
          onClose();
        },
      },
      {
        id: 'dispatch-oob',
        title: 'Dispatch Out-of-Band (OOB) Verification (SMS OTP / WhatsApp)',
        category: 'Actions',
        shortcut: 'B',
        icon: <Smartphone className="w-4 h-4 text-emerald-400" />,
        perform: () => {
          onClose();
          onOpenOOB?.();
        },
      },
      {
        id: 'export-dossier',
        title: 'Export 1930 / NCRP Cybercrime Complaint Dossier (Section 65B)',
        category: 'Actions',
        shortcut: 'D',
        icon: <FileText className="w-4 h-4 text-indigo-400" />,
        perform: () => {
          onClose();
          onOpenDossier?.();
        },
      },
      {
        id: 'upload-audio',
        title: 'Analyze Audio Recording File',
        category: 'Actions',
        shortcut: 'U',
        icon: <UploadCloud className="w-4 h-4 text-[var(--accent-blue)]" />,
        perform: () => {
          navigate('/live');
          onOpenUpload?.();
          onClose();
        },
      },
      {
        id: 'request-challenge',
        title: 'Request Active Challenge-Response Verification',
        category: 'Actions',
        shortcut: 'C',
        icon: <ShieldCheck className="w-4 h-4 text-[var(--accent-blue)]" />,
        perform: () => {
          navigate('/live');
          onOpenChallenge?.();
          onClose();
        },
      },
      {
        id: 'nav-live',
        title: 'Go to Live Protection Workspace',
        category: 'Navigation',
        shortcut: '1',
        icon: <Mic className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          navigate('/live');
          onClose();
        },
      },
      {
        id: 'nav-ops',
        title: 'Go to Operator Console & Audit Queue',
        category: 'Navigation',
        shortcut: 'O',
        icon: <Headphones className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          navigate('/ops');
          onClose();
        },
      },
      {
        id: 'nav-call',
        title: 'Go to Phone Call Defense (Two-Device Join)',
        category: 'Navigation',
        shortcut: 'P',
        icon: <PhoneCall className="w-4 h-4 text-cyan-400" />,
        perform: () => {
          navigate('/call');
          onClose();
        },
      },
      {
        id: 'nav-evidence',
        title: 'Go to Presentation & Telephony Evidence Console',
        category: 'Navigation',
        shortcut: 'E',
        icon: <Activity className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          navigate('/evidence');
          onClose();
        },
      },
      {
        id: 'nav-history',
        title: 'Go to Call History & Audit',
        category: 'Navigation',
        shortcut: '2',
        icon: <History className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          navigate('/history');
          onClose();
        },
      },
      {
        id: 'nav-latest-report',
        title: 'Open Latest Evidence Report',
        category: 'Navigation',
        shortcut: 'L',
        icon: <FileText className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: async () => {
          try {
            const res = await api.getCalls(1);
            if (res.calls && res.calls.length > 0) {
              navigate(`/report/${res.calls[0].id}`);
            } else {
              showToast('No call records found in audit ledger', 'info');
              navigate('/history');
            }
          } catch {
            navigate('/history');
          }
          onClose();
        },
      },
      {
        id: 'nav-settings',
        title: 'Go to Settings & Architecture',
        category: 'Navigation',
        shortcut: '3',
        icon: <Settings className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          navigate('/settings');
          onClose();
        },
      },
      {
        id: 'print-certificate',
        title: 'Print Section 65B Cybercrime Evidence Certificate',
        category: 'System',
        icon: <Printer className="w-4 h-4 text-[var(--accent-blue)]" />,
        perform: () => {
          onClose();
          onOpenDossier?.();
        },
      },
      {
        id: 'download-attestation',
        title: 'Download Section 65B Audit Attestation JSON',
        category: 'System',
        icon: <Download className="w-4 h-4 text-[var(--accent-blue)]" />,
        perform: async () => {
          try {
            const res = await api.getCalls(1);
            if (res.calls && res.calls.length > 0) {
              const callId = res.calls[0].id;
              window.open(`/call/${callId}/dossier`, '_blank');
              showToast('Downloading Section 65B JSON Dossier...', 'success');
            } else {
              showToast('No call records available in audit ledger', 'info');
            }
          } catch {
            showToast('Failed to download attestation', 'error');
          }
          onClose();
        },
      },
      {
        id: 'toggle-theme',
        title: `Switch to ${theme === 'light' ? 'Dark' : 'Light'} Mode`,
        category: 'System',
        shortcut: 'T',
        icon: theme === 'light' ? <Moon className="w-4 h-4 text-[var(--text-muted)]" /> : <Sun className="w-4 h-4 text-[var(--text-muted)]" />,
        perform: () => {
          setTheme(theme === 'light' ? 'dark' : 'light');
          onClose();
        },
      },
      {
        id: 'copy-tensorboard',
        title: 'Copy TensorBoard Telemetry Command',
        category: 'System',
        icon: <Terminal className="w-4 h-4 text-[var(--accent-blue)]" />,
        perform: () => {
          navigator.clipboard.writeText('uv run tensorboard --logdir models_store/');
          showToast('TensorBoard command copied to clipboard', 'info');
          onClose();
        },
      },
    ];

    return list;
  }, [
    isLiveActive,
    onStartLive,
    onStopLive,
    onOpenUpload,
    onOpenChallenge,
    onOpenOOB,
    onOpenDossier,
    navigate,
    onClose,
    theme,
    setTheme,
    showToast,
  ]);

  const filteredItems = useMemo(() => {
    if (!query.trim()) return items;
    const q = query.toLowerCase();
    return items.filter(
      (item) => item.title.toLowerCase().includes(q) || item.category.toLowerCase().includes(q)
    );
  }, [items, query]);

  // Keyboard navigation
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSelectedIndex((prev) => (prev + 1) % Math.max(1, filteredItems.length));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSelectedIndex((prev) => (prev - 1 + filteredItems.length) % Math.max(1, filteredItems.length));
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (filteredItems[selectedIndex]) {
          filteredItems[selectedIndex].perform();
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, filteredItems, selectedIndex, onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-[100] flex items-start justify-center pt-20 sm:pt-28 px-4 select-none animate-in fade-in duration-150">
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-black/60 dark:bg-black/75 backdrop-blur-md transition-opacity duration-200"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Command Box Container */}
      <div className="relative z-10 w-full max-w-xl card-apple-elevated p-0 overflow-hidden shadow-2xl border border-white/10 bg-[#0c1017]/95 backdrop-blur-3xl rounded-3xl animate-in fade-in zoom-in-95 duration-150">
        {/* Search Header */}
        <div className="flex items-center gap-3 px-5 py-4 border-b border-white/[0.08] bg-white/[0.02]">
          <Search className="w-5 h-5 text-[var(--accent-blue)] flex-shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="Type a command, search actions, or jump to..."
            className="w-full bg-transparent text-[15px] font-medium text-white placeholder:text-[var(--text-muted)] focus:outline-none"
          />
          <button
            onClick={onClose}
            className="p-1 rounded-full text-[var(--text-muted)] hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
            aria-label="Close command palette"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Command List */}
        <div className="max-h-84 overflow-y-auto p-2 space-y-1">
          {filteredItems.length === 0 ? (
            <div className="py-8 text-center text-xs text-[var(--text-muted)]">
              No matching commands found.
            </div>
          ) : (
            filteredItems.map((item, idx) => {
              const isSelected = selectedIndex === idx;
              return (
                <div
                  key={item.id}
                  onClick={() => item.perform()}
                  onMouseEnter={() => setSelectedIndex(idx)}
                  className={`flex items-center justify-between px-3.5 py-2.5 rounded-2xl cursor-pointer transition-all duration-100 ${
                    isSelected
                      ? 'bg-[var(--accent-blue)] text-white shadow-sm'
                      : 'text-[var(--text-primary)] hover:bg-white/[0.04]'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className={isSelected ? 'text-white' : ''}>{item.icon}</span>
                    <span className="text-[13px] font-medium truncate">{item.title}</span>
                  </div>

                  <div className="flex items-center gap-2 flex-shrink-0">
                    <span
                      className={`text-[10px] uppercase font-mono px-2 py-0.5 rounded-md ${
                        isSelected
                          ? 'bg-white/20 text-white'
                          : 'bg-white/5 text-[var(--text-muted)] border border-white/5'
                      }`}
                    >
                      {item.category}
                    </span>
                    {item.shortcut && (
                      <kbd
                        className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                          isSelected
                            ? 'border-white/30 text-white bg-white/10'
                            : 'border-white/10 text-[var(--text-muted)] bg-black/40'
                        }`}
                      >
                        {item.shortcut}
                      </kbd>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Footer Shortcut Hints */}
        <div className="px-5 py-2.5 bg-black/40 border-t border-white/[0.08] flex items-center justify-between text-[11px] text-[var(--text-muted)] font-mono">
          <div className="flex items-center gap-3">
            <span>&uarr;&darr; Navigate</span>
            <span>&crarr; Select</span>
            <span>Esc Close</span>
          </div>
          <div className="flex items-center gap-1.5 text-slate-400">
            <Command className="w-3 h-3" />
            <span>Sonara Command Hub</span>
          </div>
        </div>
      </div>
    </div>
  );
};
