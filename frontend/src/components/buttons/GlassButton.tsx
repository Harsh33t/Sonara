import React, { useRef, useCallback } from 'react';

export type ButtonVariant =
  | 'primary'
  | 'secondary'
  | 'utility'
  | 'danger'
  | 'ghost'
  | 'icon'
  | 'filter';

export interface GlassButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: 'sm' | 'md' | 'lg';
  rounded?: 'default' | 'md' | 'lg' | 'xl' | 'full';
  loading?: boolean;
  icon?: React.ReactNode;
  active?: boolean;
}

export const GlassButton: React.FC<GlassButtonProps> = ({
  children,
  variant = 'primary',
  size = 'md',
  rounded = 'full',
  loading = false,
  icon,
  active = false,
  className = '',
  disabled,
  onPointerMove,
  ...props
}) => {
  const buttonRef = useRef<HTMLButtonElement>(null);

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLButtonElement>) => {
      const btn = buttonRef.current;
      if (btn) {
        const rect = btn.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        btn.style.setProperty('--pointer-x', `${x.toFixed(1)}px`);
        btn.style.setProperty('--pointer-y', `${y.toFixed(1)}px`);
      }
      onPointerMove?.(e);
    },
    [onPointerMove]
  );

  // Size styles tailored for Apple capsule pill proportions
  const sizeClasses = {
    sm: 'px-4 py-1.5 text-xs gap-1.5 min-h-[32px]',
    md: 'px-5 py-2.5 text-[13.5px] gap-2 min-h-[40px]',
    lg: 'px-7 py-3 text-[15px] gap-2.5 min-h-[46px]',
  }[size];

  // Proportions / Rounded corners: Universal Apple Hero Capsule Pill Standard
  const radiusClasses =
    variant === 'icon'
      ? 'rounded-full w-9 h-9 p-0 flex items-center justify-center min-h-[36px]'
      : 'rounded-full';

  // Variant material treatments
  const variantClasses = {
    primary:
      'specular-btn glass-btn-primary font-medium tracking-tight focus-visible:ring-2 focus-visible:ring-[var(--accent-blue)] focus-visible:ring-offset-2',
    secondary:
      'specular-btn glass-btn-secondary font-medium tracking-tight focus-visible:ring-2 focus-visible:ring-[var(--accent-blue)] focus-visible:ring-offset-2',
    utility:
      'specular-btn glass-btn-utility font-medium tracking-tight focus-visible:ring-2 focus-visible:ring-[var(--accent-blue)] focus-visible:ring-offset-1',
    danger:
      'specular-btn glass-btn-danger font-medium tracking-tight focus-visible:ring-2 focus-visible:ring-[var(--signal-coral)] focus-visible:ring-offset-2',
    ghost:
      'glass-btn-ghost font-medium tracking-tight focus-visible:ring-2 focus-visible:ring-[var(--accent-blue)] focus-visible:ring-offset-1',
    icon:
      'specular-btn glass-btn-secondary focus-visible:ring-2 focus-visible:ring-[var(--accent-blue)] focus-visible:ring-offset-1',
    filter: active
      ? 'glass-btn-filter-active px-4 py-1.5 rounded-full text-xs font-medium'
      : 'glass-btn-filter-inactive px-4 py-1.5 rounded-full text-xs font-medium',
  }[variant];

  return (
    <button
      ref={buttonRef}
      onPointerMove={handlePointerMove}
      className={`relative overflow-hidden inline-flex items-center justify-center select-none cursor-pointer disabled:opacity-40 disabled:pointer-events-none disabled:cursor-not-allowed outline-none transition-all duration-200 rounded-full ${
        variant !== 'icon' && variant !== 'filter' ? sizeClasses : ''
      } ${variantClasses} ${radiusClasses} ${className}`}
      disabled={disabled || loading}
      {...props}
    >
      {/* Dynamic Specular Sheen Layer */}
      <span
        className="specular-sheen absolute inset-0 pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-300"
        aria-hidden="true"
      />

      {/* Top Specular Capsule Highlight Sheen (Apple Hero style) */}
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-1/2 bg-gradient-to-b from-white/20 to-transparent rounded-t-full"
        aria-hidden="true"
      />

      {loading ? (
        <svg
          className="animate-spin -ml-0.5 mr-2 h-4 w-4 text-current flex-shrink-0 relative z-10"
          xmlns="http://www.w3.org/2000/svg"
          fill="none"
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
          <path
            className="opacity-75"
            fill="currentColor"
            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
          ></path>
        </svg>
      ) : icon ? (
        <span className="flex-shrink-0 flex items-center justify-center relative z-10" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      {children && <span className="truncate relative z-10">{children}</span>}
    </button>
  );
};

export const Button = GlassButton;
