import React, { useRef, useState, useCallback } from 'react';

export interface BorderGlowProps {
  children: React.ReactNode;
  className?: string;
  borderRadius?: number;
  glowRadius?: number;
  glowIntensity?: number;
  colors?: string[];
  interactive?: boolean;
  style?: React.CSSProperties;
  [key: string]: any;
}

/**
 * Apple & Palantir Precision 3D Glass Chassis
 * Monolithic smoked obsidian glass with multi-stop backdrop refraction,
 * directional top-light specular highlight, and dynamic pointer illumination.
 */
export const BorderGlow: React.FC<BorderGlowProps> = ({
  children,
  className = '',
  borderRadius = 20,
  interactive = true,
  style = {},
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [specular, setSpecular] = useState<{ x: number; y: number; active: boolean }>({
    x: 0,
    y: 0,
    active: false,
  });

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!interactive || !containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      setSpecular({
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        active: true,
      });
    },
    [interactive]
  );

  const handlePointerLeave = useCallback(() => {
    setSpecular((prev) => ({ ...prev, active: false }));
  }, []);

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      className={`glass-chassis-3d relative group overflow-hidden transition-all duration-300 ${className}`}
      style={{
        borderRadius: `${borderRadius}px`,
        ...style,
      }}
    >
      {/* 3D Specular Cursor Illumination (Subtle cold-white reflection) */}
      <div
        className="pointer-events-none absolute inset-0 rounded-[inherit] transition-opacity duration-300 z-10"
        style={{
          opacity: specular.active ? 1 : 0,
          background: `radial-gradient(420px circle at ${specular.x}px ${specular.y}px, rgba(255, 255, 255, 0.07), transparent 70%)`,
        }}
        aria-hidden="true"
      />

      {/* Optical Top-Edge Specular Bevel (Apple Glass Refraction Bevel) */}
      <div
        className="pointer-events-none absolute inset-0 rounded-[inherit] z-10"
        style={{
          boxShadow:
            'inset 0 1px 1px 0 rgba(255, 255, 255, 0.16), inset 0 0 0 1px rgba(255, 255, 255, 0.04)',
        }}
        aria-hidden="true"
      />

      {/* Primary Children Container */}
      <div className="relative z-0 h-full w-full">
        {children}
      </div>
    </div>
  );
};

export default BorderGlow;
