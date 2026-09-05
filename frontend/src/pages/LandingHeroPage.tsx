"use client";

import React, { useState, useEffect, useRef } from "react";
import { motion } from "motion/react";
import {
  Mic,
  PhoneCall,
  ArrowRight,
  ShieldCheck,
  Cpu,
  Zap,
  Activity,
  Fingerprint,
  Lock,
  Volume2,
  Radio,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { sound } from "../lib/soundEngine";

/**
 * High-Precision Neural Oscilloscope & Spectrogram Canvas
 * Renders multi-layer harmonic bezier audio waves with glowing neon plasma,
 * interactive cursor ripple physics, scanning laser reticle, and real-time floating formant telemetry.
 */
const NeuralWaveCanvas: React.FC<{ isPlaying: boolean }> = ({ isPlaying }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const mouseRef = useRef({ x: -1000, y: -1000, isHovering: false });

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    mouseRef.current = {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      isHovering: true,
    };
  };

  const handleMouseLeave = () => {
    mouseRef.current.isHovering = false;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let time = 0;

    const render = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = rect.width;
      const height = rect.height;

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      // Deep obsidian translucent glass base
      const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
      bgGrad.addColorStop(0, "rgba(8, 12, 22, 0.40)");
      bgGrad.addColorStop(1, "rgba(10, 16, 28, 0.65)");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // Subtle horizontal frequency guide lines
      ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
      ctx.lineWidth = 1;
      for (let y = height * 0.25; y < height; y += height * 0.25) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }

      const centerY = height * 0.52;
      const mouse = mouseRef.current;

      // ─── LAYER 1: Deep Harmonic Resonance Wave (Violet / Indigo) ───
      ctx.beginPath();
      for (let x = 0; x <= width; x += 3) {
        const normX = x / width;
        const distToMouse = Math.abs(x - mouse.x);
        const mouseRipple = mouse.isHovering && distToMouse < 90
          ? Math.cos((distToMouse / 90) * (Math.PI / 2)) * 16
          : 0;

        const y =
          centerY +
          Math.sin(normX * 9 + time * 1.8) * 14 +
          Math.cos(normX * 18 - time * 2.2) * 8 +
          mouseRipple * 0.5;

        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "rgba(139, 92, 246, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // ─── LAYER 2: Vocal Formant Wave (Emerald Mint) ───────────────
      ctx.beginPath();
      for (let x = 0; x <= width; x += 3) {
        const normX = x / width;
        const distToMouse = Math.abs(x - mouse.x);
        const mouseRipple = mouse.isHovering && distToMouse < 110
          ? Math.sin((distToMouse / 110) * Math.PI) * 22
          : 0;

        const envelope = Math.sin(normX * Math.PI);
        const y =
          centerY +
          (Math.sin(normX * 14 + time * 3.2) * 22 +
            Math.sin(normX * 28 - time * 4.1) * 9) *
            (0.35 + 0.65 * envelope) +
          mouseRipple * 0.7;

        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "rgba(52, 211, 153, 0.75)";
      ctx.lineWidth = 2;
      ctx.shadowColor = "rgba(52, 211, 153, 0.6)";
      ctx.shadowBlur = 10;
      ctx.stroke();
      ctx.shadowBlur = 0;

      // ─── LAYER 3: Primary Carrier Wave with Gradient Fill (Electric Cyan) ─
      const points: { x: number; y: number }[] = [];
      for (let x = 0; x <= width; x += 2.5) {
        const normX = x / width;
        const distToMouse = Math.abs(x - mouse.x);
        const mouseRipple = mouse.isHovering && distToMouse < 120
          ? Math.cos((distToMouse / 120) * (Math.PI / 2)) * 28
          : 0;

        const envelope = Math.sin(normX * Math.PI);
        const y =
          centerY +
          (Math.sin(normX * 11 + time * 2.6) * 32 +
            Math.sin(normX * 22 - time * 3.4) * 12 +
            Math.cos(normX * 36 + time * 5.2) * 6) *
            (0.4 + 0.6 * envelope) +
          mouseRipple;

        points.push({ x, y });
      }

      // Draw Fill Under Primary Wave
      ctx.beginPath();
      ctx.moveTo(0, height);
      for (const p of points) {
        ctx.lineTo(p.x, p.y);
      }
      ctx.lineTo(width, height);
      ctx.closePath();
      const waveFill = ctx.createLinearGradient(0, centerY - 40, 0, height);
      waveFill.addColorStop(0, "rgba(0, 102, 204, 0.22)");
      waveFill.addColorStop(0.6, "rgba(8, 127, 145, 0.08)");
      waveFill.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = waveFill;
      ctx.fill();

      // Stroke Primary Wave
      ctx.beginPath();
      for (let i = 0; i < points.length; i++) {
        if (i === 0) ctx.moveTo(points[i].x, points[i].y);
        else ctx.lineTo(points[i].x, points[i].y);
      }
      const strokeGrad = ctx.createLinearGradient(0, 0, width, 0);
      strokeGrad.addColorStop(0, "#087F91");
      strokeGrad.addColorStop(0.35, "#0066CC");
      strokeGrad.addColorStop(0.7, "#388BFD");
      strokeGrad.addColorStop(1, "#29B6F6");
      ctx.strokeStyle = strokeGrad;
      ctx.lineWidth = 2.8;
      ctx.shadowColor = "#388BFD";
      ctx.shadowBlur = 14;
      ctx.stroke();
      ctx.shadowBlur = 0;

      // ─── DYNAMIC LASER SCAN RETICLE ──────────────────────────────
      const scanX = ((time * 70) % (width + 80)) - 40;
      if (scanX >= 0 && scanX <= width) {
        const scanGrad = ctx.createLinearGradient(scanX - 15, 0, scanX + 15, 0);
        scanGrad.addColorStop(0, "transparent");
        scanGrad.addColorStop(0.5, "rgba(56, 139, 253, 0.45)");
        scanGrad.addColorStop(1, "transparent");
        ctx.fillStyle = scanGrad;
        ctx.fillRect(scanX - 15, 0, 30, height);

        // Core laser hairline
        ctx.strokeStyle = "rgba(56, 139, 253, 0.85)";
        ctx.lineWidth = 1;
        ctx.shadowColor = "#388BFD";
        ctx.shadowBlur = 8;
        ctx.beginPath();
        ctx.moveTo(scanX, 0);
        ctx.lineTo(scanX, height);
        ctx.stroke();
        ctx.shadowBlur = 0;

        // Intersection node
        const idx = Math.min(Math.floor((scanX / width) * points.length), points.length - 1);
        if (points[idx]) {
          const intersectY = points[idx].y;
          ctx.beginPath();
          ctx.arc(scanX, intersectY, 3.5, 0, Math.PI * 2);
          ctx.fillStyle = "#FFFFFF";
          ctx.shadowColor = "#388BFD";
          ctx.shadowBlur = 10;
          ctx.fill();
          ctx.shadowBlur = 0;
        }
      }

      // ─── FLOATING ACOUSTIC TELEMETRY CHIPS ───────────────────────
      const keyNodes = [
        { label: "F0: 124Hz", idx: Math.floor(points.length * 0.22) },
        { label: "Formant 99.8%", idx: Math.floor(points.length * 0.52) },
        { label: "Noise -72dB", idx: Math.floor(points.length * 0.78) },
      ];

      for (const node of keyNodes) {
        const p = points[node.idx];
        if (!p) continue;

        // Glowing anchor dot
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = "#388BFD";
        ctx.shadowColor = "#388BFD";
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.shadowBlur = 0;

        // Vertical stalk
        ctx.strokeStyle = "rgba(56, 139, 253, 0.35)";
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(p.x, p.y - 4);
        ctx.lineTo(p.x, p.y - 20);
        ctx.stroke();
        ctx.setLineDash([]);

        // Label Pill
        ctx.font = "9px ui-monospace, 'SF Mono', monospace";
        const textWidth = ctx.measureText(node.label).width;
        const pillW = textWidth + 10;
        const pillH = 15;
        const pillX = p.x - pillW / 2;
        const pillY = p.y - 35;

        ctx.fillStyle = "rgba(16, 24, 40, 0.85)";
        ctx.strokeStyle = "rgba(56, 139, 253, 0.4)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 4);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#E0F2FE";
        ctx.fillText(node.label, pillX + 5, pillY + 11);
      }

      ctx.restore();

      if (isPlaying) {
        time += 0.022;
      }
      animationFrameRef.current = requestAnimationFrame(render);
    };

    render();

    return () => {
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    };
  }, [isPlaying]);

  return (
    <div className="relative w-full h-full min-h-[195px] flex flex-col justify-between overflow-hidden rounded-2xl">
      <canvas
        ref={canvasRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        className="w-full h-full absolute inset-0 cursor-crosshair"
      />
      {/* Bottom Frequency Calibration Axis */}
      <div className="relative z-10 mt-auto flex items-center justify-between px-3 py-1.5 text-[9px] font-mono text-[var(--text-muted)] bg-[var(--bg-surface-subtle)]/70 backdrop-blur-md border-t border-[var(--border-hairline)] select-none">
        <span>20 Hz</span>
        <span>120 Hz</span>
        <span className="text-[var(--accent-blue)] font-semibold">1 kHz (VOCAL CORE)</span>
        <span>4 kHz</span>
        <span>12 kHz</span>
        <span>24 kHz</span>
      </div>
    </div>
  );
};

/**
 * Standalone Apple & Palantir Hero Landing Page
 * Features coordinate photon hairlines, spatial ambient lighting,
 * word-by-word SF Pro typography, exactly 2 Apple action buttons,
 * an ultra-modern 3D Liquid Glass Telemetry Cockpit, and 3 bento capability cards.
 */
export const LandingHeroPage: React.FC = () => {
  const navigate = useNavigate();
  const [isPlayingDemo, setIsPlayingDemo] = useState(true);
  const [mousePosition, setMousePosition] = useState({ x: 0, y: 0 });

  const handleCockpitMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setMousePosition({
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    });
  };

  const headline = "Protect the next important decision.";
  const words = headline.split(" ");

  return (
    <div className="relative mx-auto flex flex-col items-center justify-center select-none overflow-hidden pb-24">
      {/* ─── SPATIAL AMBIENT LIGHTING & DEFENSE GRID ────────────────── */}
      {/* Top Ambient Cone Light */}
      <div className="pointer-events-none absolute inset-x-0 -top-40 h-[550px] w-full bg-[radial-gradient(ellipse_70%_60%_at_50%_0%,rgba(0,102,204,0.18),rgba(0,0,0,0))] z-0" />

      {/* Subtle Coordinate Grid Texture with Radial Falloff */}
      <div className="pointer-events-none absolute inset-0 bg-[linear-gradient(to_right,var(--border-subtle)_1px,transparent_1px),linear-gradient(to_bottom,var(--border-subtle)_1px,transparent_1px)] bg-[size:4rem_4rem] [mask-image:radial-gradient(ellipse_70%_60%_at_50%_15%,#000_65%,transparent_100%)] opacity-70 z-0" />

      {/* ─── HERO CONTAINER ────────────────────────────────────────────── */}
      <div className="relative mx-auto my-6 sm:my-10 flex max-w-6xl w-full flex-col items-center justify-center px-4 sm:px-8 z-10">
        
        {/* ─── COORDINATE LASER HAIRLINES WITH TRAVELING PHOTON BEAMS ─── */}
        {/* Left Hairline & Photon Beam */}
        <div className="absolute inset-y-0 left-4 sm:left-8 h-full w-px bg-[var(--border-hairline)] pointer-events-none">
          <div className="absolute h-48 w-px bg-gradient-to-b from-transparent via-[var(--accent-blue)] to-transparent animate-laser-y" />
        </div>

        {/* Right Hairline & Photon Beam */}
        <div className="absolute inset-y-0 right-4 sm:right-8 h-full w-px bg-[var(--border-hairline)] pointer-events-none">
          <div className="absolute h-48 w-px bg-gradient-to-b from-transparent via-[var(--signal-cyan)] to-transparent animate-laser-y-delayed" />
        </div>

        {/* Coordinate Crosshairs at corners */}
        <span className="absolute -top-3 left-2 sm:left-6 text-[var(--text-muted)] font-mono text-xs select-none opacity-40 z-20">+</span>
        <span className="absolute -top-3 right-2 sm:right-6 text-[var(--text-muted)] font-mono text-xs select-none opacity-40 z-20">+</span>

        {/* ─── HERO HEADER STAGE ────────────────────────────────────────── */}
        <div className="w-full pt-8 sm:pt-14 pb-8 text-center relative z-10 flex flex-col items-center max-w-4xl mx-auto">
          {/* Word-by-Word Motion Blur-In Headline */}
          <h1 className="relative z-10 mx-auto max-w-4xl text-center font-display font-semibold tracking-tight text-4xl sm:text-6xl lg:text-7xl leading-[1.06] flex flex-wrap justify-center items-center">
            {words.map((word, index) => (
              <motion.span
                key={index}
                initial={{ opacity: 0, filter: "blur(8px)", y: 14 }}
                animate={{ opacity: 1, filter: "blur(0px)", y: 0 }}
                transition={{
                  duration: 0.35,
                  delay: index * 0.08,
                  ease: [0.16, 1, 0.3, 1],
                }}
                className="mr-3.5 inline-block bg-gradient-to-b from-[var(--text-primary)] via-[var(--text-primary)] to-[var(--text-secondary)] bg-clip-text text-transparent drop-shadow-xs"
              >
                {word}
              </motion.span>
            ))}
          </h1>

          {/* Editorial Subheadline */}
          <motion.p
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.35, delay: 0.35 }}
            className="relative z-10 mx-auto max-w-2xl pt-6 pb-4 text-center text-base sm:text-lg text-[var(--text-secondary)] leading-relaxed font-normal"
          >
            Voice evidence, identity vault, and real-time generative speech clone defense. Evaluates live audio for synthetic vocoders and cloned timbres across 4.0-second sliding windows.
          </motion.p>

          {/* ─── EXACTLY 2 APPLE ACTION BUTTONS ────────────────────────── */}
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35, delay: 0.45 }}
            className="relative z-10 mt-3 flex flex-wrap items-center justify-center gap-4"
          >
            {/* Button 1: Start Live Protection (Electric Blue Liquid Glass) */}
            <button
              onClick={() => {
                sound.playHapticTick();
                navigate("/live");
              }}
              className="relative inline-flex items-center justify-center gap-2.5 px-8 py-3.5 text-sm sm:text-base font-medium tracking-tight rounded-full text-white backdrop-blur-2xl bg-blue-600/80 hover:bg-blue-600/95 border border-blue-300/40 shadow-[0_10px_35px_rgba(0,102,204,0.55),inset_0_1px_1.5px_0_rgba(255,255,255,0.7),inset_0_-1px_1px_0_rgba(0,0,0,0.3)] hover:shadow-[0_14px_45px_rgba(0,102,204,0.75),inset_0_1px_2px_0_rgba(255,255,255,0.9)] transition-all duration-300 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer group overflow-hidden"
            >
              <div className="pointer-events-none absolute inset-x-0 top-0 h-1/2 bg-gradient-to-b from-white/30 to-transparent rounded-t-full" />
              <Mic className="w-4 h-4 sm:w-5 sm:h-5 group-hover:scale-110 transition-transform relative z-10" />
              <span className="relative z-10">Start Live Protection</span>
              <ArrowRight className="w-4 h-4 ml-0.5 group-hover:translate-x-0.5 transition-transform relative z-10" />
            </button>

            {/* Button 2: Phone Call Defense (Smoked Liquid Crystal Glass) */}
            <button
              onClick={() => {
                sound.playHapticTick();
                navigate("/call");
              }}
              className="relative inline-flex items-center justify-center gap-2.5 px-8 py-3.5 text-sm sm:text-base font-medium tracking-tight rounded-full text-[var(--text-primary)] backdrop-blur-2xl bg-white/[0.08] dark:bg-white/[0.07] hover:bg-white/[0.14] border border-white/25 dark:border-white/20 shadow-[0_10px_35px_rgba(0,0,0,0.35),inset_0_1px_1.5px_0_rgba(255,255,255,0.4),inset_0_-1px_1px_0_rgba(0,0,0,0.2)] hover:shadow-[0_14px_45px_rgba(0,0,0,0.45),inset_0_1px_2px_0_rgba(255,255,255,0.6)] hover:border-white/40 transition-all duration-300 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer select-none group overflow-hidden"
            >
              <div className="pointer-events-none absolute inset-x-0 top-0 h-1/2 bg-gradient-to-b from-white/20 to-transparent rounded-t-full" />
              <PhoneCall className="w-4 h-4 sm:w-5 sm:h-5 text-[var(--accent-blue)] group-hover:scale-110 transition-transform relative z-10" />
              <span className="relative z-10">Phone Call Defense</span>
            </button>
          </motion.div>
        </div>

        {/* ─── 3D LIQUID GLASS TELEMETRY COCKPIT SHOWCASE ─────────────── */}
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, delay: 0.5, ease: [0.16, 1, 0.3, 1] }}
          onMouseMove={handleCockpitMouseMove}
          className="relative z-10 mt-6 w-full max-w-4xl glass-chassis-3d rounded-3xl p-6 sm:p-7 border border-white/20 dark:border-white/15 bg-white/60 dark:bg-[#070A12]/75 shadow-[0_30px_90px_-15px_rgba(0,102,204,0.35),0_0_0_1px_rgba(255,255,255,0.08),inset_0_1px_2px_rgba(255,255,255,0.25)] backdrop-blur-3xl overflow-hidden cursor-pointer group hover:border-white/30 transition-all duration-300"
          onClick={() => {
            sound.playHapticTick();
            navigate("/live");
          }}
          title="Click to launch Live Protection Console"
        >
          {/* Dynamic Specular Mouse Spotlight Reflection */}
          <div
            className="pointer-events-none absolute -inset-px rounded-3xl opacity-0 group-hover:opacity-100 transition-opacity duration-300"
            style={{
              background: `radial-gradient(650px circle at ${mousePosition.x}px ${mousePosition.y}px, rgba(56, 139, 253, 0.18), transparent 45%)`,
            }}
          />

          {/* Top Hardware Bevel Bar */}
          <div className="flex items-center justify-between pb-4 mb-5 border-b border-white/10 relative z-10">
            <div className="flex items-center gap-2.5">
              {/* LED Studio Lights */}
              <div className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500/80 shadow-[0_0_8px_rgba(244,63,94,0.6)]" />
                <span className="w-2.5 h-2.5 rounded-full bg-amber-400/80 shadow-[0_0_8px_rgba(251,191,36,0.6)]" />
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-400/80 shadow-[0_0_8px_rgba(52,211,153,0.6)]" />
              </div>
              <span className="ml-2 font-mono text-[11px] text-[var(--text-secondary)] tracking-wider flex items-center gap-1.5">
                <Radio className="w-3 h-3 text-[var(--accent-blue)] animate-pulse" />
                <span>SONARA // DEFENSE COCKPIT OS v2.8</span>
                <span className="text-[var(--text-muted)]">&middot; ENCRYPTED</span>
              </span>
            </div>

            <div className="text-[12px] font-mono text-[var(--accent-blue)] flex items-center gap-1.5 group-hover:translate-x-1 transition-transform font-medium">
              <span>Open Console</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </div>
          </div>

          {/* Interactive Cockpit Body */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch relative z-10">
            
            {/* Left Column: Liquid Neural Oscilloscope Canvas with Glassmorphism */}
            <div className="lg:col-span-7 flex flex-col justify-between p-4 sm:p-5 rounded-2xl backdrop-blur-2xl bg-white/[0.04] dark:bg-white/[0.04] border border-white/15 dark:border-white/15 shadow-[0_12px_36px_rgba(0,0,0,0.25),inset_0_1px_1.5px_0_rgba(255,255,255,0.2)] hover:border-white/30 transition-all duration-300 relative overflow-hidden group/canvas">
              {/* Header inside canvas card */}
              <div className="flex items-center justify-between text-xs text-[var(--text-muted)] font-mono mb-3 relative z-10">
                <div className="flex items-center gap-2">
                  <Activity className="w-4 h-4 text-[var(--signal-green)] animate-pulse" />
                  <span className="text-[var(--text-primary)] font-semibold tracking-wide">NEURAL OSCILLOSCOPE</span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setIsPlayingDemo(!isPlayingDemo);
                    }}
                    className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-mono bg-white/10 dark:bg-white/10 border border-white/15 hover:border-white/30 cursor-pointer text-[var(--text-secondary)] transition-all shadow-xs backdrop-blur-md"
                  >
                    <Volume2 className="w-3 h-3 text-[var(--accent-blue)]" />
                    <span>{isPlayingDemo ? "Active Ingestion" : "Paused"}</span>
                  </button>
                </div>
              </div>

              {/* Dynamic Fluid Plasma Canvas */}
              <div className="w-full h-44 rounded-xl overflow-hidden relative border border-white/10 shadow-inner">
                <NeuralWaveCanvas isPlaying={isPlayingDemo} />
              </div>
            </div>

            {/* Right Column: Aerospace Telemetry Instruments with Glassmorphism */}
            <div className="lg:col-span-5 grid grid-cols-2 gap-3 font-mono text-left">
              
              {/* Instrument 1: Synthetic Risk with Glassmorphism */}
              <div className="p-4 rounded-2xl backdrop-blur-2xl bg-white/[0.05] dark:bg-white/[0.04] border border-white/20 dark:border-white/15 shadow-[0_12px_36px_rgba(0,0,0,0.3),inset_0_1px_1.5px_0_rgba(255,255,255,0.25)] hover:border-white/35 hover:bg-white/[0.09] hover:shadow-[0_16px_45px_rgba(0,102,204,0.25),inset_0_1px_2px_0_rgba(255,255,255,0.4)] flex flex-col justify-between space-y-2.5 transition-all duration-300 relative overflow-hidden group/card">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent opacity-70" />
                <div className="flex items-center justify-between">
                  <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-medium">
                    Synthetic Risk
                  </span>
                  <span className="w-2 h-2 rounded-full bg-[var(--signal-green)] animate-ping" />
                </div>
                <div>
                  <div className="text-2xl sm:text-3xl font-bold text-[var(--signal-green)] tabular-nums tracking-tight drop-shadow-xs">
                    &lt; 0.04%
                  </div>
                  <div className="inline-flex items-center gap-1 mt-1.5 px-2 py-0.5 rounded-full text-[9px] font-semibold uppercase tracking-wider bg-emerald-500/15 text-[var(--signal-green)] border border-emerald-500/30 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.15)]">
                    <ShieldCheck className="w-2.5 h-2.5" />
                    <span>Human Vocal Jitter</span>
                  </div>
                </div>
                <span className="text-[9px] text-[var(--text-muted)] block border-t border-white/10 pt-2">
                  Glottal wave verified
                </span>
              </div>

              {/* Instrument 2: Model Latency with Glassmorphism */}
              <div className="p-4 rounded-2xl backdrop-blur-2xl bg-white/[0.05] dark:bg-white/[0.04] border border-white/20 dark:border-white/15 shadow-[0_12px_36px_rgba(0,0,0,0.3),inset_0_1px_1.5px_0_rgba(255,255,255,0.25)] hover:border-white/35 hover:bg-white/[0.09] hover:shadow-[0_16px_45px_rgba(0,102,204,0.25),inset_0_1px_2px_0_rgba(255,255,255,0.4)] flex flex-col justify-between space-y-2.5 transition-all duration-300 relative overflow-hidden group/card">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent opacity-70" />
                <div className="flex items-center justify-between">
                  <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-medium flex items-center gap-1">
                    <Zap className="w-3 h-3 text-[var(--signal-cyan)]" />
                    <span>Inference</span>
                  </span>
                  <span className="text-[9px] text-[var(--signal-cyan)] font-semibold">0.02ms</span>
                </div>
                <div>
                  <div className="text-2xl sm:text-3xl font-bold text-[var(--text-primary)] tabular-nums tracking-tight">
                    18.2ms
                  </div>
                  <div className="inline-flex items-center gap-1 mt-1.5 px-2 py-0.5 rounded-full text-[9px] font-semibold uppercase tracking-wider bg-white/10 dark:bg-white/10 text-[var(--text-secondary)] border border-white/15 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.15)]">
                    <span>Zero-Spill Ingest</span>
                  </div>
                </div>
                <span className="text-[9px] text-[var(--text-muted)] block border-t border-white/10 pt-2">
                  RAM volatile stream
                </span>
              </div>

              {/* Instrument 3: Biometric Fingerprint Vault with Glassmorphism */}
              <div className="p-4 rounded-2xl backdrop-blur-2xl bg-white/[0.05] dark:bg-white/[0.04] border border-white/20 dark:border-white/15 shadow-[0_12px_36px_rgba(0,0,0,0.3),inset_0_1px_1.5px_0_rgba(255,255,255,0.25)] hover:border-white/35 hover:bg-white/[0.09] hover:shadow-[0_16px_45px_rgba(0,102,204,0.25),inset_0_1px_2px_0_rgba(255,255,255,0.4)] flex flex-col justify-between space-y-2.5 transition-all duration-300 relative overflow-hidden group/card">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent opacity-70" />
                <div className="flex items-center justify-between">
                  <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1 font-medium">
                    <Fingerprint className="w-3 h-3 text-[var(--accent-blue)]" />
                    <span>Identity Vault</span>
                  </span>
                </div>
                <div>
                  <div className="text-xl font-bold text-[var(--text-primary)] tabular-nums tracking-tight">
                    99.8% Match
                  </div>
                  <div className="inline-flex items-center gap-1 mt-1.5 px-2 py-0.5 rounded-full text-[9px] font-semibold uppercase tracking-wider bg-blue-500/15 text-[var(--accent-blue)] border border-blue-500/30 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.15)]">
                    <span>Passive Passband</span>
                  </div>
                </div>
                <span className="text-[9px] text-[var(--text-muted)] block border-t border-white/10 pt-2">
                  Cosine threshold &gt; 0.85
                </span>
              </div>

              {/* Instrument 4: Neural Architecture & Threat Mitigation with Glassmorphism */}
              <div className="p-4 rounded-2xl backdrop-blur-2xl bg-white/[0.05] dark:bg-white/[0.04] border border-white/20 dark:border-white/15 shadow-[0_12px_36px_rgba(0,0,0,0.3),inset_0_1px_1.5px_0_rgba(255,255,255,0.25)] hover:border-white/35 hover:bg-white/[0.09] hover:shadow-[0_16px_45px_rgba(0,102,204,0.25),inset_0_1px_2px_0_rgba(255,255,255,0.4)] flex flex-col justify-between space-y-2.5 transition-all duration-300 relative overflow-hidden group/card">
                <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/40 to-transparent opacity-70" />
                <div className="flex items-center justify-between">
                  <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1 font-medium">
                    <Cpu className="w-3 h-3 text-[var(--text-muted)]" />
                    <span>Dual Engine</span>
                  </span>
                </div>
                <div>
                  <div className="text-xl font-bold text-[var(--text-primary)] tracking-tight">
                    AASIST+
                  </div>
                  <div className="inline-flex items-center gap-1 mt-1.5 px-2 py-0.5 rounded-full text-[9px] font-semibold uppercase tracking-wider bg-emerald-500/15 text-[var(--signal-green)] border border-emerald-500/30 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.15)]">
                    <ShieldCheck className="w-2.5 h-2.5" />
                    <span>Defense Armed</span>
                  </div>
                </div>
                <span className="text-[9px] text-[var(--text-muted)] block border-t border-white/10 pt-2">
                  WavLM Graph Dual-Encoder
                </span>
              </div>
            </div>
          </div>
        </motion.div>

        {/* ─── 3 BENTO ARCHITECTURE PILLARS ───────────────────────────── */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, delay: 0.65 }}
          className="mt-8 grid grid-cols-1 md:grid-cols-3 gap-4 w-full max-w-4xl"
        >
          {/* Bento 1 */}
          <div className="p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl space-y-2 hover:border-[var(--border-glass-hover)] transition-all duration-200 hover:-translate-y-0.5 shadow-sm">
            <div className="w-8 h-8 rounded-xl bg-[var(--accent-blue-subtle)] border border-[var(--accent-blue-border)] flex items-center justify-center text-[var(--accent-blue)] mb-3">
              <Zap className="w-4 h-4" />
            </div>
            <h3 className="font-display font-medium text-sm text-[var(--text-primary)]">
              4.0s Sliding Window Calibration
            </h3>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Analyzes raw audio in sliding windows without waiting for the call to finish. Flags generative speech synthesis mid-sentence.
            </p>
          </div>

          {/* Bento 2 */}
          <div className="p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl space-y-2 hover:border-[var(--border-glass-hover)] transition-all duration-200 hover:-translate-y-0.5 shadow-sm">
            <div className="w-8 h-8 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-[var(--signal-green)] mb-3">
              <Lock className="w-4 h-4" />
            </div>
            <h3 className="font-display font-medium text-sm text-[var(--text-primary)]">
              RAM-Only Forensic Vault
            </h3>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Zero audio frames are written to persistent disks. Acoustic embeddings and voiceprints reside solely in ephemeral memory buffers.
            </p>
          </div>

          {/* Bento 3 */}
          <div className="p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl space-y-2 hover:border-[var(--border-glass-hover)] transition-all duration-200 hover:-translate-y-0.5 shadow-sm">
            <div className="w-8 h-8 rounded-xl bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-[var(--signal-cyan)] mb-3">
              <PhoneCall className="w-4 h-4" />
            </div>
            <h3 className="font-display font-medium text-sm text-[var(--text-primary)]">
              Autonomous Call Defense
            </h3>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              Integrates directly with VoIP and phone lines. Injects real-time active challenges when elevated synthetic probabilities are detected.
            </p>
          </div>
        </motion.div>

        {/* Bottom Hairline */}
        <div className="absolute inset-x-4 sm:inset-x-8 bottom-0 h-px bg-[var(--border-hairline)] pointer-events-none">
          <div className="absolute h-px w-64 bg-gradient-to-r from-transparent via-[var(--accent-blue)] to-transparent animate-laser-x" />
        </div>
        <span className="absolute -bottom-3 left-2 sm:left-6 text-[var(--text-muted)] font-mono text-xs select-none opacity-40 z-20">+</span>
        <span className="absolute -bottom-3 right-2 sm:right-6 text-[var(--text-muted)] font-mono text-xs select-none opacity-40 z-20">+</span>
      </div>
    </div>
  );
};

export default LandingHeroPage;
