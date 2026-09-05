---
name: apple-minimal
description: Build product interfaces and landing experiences with Apple's design restraint: one idea per viewport, giant typographic scale, generous negative space, physical liquid glass materials, and the product interface as the only hero.
---

# Apple Minimal Design System & Skill

A design philosophy and engineering blueprint rooted in Apple's restraint, Dieter Rams' functional minimalism, and high-precision spatial UI.

---

## Core Tenets

### 1. One Idea Per Viewport Section
- Every screen section must have a single, unmistakable primary focal point.
- Avoid stacking multiple competing cards or callouts in the same viewport.
- Let the primary metric, action, or visualization dominate the stage.

### 2. Typographic Scale & Hierarchy
- **Headline Scale**: Large, confident SF Pro Display headlines (48px – 72px) with tight letter-spacing (`tracking-tight` / `-0.025em`) and line-height 1.06–1.12.
- **High-Contrast Contrast**: Primary headlines use crisp high-contrast text (`#FFFFFF` in dark mode, `#1D1D1F` in light mode).
- **Secondary Subheadlines**: Use muted neutral typography (`#9DA7B3` or `#86868B`) with generous line-height (1.4–1.5) and max-width (`max-w-xl` to `max-w-2xl`) so reading is effortless.
- **Monospace Telemetry**: All numbers, timestamps, and confidence percentages use monospace tabular numerals (`font-mono tabular-nums`).

### 3. Generous Negative Space
- Negative space is not empty space; it is structural breathing room that directs focus.
- Use generous vertical padding (`py-16` to `py-24`, 64px–120px) between distinct functional sections.
- Max-width containers (`max-w-6xl` or `max-w-5xl`) centered on the viewport.

### 4. Hardware-Grade Liquid Glass Materiality
- **Smoked Obsidian & Frosted Crystal**: Multi-stop semi-translucent glass (`rgba(14, 18, 26, 0.72)` dark / `rgba(255, 255, 255, 0.80)` light).
- **Deep Refraction**: `backdrop-filter: blur(28px) saturate(180%)`.
- **Directional Specular Rim**: Top-edge 1px specular bevel (`inset 0 1px 1px 0 rgba(255, 255, 255, 0.15)`) catching overhead cockpit/studio light.
- **Hairline Borders**: 1px perimeter border with subtle alpha gradient (`border: 1px solid rgba(255, 255, 255, 0.10)`).
- **Physical Shadows**: Soft diffuse ambient occlusion (`0 16px 40px -8px rgba(0, 0, 0, 0.55)`).

### 5. Color Discipline (Anti-AI Slop)
- **Zero Rainbow Blobs**: Never smear saturated purple, magenta, or cyan blobs across backgrounds.
- **Disciplined Palette**:
  - Primary Action: Action Blue (`#0066CC` light / `#1F6FEB` dark).
  - Status Emerald: Authentic Bonafide (`#287A4D` / `#3FB950`).
  - Status Amber: Elevated Caution (`#A76700` / `#D29922`).
  - Status Coral: Verification Urgent (`#B53D35` / `#F85149`).
  - Neutral Chassis: Titanium & Obsidian (`#080A0F`, `#10141D`, `#F0F3F6`, `#57606A`).

### 6. Tactile Physics & Micro-Interactions
- Use Apple's signature spring curve: `cubic-bezier(0.16, 1, 0.3, 1)`.
- Hover lifts are subtle and physical: `translateY(-1.5px)` to `translateY(-2px)`, never exaggerated carnival tilts.
- Specular cursor tracking: When the mouse moves over a glass chassis, a subtle cold-white specular highlight tracks the cursor.
