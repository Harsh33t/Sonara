import React, { lazy, Suspense } from 'react';
import { createBrowserRouter } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';

const PageFallback: React.FC = () => (
  <div className="flex items-center justify-center min-h-[55vh] w-full animate-in fade-in duration-200">
    <div className="flex flex-col items-center gap-3">
      <div className="w-7 h-7 rounded-full border-2 border-[var(--accent-blue)] border-t-transparent animate-spin" />
      <span className="text-[11px] font-mono text-[var(--text-muted)] tracking-wider uppercase">Loading Workspace…</span>
    </div>
  </div>
);

const withSuspense = (LazyComponent: React.LazyExoticComponent<React.ComponentType<any>>) => (
  <Suspense fallback={<PageFallback />}>
    <LazyComponent />
  </Suspense>
);

// Route-level dynamic code splitting for optimal bundle size and fast initial load
const LandingHeroPage = lazy(() => import('../pages/LandingHeroPage').then((m) => ({ default: m.LandingHeroPage })));
const LiveProtectionPage = lazy(() => import('../pages/LiveProtectionPage').then((m) => ({ default: m.LiveProtectionPage })));
const CallDemoPage = lazy(() => import('../pages/CallDemoPage').then((m) => ({ default: m.CallDemoPage })));
const OperatorConsolePage = lazy(() => import('../pages/OperatorConsolePage').then((m) => ({ default: m.OperatorConsolePage })));
const PresentationConsolePage = lazy(() => import('../pages/PresentationConsolePage').then((m) => ({ default: m.PresentationConsolePage })));
const CallHistoryPage = lazy(() => import('../pages/CallHistoryPage').then((m) => ({ default: m.CallHistoryPage })));
const EvidenceReportPage = lazy(() => import('../pages/EvidenceReportPage').then((m) => ({ default: m.EvidenceReportPage })));
const SettingsPage = lazy(() => import('../pages/SettingsPage').then((m) => ({ default: m.SettingsPage })));
const NotFoundPage = lazy(() => import('../pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage })));

export const router = createBrowserRouter([
  {
    path: '/',
    element: <AppShell />,
    children: [
      {
        index: true,
        element: withSuspense(LandingHeroPage),
      },
      {
        path: 'home',
        element: withSuspense(LandingHeroPage),
      },
      {
        path: 'live',
        element: withSuspense(LiveProtectionPage),
      },
      {
        path: 'call',
        element: withSuspense(CallDemoPage),
      },
      {
        path: 'ops',
        element: withSuspense(OperatorConsolePage),
      },
      {
        path: 'operator',
        element: withSuspense(OperatorConsolePage),
      },
      {
        path: 'evidence',
        element: withSuspense(PresentationConsolePage),
      },
      {
        path: 'console',
        element: withSuspense(PresentationConsolePage),
      },
      {
        path: 'history',
        element: withSuspense(CallHistoryPage),
      },
      {
        path: 'report/:id',
        element: withSuspense(EvidenceReportPage),
      },
      {
        path: 'settings',
        element: withSuspense(SettingsPage),
      },
      {
        path: '*',
        element: withSuspense(NotFoundPage),
      },
    ],
  },
]);
