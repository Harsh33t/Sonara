import { createBrowserRouter } from 'react-router-dom';
import { AppShell } from '../components/layout/AppShell';
import { LandingHeroPage } from '../pages/LandingHeroPage';
import { LiveProtectionPage } from '../pages/LiveProtectionPage';
import { CallHistoryPage } from '../pages/CallHistoryPage';
import { EvidenceReportPage } from '../pages/EvidenceReportPage';
import { OperatorConsolePage } from '../pages/OperatorConsolePage';
import { PresentationConsolePage } from '../pages/PresentationConsolePage';
import { SettingsPage } from '../pages/SettingsPage';
import { CallDemoPage } from '../pages/CallDemoPage';
import { NotFoundPage } from '../pages/NotFoundPage';

export const router = createBrowserRouter([
  {
    path: '/',
    element: <AppShell />,
    children: [
      {
        index: true,
        element: <LandingHeroPage />,
      },
      {
        path: 'home',
        element: <LandingHeroPage />,
      },
      {
        path: 'live',
        element: <LiveProtectionPage />,
      },
      {
        path: 'call',
        element: <CallDemoPage />,
      },
      {
        path: 'ops',
        element: <OperatorConsolePage />,
      },
      {
        path: 'operator',
        element: <OperatorConsolePage />,
      },
      {
        path: 'evidence',
        element: <PresentationConsolePage />,
      },
      {
        path: 'console',
        element: <PresentationConsolePage />,
      },
      {
        path: 'history',
        element: <CallHistoryPage />,
      },
      {
        path: 'report/:id',
        element: <EvidenceReportPage />,
      },
      {
        path: 'settings',
        element: <SettingsPage />,
      },
      {
        path: 'navbar-demo',
        lazy: async () => {
          const Comp = (await import('../components/resizable-navbar-demo')).default;
          return { element: <Comp /> };
        },
      },
      {
        path: '*',
        element: <NotFoundPage />,
      },
    ],
  },
]);
