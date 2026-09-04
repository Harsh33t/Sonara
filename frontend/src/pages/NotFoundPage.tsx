import React from 'react';
import { useNavigate } from 'react-router-dom';
import { GlassButton } from '../components/buttons/GlassButton';
import { Compass } from 'lucide-react';

export const NotFoundPage: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center px-4 py-16 animate-in fade-in duration-150">
      <div className="w-16 h-16 rounded-3xl card-apple flex items-center justify-center text-[var(--text-muted)] mb-6 shadow-sm">
        <Compass className="w-8 h-8" />
      </div>

      <div className="space-y-2 max-w-md mx-auto mb-8">
        <h2 className="font-display text-2xl sm:text-3xl font-semibold text-[var(--text-primary)] tracking-tight">
          This protection route does not exist
        </h2>
        <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
          The page you requested is not part of the Kavach workspace.
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3">
        <GlassButton variant="primary" onClick={() => navigate('/live')}>
          Return to live protection
        </GlassButton>
        <GlassButton variant="secondary" onClick={() => navigate('/history')}>
          View call history
        </GlassButton>
      </div>
    </div>
  );
};
