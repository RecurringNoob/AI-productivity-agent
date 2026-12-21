import { useState, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

import { ToastCtx } from './toastContext';

export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);

  const toast = useCallback((msg, type = 'info') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts(prev => [...prev, { id, msg, type }]);
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), type === 'error' ? 7000 : 3200);
  }, []);

  return (
    <ToastCtx.Provider value={toast}>
      {children}
      <div style={{
        position: 'fixed', bottom: 24, right: 24,
        display: 'flex', flexDirection: 'column', gap: 8,
        zIndex: 10000, pointerEvents: 'none',
      }}>
        <AnimatePresence>
          {toasts.map(t => (
            <motion.div
              key={t.id}
              initial={{ opacity: 0, x: 30, scale: 0.95 }}
              animate={{ opacity: 1, x: 0,  scale: 1 }}
              exit={{   opacity: 0, x: 30, scale: 0.95 }}
              transition={{ duration: 0.25, ease: 'easeOut' }}
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: 11,
                padding: '10px 14px',
                borderRadius: 3,
                background: 'var(--surface-2)',
                border: `1px solid ${
                  t.type === 'success' ? 'rgba(0,255,157,0.3)' :
                  t.type === 'error'   ? 'rgba(255,61,90,0.3)' :
                                         'rgba(0,229,255,0.25)'
                }`,
                color:
                  t.type === 'success' ? 'var(--green)' :
                  t.type === 'error'   ? 'var(--red)' :
                                         'var(--cyan)',
                maxWidth: 360,
                display: 'flex', alignItems: 'center', gap: 8,
                backdropFilter: 'blur(8px)',
                boxShadow: '0 4px 24px rgba(0,0,0,0.4)',
                pointerEvents: 'auto',
              }}
            >
              <span>{t.type === 'success' ? '✓' : t.type === 'error' ? '✗' : '●'}</span>
              {t.msg}
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </ToastCtx.Provider>
  );
}
