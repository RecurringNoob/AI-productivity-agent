import { createContext, useContext } from 'react';

export const ToastCtx = createContext(() => {});

/** toast(message, 'success' | 'error' | 'info') */
export const useToast = () => useContext(ToastCtx);
