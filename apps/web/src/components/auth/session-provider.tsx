"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { BrowserApi } from "@/lib/api-client";
import type { User } from "@/lib/chat-contract";
import { uiError } from "@/lib/ui-errors";

type Phase = "checking" | "ready" | "unavailable";
interface SessionContext {
  api: BrowserApi;
  user: User | null;
  phase: Phase;
  notice: string | null;
  retryRestore(): Promise<void>;
  logout(): Promise<void>;
  clearNotice(): void;
}
const Context = createContext<SessionContext | null>(null);
const noUser = () => null;

/** Client-owned credentials and caches. Never instantiate a shared session
 * client on the Next server; SSR sees null and no refresh call occurs there.
 */
export function SessionProvider({ children }: { children: ReactNode }) {
  const [api] = useState(() => new BrowserApi());
  const [queryClient] = useState(() => new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: 15_000, refetchOnWindowFocus: false },
      mutations: { retry: false },
    },
  }));
  const user = useSyncExternalStore(api.subscribe, () => api.user, noUser);
  const [phase, setPhase] = useState<Phase>("checking");
  const [notice, setNotice] = useState<string | null>(null);
  const restoreVersion = useRef(0);

  // Query keys also include user identity; this immediate cache clear and
  // the BrowserApi auth epoch prevent an old request from rehydrating it.
  useEffect(() => {
    let identity = api.user?.id ?? null;
    return api.subscribe(() => {
      const next = api.user?.id ?? null;
      if (identity !== next) {
        identity = next;
        void queryClient.cancelQueries();
        queryClient.clear();
      }
    });
  }, [api, queryClient]);

  const retryRestore = useCallback(async () => {
    const version = ++restoreVersion.current;
    setPhase("checking");
    setNotice(null);
    try {
      await api.restore();
      if (restoreVersion.current === version) setPhase("ready");
    } catch (error) {
      if (restoreVersion.current === version) {
        setNotice(uiError(error, "Unable to restore your session."));
        setPhase("unavailable");
      }
    }
  }, [api]);

  useEffect(() => {
    void retryRestore();
    return () => { ++restoreVersion.current; };
  }, [retryRestore]);

  const logout = useCallback(async () => {
    ++restoreVersion.current;
    setNotice(null);
    try { await api.logout(); }
    catch { setNotice("Signed out locally, but the server session could not be cleared. Retry sign out."); }
    finally { setPhase("ready"); }
  }, [api]);

  const clearNotice = useCallback(() => setNotice(null), []);
  return (
    <Context.Provider value={{ api, user, phase, notice, retryRestore, logout, clearNotice }}>
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    </Context.Provider>
  );
}

export function useSession(): SessionContext {
  const value = useContext(Context);
  if (!value) throw new Error("SessionProvider is required.");
  return value;
}
