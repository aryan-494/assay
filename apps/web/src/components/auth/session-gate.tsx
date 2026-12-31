"use client";

import { useEffect, type ReactNode } from "react";
import { useRouter } from "next/navigation";
import { useSession } from "./session-provider";
import { Brand } from "./brand";

export function SessionStatus() {
  const { phase, notice, retryRestore } = useSession();
  return (
    <main className="center-screen">
      <section className="center-state" aria-live="polite">
        <div><Brand /></div>
        {phase === "unavailable" ? <>
          <h2>Unable to connect</h2>
          <p className="muted">{notice ?? "Your session could not be restored."}</p>
          <button className="button" type="button" onClick={() => void retryRestore()}>Try again</button>
        </> : <p className="muted" role="status">Checking your session…</p>}
      </section>
    </main>
  );
}

/** UX only: every API endpoint still authenticates and authorizes separately. */
export function RequireSession({ children }: { children: ReactNode }) {
  const { user, phase } = useSession();
  const router = useRouter();
  useEffect(() => {
    if (phase === "ready" && !user) router.replace("/login");
  }, [phase, router, user]);
  if (phase !== "ready" || !user) return <SessionStatus />;
  return <>{children}</>;
}
