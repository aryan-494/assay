/** Transport-only readiness probe. No model call, identity or bearer token. */
export async function probeAiHealth(serviceUrl: string, timeoutMs = 1500): Promise<boolean> {
  try {
    const response = await fetch(new URL("/healthz", serviceUrl), {
      method: "GET",
      redirect: "error",
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
    });
    // Health never requires reading an upstream-controlled response body.
    void response.body?.cancel().catch(() => undefined);
    return response.status === 200 && !response.redirected;
  } catch {
    return false;
  }
}
