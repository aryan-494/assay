/** Next's reverse proxy has exactly one operator-controlled destination. No
 * user input, public environment variables, credentials, paths or redirects
 * select the private service. The default is the existing Express API port.
 */
export function apiOrigin(raw = "http://127.0.0.1:4000") {
  const fail = () => { throw new Error("ASSAY_API_ORIGIN must be an HTTP(S) origin without credentials or a path."); };
  if (typeof raw !== "string" || !/^https?:\/\/[^/?#@%\\\s\x00-\x1f\x7f]+\/?$/i.test(raw)) return fail();
  let parsed;
  try { parsed = new URL(raw); } catch { return fail(); }
  if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password ||
      parsed.pathname !== "/" || parsed.search || parsed.hash || !parsed.hostname) return fail();
  return parsed.origin;
}
