import Link from "next/link";

export function Brand() {
  return <Link href="/workspaces" className="brand" aria-label="Assay home"><span className="brand-mark" aria-hidden="true">A</span>Assay</Link>;
}
