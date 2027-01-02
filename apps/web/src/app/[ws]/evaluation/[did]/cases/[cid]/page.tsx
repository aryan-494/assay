import { notFound } from "next/navigation";
import { CaseReview } from "@/components/eval/case-review";
import { uuid } from "@/lib/chat-contract";

export default async function CasePage({ params }: { params: Promise<{ did: string; cid: string }> }) {
  const { did, cid } = await params;
  try { uuid(did); uuid(cid); } catch { notFound(); }
  return <CaseReview did={did} cid={cid} />;
}
