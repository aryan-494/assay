import { notFound } from "next/navigation";
import { ConversationHistory } from "@/components/workspace/conversation-history";
import { uuid } from "@/lib/chat-contract";

export default async function ConversationPage({ params }: { params: Promise<{ ws: string; cid: string }> }) {
  const { cid } = await params;
  try { uuid(cid); } catch { notFound(); }
  return <ConversationHistory key={cid} cid={cid} />;
}
