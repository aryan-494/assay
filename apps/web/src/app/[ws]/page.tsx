import { notFound, redirect } from "next/navigation";
import { uuid } from "@/lib/chat-contract";

export default async function WorkspaceHome({ params }: { params: Promise<{ ws: string }> }) {
  const { ws } = await params;
  try { uuid(ws); } catch { notFound(); }
  redirect("/" + ws + "/chat");
}
