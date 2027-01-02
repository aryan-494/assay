import { notFound } from "next/navigation";
import { DatasetView } from "@/components/eval/dataset-view";
import { uuid } from "@/lib/chat-contract";

export default async function DatasetPage({ params }: { params: Promise<{ did: string }> }) {
  const { did } = await params;
  try { uuid(did); } catch { notFound(); }
  return <DatasetView did={did} />;
}
