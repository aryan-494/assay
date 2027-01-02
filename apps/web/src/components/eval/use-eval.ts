"use client";

import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSession } from "@/components/auth/session-provider";
import { useWorkspace } from "@/components/workspace/workspace-context";
import { queryKeys } from "@/lib/query-keys";
import type { CaseType, ReviewStatus } from "@/lib/eval-contract";

/** Everything an evaluation screen needs to build account-scoped cache keys and call the API. */
export function useEvalScope() {
  const { api, user } = useSession();
  const ws = useWorkspace();
  return { api, account: user!.id, ws };
}
export function useDatasets() {
  const { api, account, ws } = useEvalScope();
  return useInfiniteQuery({
    queryKey: queryKeys.evalDatasets(account, ws.id),
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) => api.evalDatasets(ws.id, pageParam, signal),
    getNextPageParam: last => last.nextCursor ?? undefined,
  });
}
export function useDataset(did: string) {
  const { api, account, ws } = useEvalScope();
  return useQuery({ queryKey: queryKeys.evalDataset(account, ws.id, did), queryFn: ({ signal }) => api.evalDataset(ws.id, did, signal) });
}
export function useCases(did: string, status: ReviewStatus | "", type: CaseType | "") {
  const { api, account, ws } = useEvalScope();
  return useInfiniteQuery({
    queryKey: queryKeys.evalCases(account, ws.id, did, status, type),
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) => api.evalCases(ws.id, did, {
      ...(status ? { status } : {}), ...(type ? { type } : {}), ...(pageParam ? { cursor: pageParam } : {}),
    }, signal),
    getNextPageParam: last => last.nextCursor ?? undefined,
  });
}
export function useCase(did: string, cid: string) {
  const { api, account, ws } = useEvalScope();
  return useQuery({ queryKey: queryKeys.evalCase(account, ws.id, did, cid), queryFn: ({ signal }) => api.evalCase(ws.id, did, cid, signal) });
}
/** After any review write the dataset counts, the queue and the datasets list are all stale. */
export function useInvalidateEval() {
  const client = useQueryClient();
  const { account, ws } = useEvalScope();
  return (did: string) => {
    void client.invalidateQueries({ queryKey: queryKeys.evalDataset(account, ws.id, did) });
    void client.invalidateQueries({ queryKey: queryKeys.evalDatasets(account, ws.id) });
  };
}
