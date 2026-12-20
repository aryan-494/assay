import { z } from "zod";
import { isUuid } from "../../db/withTenant";
import { emailSchema } from "../auth/auth.schemas";

export const slugSchema = z
  .string()
  .trim()
  .toLowerCase()
  .regex(/^[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])$/, "Slug must be 3-40 characters: letters, digits and hyphens, not starting or ending with a hyphen.")
  .refine((s) => !isUuid(s), "Slug cannot look like a UUID.");

export const createWorkspaceSchema = z.strictObject({
  name: z.string().trim().min(2).max(80),
  slug: slugSchema.optional(),
});

export const updateWorkspaceSchema = z
  .strictObject({
    name: z.string().trim().min(2).max(80).optional(),
    /** Daily LLM spend cap in USD. `null` removes the cap. */
    dailyBudgetUsd: z.number().min(0).max(100_000).nullable().optional(),
  })
  .refine((v) => v.name !== undefined || v.dailyBudgetUsd !== undefined, "Provide at least one field to update.");

export const addMemberSchema = z.strictObject({
  email: emailSchema,
  role: z.enum(["admin", "member", "viewer"]),
});

export const updateMemberSchema = z.strictObject({
  role: z.enum(["admin", "member", "viewer"]),
});

export const userIdParamSchema = z.object({ userId: z.uuid() });

export type CreateWorkspaceInput = z.infer<typeof createWorkspaceSchema>;
export type UpdateWorkspaceInput = z.infer<typeof updateWorkspaceSchema>;
export type AddMemberInput = z.infer<typeof addMemberSchema>;
