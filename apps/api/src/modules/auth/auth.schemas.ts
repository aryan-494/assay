import { z } from "zod";

const COMMON_PASSWORDS = new Set([
  "password", "password1", "password12", "password123", "1234567890", "12345678910", "qwertyuiop",
  "qwerty12345", "iloveyou12", "letmein1234", "admin12345", "welcome1234", "abc1234567", "1q2w3e4r5t",
]);

export const emailSchema = z.string().trim().toLowerCase().pipe(z.email().max(254));

/** Length matters most (NIST 800-63B): 10 to 128 characters, no composition rules, a tiny blocklist. */
export const passwordSchema = z
  .string()
  .min(10, "Password must be at least 10 characters.")
  .max(128, "Password must be at most 128 characters.")
  .refine((p) => !COMMON_PASSWORDS.has(p.toLowerCase()), "That password is too common.");

export const registerSchema = z.strictObject({
  email: emailSchema,
  password: passwordSchema,
  displayName: z.string().trim().min(1).max(80),
});

// Login does not apply the policy: old passwords must still work, and the rules must not leak.
export const loginSchema = z.strictObject({
  email: emailSchema,
  password: z.string().min(1).max(128),
});

export const changePasswordSchema = z.strictObject({
  currentPassword: z.string().min(1).max(128),
  newPassword: passwordSchema,
});

export type RegisterInput = z.infer<typeof registerSchema>;
export type LoginInput = z.infer<typeof loginSchema>;
export type ChangePasswordInput = z.infer<typeof changePasswordSchema>;
