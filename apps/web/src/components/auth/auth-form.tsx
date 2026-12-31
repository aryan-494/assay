"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { uiError } from "@/lib/ui-errors";
import { Brand } from "./brand";
import { useSession } from "./session-provider";
import { SessionStatus } from "./session-gate";

type Mode = "login" | "register";
const fields = (mode: Mode) => z.object({
  email: z.string().trim().email("Enter a valid email address.").max(254),
  password: z.string().min(mode === "register" ? 10 : 1,
    mode === "register" ? "Use at least 10 characters." : "Enter your password.").max(128),
  displayName: z.string().max(80).refine(v => mode === "login" || v.trim().length > 0, "Enter your name."),
});
type Values = z.infer<ReturnType<typeof fields>>;

export function AuthForm({ mode }: { mode: Mode }) {
  const { api, user, phase, notice, logout, clearNotice } = useSession();
  const router = useRouter();
  const registering = mode === "register";
  const [formError, setFormError] = useState<string | null>(null);
  const [visible, setVisible] = useState(false);
  const { register, handleSubmit, formState: { errors, isSubmitting } } = useForm<Values>({
    resolver: zodResolver(fields(mode)),
    defaultValues: { email: "", password: "", displayName: "" },
  });
  useEffect(() => {
    if (phase === "ready" && user) router.replace("/workspaces");
  }, [phase, router, user]);

  async function submit(data: Values) {
    setFormError(null);
    clearNotice();
    try {
      if (registering) await api.register({ email: data.email.trim(), password: data.password, displayName: data.displayName.trim() });
      else await api.login({ email: data.email.trim(), password: data.password });
      router.replace("/workspaces");
    } catch (error) {
      setFormError(uiError(error, registering ? "Could not create your account." : "Could not sign in."));
    }
  }

  if (phase !== "ready" || user) return <SessionStatus />;
  return (
    <main className="auth-layout">
      <section className="auth-main">
        <header><Brand /></header>
        <div className="auth-form-wrap">
          <div className="auth-title">
            <h1>{registering ? "Create your account" : "Welcome back"}</h1>
            <p className="muted">{registering ? "Start your own evidence-backed workspace." : "Sign in to your Assay workspace."}</p>
          </div>
          {notice && <div className="notice warning" role="alert">{notice} <button type="button" className="button secondary" onClick={() => void logout()}>Retry sign out</button></div>}
          {formError && <p className="notice" role="alert">{formError}</p>}
          <form className="auth-form" noValidate onSubmit={handleSubmit(submit)}>
            {registering && <div className="field">
              <label htmlFor="displayName">Name</label>
              <input id="displayName" className="input" autoComplete="name" maxLength={80} required
                aria-invalid={!!errors.displayName} aria-describedby={errors.displayName ? "name-error" : undefined} {...register("displayName")} />
              {errors.displayName && <p className="field-error" id="name-error">{errors.displayName.message}</p>}
            </div>}
            <div className="field">
              <label htmlFor="email">Email</label>
              <input id="email" type="email" className="input" autoComplete="email" maxLength={254} required
                aria-invalid={!!errors.email} aria-describedby={errors.email ? "email-error" : undefined} {...register("email")} />
              {errors.email && <p className="field-error" id="email-error">{errors.email.message}</p>}
            </div>
            <div className="field">
              <label htmlFor="password">Password</label>
              <div className="password-row">
                <input id="password" type={visible ? "text" : "password"} className="input" maxLength={128}
                  autoComplete={registering ? "new-password" : "current-password"} required
                  aria-invalid={!!errors.password} aria-describedby={errors.password ? "password-error" : undefined} {...register("password")} />
                <button type="button" className="button ghost password-toggle" aria-pressed={visible} onClick={() => setVisible(v => !v)}>{visible ? "Hide" : "Show"}</button>
              </div>
              {errors.password && <p className="field-error" id="password-error">{errors.password.message}</p>}
              {registering && !errors.password && <small>At least 10 characters.</small>}
            </div>
            <button type="submit" className="button auth-submit" disabled={isSubmitting}>{isSubmitting ? "Please wait…" : registering ? "Create account" : "Sign in"}</button>
          </form>
          <p className="auth-alternative">{registering ? "Already have an account?" : "New to Assay?"}{" "}
            <Link href={registering ? "/login" : "/register"}>{registering ? "Sign in" : "Create account"}</Link>
          </p>
        </div>
        <footer className="auth-footer muted">Assay · Retrieval and verification</footer>
      </section>
      <aside className="auth-preview" aria-label="How cited answers work">
        <div className="auth-preview-inner">
          <h2>Answers you can inspect.</h2>
          <p>Ask about your documents and follow the evidence back to its source.</p>
          <div className="sample-chat" aria-label="Illustrative example, not a live answer">
            <p className="sample-question">How long do refunds take?</p>
            <div className="sample-answer">
              <span className="status-pill positive">Verified example</span>
              <p>Refunds are issued within 14 days. <span className="sample-cite">1</span></p>
              <div className="sample-source"><strong>policy.pdf</strong><small> · Page 3</small><p>Refunds are issued within 14 days.</p></div>
            </div>
          </div>
        </div>
      </aside>
    </main>
  );
}
