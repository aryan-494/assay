import type { Metadata } from "next";
import type { ReactNode } from "react";
import { SessionProvider } from "@/components/auth/session-provider";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Assay", template: "%s | Assay" },
  description: "Evidence-backed questions and answers for your workspace.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="en"><body><SessionProvider>{children}</SessionProvider></body></html>;
}
