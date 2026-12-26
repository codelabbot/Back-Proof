import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { PlannerProvider } from "@/components/planner-provider";
import { AppNav } from "@/components/app-nav";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "BackProof — Creator Spending Planner",
  description: "Auditable creator spending planner built with Python ML, FastAPI, OR-Tools, and Next.js.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <PlannerProvider>
          <AppNav />
          <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">{children}</main>
          <footer className="border-t bg-card py-4 text-center text-xs text-muted-foreground">
            BackProof · EnCode &apos;Spend It Right&apos; hackathon · Past posts suggest, but do not prove, future results.
          </footer>
        </PlannerProvider>
      </body>
    </html>
  );
}
