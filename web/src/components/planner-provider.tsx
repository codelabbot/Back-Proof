"use client";

import React, { createContext, useContext, useState } from "react";
import type {
  CandidateCreator,
  ChatMessage,
  ParsedBrief,
  PlanResponse,
  RiskProfile,
  UsageLogEntry,
} from "@/types/backproof";

interface PlannerState {
  briefText: string;
  setBriefText: (v: string) => void;
  parsedBrief: ParsedBrief | null;
  setParsedBrief: (v: ParsedBrief | null) => void;
  budget: number;
  setBudget: (v: number) => void;
  profile: RiskProfile;
  setProfile: (v: RiskProfile) => void;
  candidates: CandidateCreator[];
  setCandidates: (v: CandidateCreator[]) => void;
  plan: PlanResponse | null;
  setPlan: (v: PlanResponse | null) => void;
  approvedAt: string | null;
  setApprovedAt: (v: string | null) => void;
  resetApproval: () => void;
  messages: ChatMessage[];
  addMessage: (msg: ChatMessage) => void;
  usageLogs: UsageLogEntry[];
  addUsageLog: (entry: UsageLogEntry) => void;
  disagreementText: string | null;
  setDisagreementText: (v: string | null) => void;
}

const PlannerContext = createContext<PlannerState | null>(null);

export function PlannerProvider({ children }: { children: React.ReactNode }) {
  const [briefText, setBriefText] = useState("");
  const [parsedBrief, setParsedBrief] = useState<ParsedBrief | null>(null);
  const [budget, setBudget] = useState(1_000_000);
  const [profile, setProfile] = useState<RiskProfile>("Balanced");
  const [candidates, setCandidates] = useState<CandidateCreator[]>([]);
  const [plan, setPlan] = useState<PlanResponse | null>(null);
  const [approvedAt, setApprovedAt] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [usageLogs, setUsageLogs] = useState<UsageLogEntry[]>([]);
  const [disagreementText, setDisagreementText] = useState<string | null>(null);

  return (
    <PlannerContext.Provider
      value={{
        briefText,
        setBriefText,
        parsedBrief,
        setParsedBrief,
        budget,
        setBudget,
        profile,
        setProfile,
        candidates,
        setCandidates,
        plan,
        setPlan,
        approvedAt,
        setApprovedAt,
        resetApproval: () => setApprovedAt(null),
        messages,
        addMessage: (m) => setMessages((prev) => [...prev, m]),
        usageLogs,
        addUsageLog: (e) => setUsageLogs((prev) => [...prev, e]),
        disagreementText,
        setDisagreementText,
      }}
    >
      {children}
    </PlannerContext.Provider>
  );
}

export function usePlanner() {
  const ctx = useContext(PlannerContext);
  if (!ctx) throw new Error("usePlanner must be used inside PlannerProvider");
  return ctx;
}
