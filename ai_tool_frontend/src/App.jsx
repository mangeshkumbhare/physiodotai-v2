import { useState, useCallback, useEffect } from "react";
import { ShieldAlert } from "lucide-react";
import { submitQuery } from "./api/client";
import { parseAnswer } from "./utils/parseAnswer";
import Navbar from "./components/Navbar";
import Sidebar from "./components/Sidebar";
import QueryInput from "./components/QueryInput";
import ResponsePanel from "./components/ResponsePanel";
import ClinicalReasoningPanel from "./components/ClinicalReasoningPanel";
import FollowUpQuestions from "./components/FollowUpQuestions";

export default function App() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState(null);
  const [sections, setSections] = useState(null);
  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("physio_recent_queries")) ?? [];
    } catch {
      return [];
    }
  });
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    try {
      localStorage.setItem("physio_recent_queries", JSON.stringify(history));
    } catch {}
  }, [history]);

  const handleSubmit = useCallback(async () => {
    const q = query.trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    setResponse(null);
    setSections(null);
    try {
      const data = await submitQuery(q);
      setResponse(data);
      setSections(parseAnswer(data.answer));
      setHistory((prev) => {
        const updated = [q, ...prev.filter((x) => x !== q)];
        return updated.slice(0, 20);
      });
    } catch (err) {
      setError(err?.response?.data?.detail ?? err.message ?? "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }, [query, loading]);

  const handleSelectQuery = useCallback((q) => {
    setQuery(q);
    setSidebarOpen(false);
  }, []);

  return (
    <div className="cobalt-app flex h-screen flex-col text-clinic-text">
      <Navbar sidebarOpen={sidebarOpen} onToggleSidebar={() => setSidebarOpen((v) => !v)} />

      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar */}
        <Sidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          recentQueries={history}
          onSelectQuery={handleSelectQuery}
        />

        {/* Main content */}
        <main className="flex flex-1 flex-col gap-6 overflow-y-auto px-4 py-7 sm:px-7 lg:px-10">
          <section className="mx-auto w-full max-w-6xl">
            <div className="mb-4 flex items-center gap-3">
              <span className="h-px w-8 bg-brand-400" aria-hidden="true" />
              <p className="text-[11px] font-semibold uppercase tracking-[0.22em] text-brand-700">
                Clinical knowledge / evidence-led
              </p>
            </div>
            <h1 className="max-w-3xl text-3xl font-medium leading-tight tracking-[-0.04em] text-clinic-text sm:text-5xl">
              Good questions start with evidence.
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-6 text-clinic-muted sm:text-base">
              Explore physiotherapy knowledge grounded in your clinical library.
            </p>
          </section>

          {/* Query input */}
          <div className="mx-auto w-full max-w-6xl">
            <QueryInput
              value={query}
              onChange={setQuery}
              onSubmit={handleSubmit}
              loading={loading}
            />
          </div>

          {/* Error */}
          {error && (
            <div className="mx-auto flex w-full max-w-6xl items-start gap-3 rounded-lg border border-rose-900/70 bg-rose-950/40 p-4 text-sm text-rose-200">
              <ShieldAlert className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          {/* Safety block */}
          {response && !response.is_safe && (
            <div className="mx-auto flex w-full max-w-6xl items-start gap-3 rounded-lg border border-amber-800/70 bg-amber-950/35 p-4 text-sm text-amber-200">
              <ShieldAlert className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
              <span>{response.safety_message ?? "This query was blocked by the clinical safety filter."}</span>
            </div>
          )}

          {/* Response area */}
          {response && response.is_safe && sections && (
            <>
              <div className="mx-auto w-full max-w-6xl">
                <ResponsePanel
                  sections={sections}
                  citations={response.citations ?? []}
                  evidence={response.evidence ?? []}
                />
              </div>

              <div className="mx-auto w-full max-w-6xl">
                <ClinicalReasoningPanel content={sections.clinicalReasoning} />
              </div>

              <div className="mx-auto w-full max-w-6xl">
                <FollowUpQuestions
                  questions={response.follow_up_questions ?? []}
                  onSelect={(q) => {
                    setQuery(q);
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                />
              </div>

              <p className="mx-auto max-w-6xl pb-4 text-center text-xs leading-5 text-clinic-dim">
                PhysioDotAI is an educational tool for physiotherapy professionals. It does not replace clinical judgment.
              </p>
            </>
          )}

          {/* Loading skeleton */}
          {loading && (
            <div className="mx-auto w-full max-w-6xl space-y-4">
              {[160, 340, 120].map((h, i) => (
                <div
                  key={i}
                  className="animate-pulse rounded-lg border border-clinic-line bg-clinic-panel"
                  style={{ height: h }}
                />
              ))}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
