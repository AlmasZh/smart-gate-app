import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Car,
  CheckCircle2,
  Clock,
  DoorClosed,
  DoorOpen,
  Lock,
  Unlock,
  Users,
} from "lucide-react";
import { apiRequest } from "../api/client";
import KZPlateBadge from "../components/KZPlateBadge";

export default function DashboardPage() {
  const [gate, setGate] = useState(null);
  const [plates, setPlates] = useState([]);
  const [familyCount, setFamilyCount] = useState(0);
  const [recentLogs, setRecentLogs] = useState([]);
  const [selectedPlateId, setSelectedPlateId] = useState("");
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState("");

  async function loadDashboard() {
    try {
      const [gateData, plateData, familyData, logData] = await Promise.all([
        apiRequest("/api/gate/status"),
        apiRequest("/api/plates"),
        apiRequest("/api/family"),
        apiRequest("/api/logs?limit=5"),
      ]);
      setGate(gateData);
      setPlates(plateData);
      setFamilyCount(familyData.length);
      setRecentLogs(logData);
    } catch (err) {
      console.error(err);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  async function handleOpenGate() {
    setBusy(true);
    setFeedback("");
    try {
      await apiRequest("/api/gate/open", {
        method: "POST",
        body: JSON.stringify({
          plate_id: selectedPlateId ? Number(selectedPlateId) : null,
        }),
      });
      setFeedback("Gate opened and recorded in Access Logs.");
      await loadDashboard();
    } catch (err) {
      setFeedback(err.message || "Failed to open gate.");
    } finally {
      setBusy(false);
    }
  }

  async function handleCloseGate() {
    setBusy(true);
    setFeedback("");
    try {
      await apiRequest("/api/gate/close", { method: "POST" });
      setFeedback("Gate marked as closed.");
      await loadDashboard();
    } catch (err) {
      setFeedback(err.message || "Failed to close gate.");
    } finally {
      setBusy(false);
    }
  }

  const isOpen = gate?.gate_status === "open";

  return (
    <div className="space-y-6">
      {/* Hero Gate Control Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs sm:p-8">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
              <span
                className={`h-2 w-2 rounded-full ${
                  isOpen ? "bg-emerald-500 animate-pulse" : "bg-slate-400"
                }`}
              />
              Gate Status:{" "}
              <span className="font-bold text-slate-900 uppercase">
                {gate?.gate_status || "closed"}
              </span>
            </div>

            <h1 className="text-2xl font-bold text-slate-900 sm:text-3xl">
              {gate?.household_name || "Main Gate"} Administration
            </h1>
            <p className="max-w-xl text-sm text-slate-500">
              Trigger your smart home gate directly from the dashboard. Every action is
              logged with timestamp, user, and optional vehicle plate.
            </p>

            {gate?.last_opened_at && (
              <p className="flex items-center gap-1.5 text-xs text-slate-500">
                <Clock className="h-3.5 w-3.5" />
                Last opened: {new Date(gate.last_opened_at).toLocaleString()}
              </p>
            )}
          </div>

          {/* Gate Action Controls */}
          <div className="flex flex-col gap-3 sm:min-w-[300px]">
            {plates.length > 0 && (
              <select
                value={selectedPlateId}
                onChange={(e) => setSelectedPlateId(e.target.value)}
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-700 outline-none focus:border-slate-400"
              >
                <option value="">Open without selecting a car</option>
                {plates
                  .filter((p) => p.is_active)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.plate_number}
                      {p.vehicle_label ? ` — ${p.vehicle_label}` : ""}
                    </option>
                  ))}
              </select>
            )}

            <div className="flex gap-2.5">
              <button
                type="button"
                disabled={busy}
                onClick={handleOpenGate}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-emerald-600 px-6 py-4 text-base font-bold text-white shadow-sm transition hover:bg-emerald-700 active:scale-[0.99] disabled:opacity-50"
              >
                {isOpen ? (
                  <DoorOpen className="h-5 w-5" />
                ) : (
                  <Unlock className="h-5 w-5" />
                )}
                {busy ? "Sending..." : "Open Gate"}
              </button>

              {isOpen && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleCloseGate}
                  className="flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-4 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                >
                  <Lock className="h-4 w-4" />
                  Close
                </button>
              )}
            </div>

            {feedback && (
              <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-700">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                {feedback}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Quick Stats */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Link
          to="/plates"
          className="flex items-center justify-between rounded-2xl border border-slate-200 bg-white p-5 transition hover:border-slate-300"
        >
          <div>
            <p className="text-xs font-medium text-slate-500">Registered Vehicles</p>
            <p className="mt-1 text-2xl font-bold text-slate-900">{plates.length}</p>
          </div>
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-50 text-sky-600">
            <Car className="h-5 w-5" />
          </div>
        </Link>

        <Link
          to="/family"
          className="flex items-center justify-between rounded-2xl border border-slate-200 bg-white p-5 transition hover:border-slate-300"
        >
          <div>
            <p className="text-xs font-medium text-slate-500">Family Members</p>
            <p className="mt-1 text-2xl font-bold text-slate-900">{familyCount}</p>
          </div>
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-violet-50 text-violet-600">
            <Users className="h-5 w-5" />
          </div>
        </Link>

        <Link
          to="/test"
          className="flex items-center justify-between rounded-2xl border border-slate-200 bg-white p-5 transition hover:border-slate-300"
        >
          <div>
            <p className="text-xs font-medium text-slate-500">CV Service Status</p>
            <p className="mt-1 text-sm font-semibold text-slate-800">
              Connected — Test CV
            </p>
            <p className="text-[11px] text-emerald-700">Upload an image on /test &rarr;</p>
          </div>
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
            <DoorClosed className="h-5 w-5" />
          </div>
        </Link>
      </section>

      {/* Recent Activity */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-bold text-slate-900">Recent Gate Activity</h2>
          <Link
            to="/logs"
            className="text-xs font-semibold text-emerald-700 hover:underline"
          >
            View all logs &rarr;
          </Link>
        </div>

        {recentLogs.length === 0 ? (
          <p className="py-6 text-center text-sm text-slate-400">
            No gate events recorded yet. Click <strong>Open Gate</strong> above to test!
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {recentLogs.map((log) => (
              <div
                key={log.id}
                className="flex flex-wrap items-center justify-between gap-3 py-3 text-sm"
              >
                <div className="flex items-center gap-3">
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                      log.decision === "opened"
                        ? "bg-emerald-50 text-emerald-700"
                        : "bg-rose-50 text-rose-700"
                    }`}
                  >
                    {log.decision}
                  </span>
                  <div>
                    <p className="font-medium text-slate-800">{log.actor_name}</p>
                    <p className="text-xs text-slate-400">
                      {log.trigger_source.replace("_", " ")}
                      {log.vehicle_label ? ` • ${log.vehicle_label}` : ""}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  {log.plate_number && (
                    <KZPlateBadge plateNumber={log.plate_number} size="sm" />
                  )}
                  <span className="text-xs text-slate-500">
                    {new Date(log.created_at).toLocaleString()}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
