import { useEffect, useState } from "react";
import { Trash2, UserPlus, Users } from "lucide-react";
import { apiRequest } from "../api/client";

export default function FamilyPage({ currentUser }) {
  const [members, setMembers] = useState([]);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function loadMembers() {
    const data = await apiRequest("/api/family");
    setMembers(data);
  }

  useEffect(() => {
    loadMembers().catch(console.error);
  }, []);

  async function handleAddMember(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);

    try {
      await apiRequest("/api/family", {
        method: "POST",
        body: JSON.stringify({ full_name: fullName, email, password }),
      });
      setFullName("");
      setEmail("");
      setPassword("");
      await loadMembers();
    } catch (err) {
      setError(err.message || "Could not add family member.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRemove(memberId) {
    try {
      await apiRequest(`/api/family/${memberId}`, { method: "DELETE" });
      await loadMembers();
    } catch (err) {
      setError(err.message || "Could not remove family member.");
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Add Family Member Form */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-5">
        <div className="mb-4 flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-50 text-violet-600">
            <UserPlus className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-900">Add Family Member</h1>
            <p className="text-xs text-slate-500">
              Create login credentials for someone in your household.
            </p>
          </div>
        </div>

        {error && (
          <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
            {error}
          </div>
        )}

        <form onSubmit={handleAddMember} className="space-y-4">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Full Name *
            </label>
            <input
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Aigerim Akhmetova"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none focus:border-slate-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Email Address *
            </label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="family@example.com"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none focus:border-slate-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Initial Password *
            </label>
            <input
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none focus:border-slate-500"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 py-2.5 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
          >
            <UserPlus className="h-4 w-4" />
            {submitting ? "Adding..." : "Add Member"}
          </button>
        </form>
      </section>

      {/* Household Members List */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-7">
        <div className="mb-4 flex items-center gap-2.5">
          <Users className="h-5 w-5 text-slate-600" />
          <h2 className="text-lg font-bold text-slate-900">
            Household Members ({members.length})
          </h2>
        </div>

        <div className="divide-y divide-slate-100">
          {members.map((member) => (
            <div
              key={member.id}
              className="flex items-center justify-between gap-4 py-3.5"
            >
              <div>
                <div className="flex items-center gap-2">
                  <p className="text-sm font-semibold text-slate-900">
                    {member.full_name}
                  </p>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-semibold capitalize ${
                      member.role === "owner"
                        ? "bg-amber-50 text-amber-700"
                        : "bg-slate-100 text-slate-600"
                    }`}
                  >
                    {member.role}
                  </span>
                  {member.id === currentUser?.id && (
                    <span className="text-[11px] text-emerald-600 font-medium">
                      (You)
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-500">{member.email}</p>
              </div>

              {currentUser?.role === "owner" && member.id !== currentUser?.id && (
                <button
                  type="button"
                  onClick={() => handleRemove(member.id)}
                  className="rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                  aria-label="Remove family member"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
