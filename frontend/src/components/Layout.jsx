import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Car,
  ClipboardList,
  Home,
  LogOut,
  ScanLine,
  Shield,
  ShieldCheck,
  ShieldOff,
  Users,
} from "lucide-react";
import { apiRequest } from "../api/client";
import AiHelper from "./AiHelper";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: Home, end: true },
  { to: "/plates", label: "Number Plates", icon: Car },
  { to: "/logs", label: "Access Logs", icon: ClipboardList },
  { to: "/test", label: "Test", icon: ScanLine },
  { to: "/family", label: "Family Members", icon: Users },
];

export default function Layout({ user, onUserUpdate, onLogout }) {
  const [toggling2fa, setToggling2fa] = useState(false);

  const global2faEnabled = user?.global_two_factor_enabled !== false;
  const user2faEnabled = Boolean(user?.two_factor_enabled);
  const effective2fa = global2faEnabled && user2faEnabled;

  async function handleToggle2fa() {
    if (!global2faEnabled || toggling2fa) return;
    setToggling2fa(true);
    try {
      const updated = await apiRequest("/api/auth/2fa", {
        method: "PATCH",
        body: JSON.stringify({ enabled: !user2faEnabled }),
      });
      if (onUserUpdate) {
        onUserUpdate(updated);
      }
    } catch (err) {
      console.error("Failed to toggle 2FA:", err);
    } finally {
      setToggling2fa(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur-sm">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-xs">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <span className="block text-sm font-bold text-slate-900">
                Smart Gate
              </span>
              <span className="block text-xs text-slate-500">
                {user?.household_name || "Home Automation"}
              </span>
            </div>
          </div>

          <nav className="hidden items-center gap-1 md:flex">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `flex items-center gap-2 rounded-xl px-3.5 py-2 text-sm font-medium transition ${
                      isActive
                        ? "bg-slate-900 text-white"
                        : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                    }`
                  }
                >
                  <Icon className="h-4 w-4" />
                  {item.label}
                </NavLink>
              );
            })}
          </nav>

          <div className="flex items-center gap-2.5">
            <div className="hidden text-right sm:block">
              <p className="text-xs font-semibold text-slate-800">{user?.full_name}</p>
              <p className="text-[11px] text-slate-500 capitalize">{user?.role}</p>
            </div>
            <button
              type="button"
              onClick={handleToggle2fa}
              disabled={!global2faEnabled || toggling2fa}
              title={
                !global2faEnabled
                  ? "Email 2FA is disabled globally on the server (.env)"
                  : effective2fa
                    ? "Click to disable Email 2FA for your account"
                    : "Click to enable Email 2FA for your account"
              }
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-60 ${
                effective2fa
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                  : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
              }`}
            >
              {effective2fa ? (
                <Shield className="h-3.5 w-3.5" />
              ) : (
                <ShieldOff className="h-3.5 w-3.5" />
              )}
              <span>2FA: {effective2fa ? "On" : "Off"}</span>
            </button>
            <button
              type="button"
              onClick={onLogout}
              className="flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-100 hover:text-slate-900"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out
            </button>
          </div>
        </div>

        {/* Mobile navigation */}
        <nav className="flex gap-1 overflow-x-auto border-t border-slate-100 px-4 py-2 md:hidden">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  `flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    isActive
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:bg-slate-100"
                  }`
                }
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </NavLink>
            );
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        <Outlet />
      </main>

      <AiHelper />
    </div>
  );
}
