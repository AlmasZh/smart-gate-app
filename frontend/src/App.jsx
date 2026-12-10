import { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { apiRequest, getToken, setToken } from "./api/client";
import Layout from "./components/Layout";
import AuthPage from "./pages/AuthPage";
import DashboardPage from "./pages/DashboardPage";
import FamilyPage from "./pages/FamilyPage";
import LogsPage from "./pages/LogsPage";
import PlatesPage from "./pages/PlatesPage";
import TestPage from "./pages/TestPage";

export default function App() {
  const [user, setUser] = useState(null);
  const [checkingAuth, setCheckingAuth] = useState(true);

  useEffect(() => {
    const token = getToken();
    if (!token) {
      setCheckingAuth(false);
      return;
    }

    apiRequest("/api/auth/me")
      .then((profile) => setUser(profile))
      .catch(() => setToken(null))
      .finally(() => setCheckingAuth(false));
  }, []);

  function handleLogout() {
    setToken(null);
    setUser(null);
  }

  if (checkingAuth) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-sm text-slate-500">
        Loading Smart Gate...
      </div>
    );
  }

  if (!user) {
    return <AuthPage onAuthSuccess={setUser} />;
  }

  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout user={user} onUserUpdate={setUser} onLogout={handleLogout} />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/plates" element={<PlatesPage />} />
          <Route path="/logs" element={<LogsPage />} />
          <Route path="/test" element={<TestPage />} />
          <Route path="/family" element={<FamilyPage currentUser={user} />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
