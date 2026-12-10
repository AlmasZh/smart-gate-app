import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, Bot, Send, Sparkles, X } from "lucide-react";
import { apiRequest } from "../api/client";

const QUICK_QUESTIONS = [
  "How do I add a Kazakhstan car plate?",
  "Where can I see who opened the gate?",
  "How do I add a family member?",
];

export default function AiHelper() {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hi! I'm your Gemini 3.5 Flash-Lite gate helper. Ask me how to use the site or where to find any feature.",
      suggestedRoute: null,
      suggestedLabel: null,
    },
  ]);

  const navigate = useNavigate();
  const location = useLocation();

  async function sendMessage(textToSend) {
    const trimmed = (textToSend || input).trim();
    if (!trimmed || loading) return;

    const userMsg = { role: "user", text: trimmed };
    const nextMessages = [...messages, userMsg];
    setMessages(nextMessages);
    setInput("");
    setLoading(true);

    try {
      const history = nextMessages.slice(-6).map((m) => ({
        role: m.role,
        text: m.text,
      }));
      const res = await apiRequest("/api/assistant/chat", {
        method: "POST",
        body: JSON.stringify({
          message: trimmed,
          current_page: location.pathname,
          history,
        }),
      });

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: res.reply,
          suggestedRoute: res.suggested_route,
          suggestedLabel: res.suggested_label,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: err.message || "Sorry, I could not reach the assistant right now.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="fixed right-5 bottom-5 z-50">
      {open ? (
        <div className="flex h-[460px] w-[350px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
          {/* Header */}
          <div className="flex items-center justify-between bg-slate-900 px-4 py-3 text-white">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-300">
                <Sparkles className="h-4 w-4" />
              </div>
              <div>
                <p className="text-sm font-semibold leading-tight">AI Gate Helper</p>
                <p className="text-[11px] text-slate-300">Gemini 3.5 Flash-Lite</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded-lg p-1 text-slate-300 transition hover:bg-slate-800 hover:text-white"
              aria-label="Close helper"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Messages */}
          <div className="flex-1 space-y-3 overflow-y-auto bg-slate-50 p-3.5">
            {messages.map((msg, idx) => (
              <div
                key={idx}
                className={`flex flex-col ${
                  msg.role === "user" ? "items-end" : "items-start"
                }`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${
                    msg.role === "user"
                      ? "bg-slate-900 text-white"
                      : "border border-slate-200 bg-white text-slate-700 shadow-2xs"
                  }`}
                >
                  {msg.text}
                </div>
                {msg.suggestedRoute && (
                  <button
                    type="button"
                    onClick={() => {
                      navigate(msg.suggestedRoute);
                    }}
                    className="mt-1.5 inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 transition hover:bg-emerald-100"
                  >
                    {msg.suggestedLabel || "Open page"}
                    <ArrowRight className="h-3 w-3" />
                  </button>
                )}
              </div>
            ))}

            {loading && (
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <Bot className="h-3.5 w-3.5 animate-pulse" />
                Thinking...
              </div>
            )}
          </div>

          {/* Quick prompts */}
          {messages.length <= 2 && (
            <div className="flex flex-wrap gap-1.5 border-t border-slate-100 bg-white px-3 py-2">
              {QUICK_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => sendMessage(q)}
                  className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-600 transition hover:border-slate-300 hover:bg-slate-100"
                >
                  {q}
                </button>
              ))}
            </div>
          )}

          {/* Input */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
            className="flex items-center gap-2 border-t border-slate-200 bg-white p-2.5"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about plates, logs, family..."
              className="flex-1 rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-slate-400"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-white transition hover:bg-slate-800 disabled:opacity-40"
              aria-label="Send message"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="flex items-center gap-2 rounded-full bg-slate-900 px-4 py-3 text-sm font-medium text-white shadow-lg transition hover:bg-slate-800"
        >
          <Sparkles className="h-4 w-4 text-emerald-400" />
          <span>AI Helper</span>
        </button>
      )}
    </div>
  );
}
