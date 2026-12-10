import logging
from typing import Optional

from fastapi import APIRouter, Depends
from google import genai
from google.genai import types

from app.auth import get_current_user
from app.config import settings
from app.models import User
from app.schemas import AssistantChatRequest, AssistantChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/assistant", tags=["assistant"])

SYSTEM_PROMPT = """You are the Smart Gate Assistant, a friendly and concise helper built into the Smart Gate Automation web app (an IoT home gate system for Kazakhstan households).

Your job:
1. Answer basic questions about how the website works.
2. Help the user navigate to the right section.

Website pages:
- Dashboard (`/`): Main administration page. Has the big "Open Gate" button, shows live gate status (Open/Closed), quick summary counts, and recent gate openings.
- Number Plates (`/plates`): Form to register Kazakhstan vehicle license plates (supports 2012+ standard like `123 ABC 02`, corporate `123 AB 02`, pre-2012 `A 553 ZYM`, etc.) with automatic KZ region detection (`01` Astana, `02` Almaty, `17` Shymkent, etc.). Registered active plates will be recognized automatically when the Computer Vision camera service is connected.
- Access Logs (`/logs`): Monitor gate activity—see exact timestamp, who opened the gate, which car/plate was used, and whether it came from the Admin button, CV camera, or GPS.
- Family Members (`/family`): View household members and add a new family member (name, email, password) so they can log in and control the gate too.
- CV Test (`/test`): Upload a car or license plate photo to test Computer Vision recognition and gate access evaluation without storing the image or creating a log entry.

Keep answers short (2-4 sentences), clear, and practical."""


def _infer_navigation(text: str) -> tuple[Optional[str], Optional[str]]:
    """Suggest a single clear navigation target based on the user's question."""
    q = text.lower()
    if any(w in q for w in ["test", "upload", "photo", "image", "camera", "cv", "recogni"]):
        return "/test", "Go to CV Test"
    if any(w in q for w in ["plate", "number", "car", "vehicle", "kazakhstan", "kz", "region"]):
        return "/plates", "Go to Number Plates"
    if any(w in q for w in ["log", "history", "monitor", "who", "when", "time", "access"]):
        return "/logs", "Go to Access Logs"
    if any(w in q for w in ["family", "member", "wife", "husband", "son", "daughter", "add user", "invite"]):
        return "/family", "Go to Family Members"
    if any(w in q for w in ["open", "close", "gate", "button", "dashboard", "home", "admin"]):
        return "/", "Go to Dashboard"
    return None, None


def _fallback_reply(message: str) -> str:
    """Provide helpful built-in guidance if Gemini API key is not configured or unreachable."""
    q = message.lower()
    if any(w in q for w in ["test", "upload", "photo", "image", "camera", "cv", "recogni"]):
        return (
            "Open the CV Test page (/test) to upload a photo of a car or license plate. "
            "The backend forwards it to the Computer Vision service without storing anything and tells you whether access would be granted."
        )
    if any(w in q for w in ["plate", "car", "vehicle", "kz", "kazakhstan"]):
        return (
            "You can add Kazakhstan car plates on the Number Plates page. "
            "Enter formats like '123 ABC 02', '123 AB 02', or 'A 553 ZYM'—the region (e.g., 02 Almaty, 01 Astana) "
            "is detected automatically and saved for future CV camera recognition."
        )
    if any(w in q for w in ["log", "history", "who", "when", "monitor"]):
        return (
            "Open the Access Logs page to monitor every gate opening. "
            "It shows who triggered the gate, which car plate was used, the trigger method, and the exact timestamp."
        )
    if any(w in q for w in ["family", "member", "add", "share"]):
        return (
            "Go to the Family Members page to add a relative. "
            "Enter their name, email, and password—they can immediately sign in with those credentials and manage the gate."
        )
    if any(w in q for w in ["open", "gate", "button", "close"]):
        return (
            "On the main Dashboard page, click the green 'Open Gate' button to open your gate right away. "
            "You can also optionally pick which car is entering so it gets recorded in the Access Logs."
        )
    return (
        "Hi! I can help you navigate the Smart Gate app: use Dashboard to open the gate, "
        "Number Plates to register Kazakhstan car plates, Access Logs to see who opened the gate and when, "
        "and Family Members to add household accounts."
    )


@router.post("/chat", response_model=AssistantChatResponse)
def chat_with_assistant(
    payload: AssistantChatRequest,
    current_user: User = Depends(get_current_user),
):
    """Answer website & navigation questions using Gemini 3.5 Flash-Lite (with safe fallback)."""
    suggested_route, suggested_label = _infer_navigation(payload.message)

    if not settings.GEMINI_API_KEY:
        return AssistantChatResponse(
            reply=_fallback_reply(payload.message),
            suggested_route=suggested_route,
            suggested_label=suggested_label,
            model_used="local-helper (set GEMINI_API_KEY for Gemini)",
        )

    try:
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        history_lines = []
        for item in payload.history[-6:]:
            prefix = "User" if item.role == "user" else "Assistant"
            history_lines.append(f"{prefix}: {item.text}")
        history_block = "\n".join(history_lines)

        prompt = (
            f"Current page: {payload.current_page}\n"
            f"User name: {current_user.full_name} (role: {current_user.role})\n"
        )
        if history_block:
            prompt += f"\nRecent conversation:\n{history_block}\n"
        prompt += f"\nUser question: {payload.message}"

        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                max_output_tokens=250,
            ),
        )
        reply_text = (response.text or "").strip() or _fallback_reply(payload.message)
        return AssistantChatResponse(
            reply=reply_text,
            suggested_route=suggested_route,
            suggested_label=suggested_label,
            model_used=settings.GEMINI_MODEL,
        )
    except Exception as exc:
        logger.warning("Gemini API call failed, using fallback helper: %s", exc)
        return AssistantChatResponse(
            reply=_fallback_reply(payload.message),
            suggested_route=suggested_route,
            suggested_label=suggested_label,
            model_used="local-fallback",
        )
