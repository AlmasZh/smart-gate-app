from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import inspect, text

from app.config import settings
from app.database import Base, engine
from app.routers import assistant, auth, family, gate, gps, logs, plates


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure database tables and additive columns exist on startup."""
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    if "users" in inspector.get_table_names():
        user_columns = {col["name"] for col in inspector.get_columns("users")}
        if "two_factor_enabled" not in user_columns:
            with engine.begin() as conn:
                conn.execute(
                    text("ALTER TABLE users ADD COLUMN two_factor_enabled BOOLEAN NOT NULL DEFAULT TRUE")
                )
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="Backend API for IoT Smart Gate Automation System (ready for CV & GPS integration).",
    lifespan=lifespan,
)

origins = [origin.strip() for origin in settings.CORS_ORIGINS.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(plates.router)
app.include_router(gate.router)
app.include_router(gps.router)
app.include_router(logs.router)
app.include_router(family.router)
app.include_router(assistant.router)


@app.get("/api/health", tags=["health"])
def health_check():
    """Simple health probe for Docker and monitoring."""
    return {"status": "ok", "service": "smart-gate-backend"}
