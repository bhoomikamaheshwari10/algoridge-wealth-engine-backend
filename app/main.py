from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.database import models  # noqa: F401  (registers tables)
from app.database.connection import Base, engine
from app.modules.module4_portfolio_monitoring.routes import router as module4_router
from app.modules.module1_investor_profiling.routes import router as module1_router
from app.modules.module2_market_analysis.routes import router as module2_router
from app.modules.module2_market_analysis.error_handlers import register_error_handlers
from app.modules.module3_portfolio_optimization.routes import router as module3_router
from app.modules.module2_market_analysis.services.registry import warm_provider_caches
from app.modules.module5_ai_explanations.routes import router as module5_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    warm_provider_caches()
    yield


app = FastAPI(title="AlgoRidge Wealth Engine API", version="0.1.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])

app.include_router(module1_router)
app.include_router(module2_router)
register_error_handlers(app)
app.include_router(module3_router)
app.include_router(module4_router)
app.include_router(module5_router)

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}