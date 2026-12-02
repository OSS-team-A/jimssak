from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.addresses import router as addresses_router
from .api.analysis_worker import comparison_router as comparison_worker_router
from .api.analysis_worker import router as analysis_worker_router
from .api.auth import router as auth_router
from .api.comparison import router as comparison_router
from .api.estimates import router as estimates_router
from .api.inventory import router as inventory_router
from .api.move_chat import router as move_chat_router
from .api.moves import router as moves_router
from .api.offers import router as offers_router
from .api.routes import router
from .api.vendor_internal import router as vendor_internal_router
from .config import Settings
from .db import Database
from .services.address_search import JusoAddressSearch
from .services.analysis import AnalysisStore
from .services.auth import AuthStore
from .services.building_register import HubBuildingRegister
from .services.calendar import KasiCalendar
from .services.comparison import ComparisonStore
from .services.contracts import ContractStore
from .services.media import MediaStorage
from .services.move_chat import MoveChat
from .services.moves import MoveStore
from .services.offers import OfferStore
from .services.route import KakaoRouter
from .services.snapshots import SnapshotCapture


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.database_url)
        db.open()
        try:
            db.initialize()
        except BaseException:
            db.close()
            raise
        app.state.db = db
        app.state.auth_store = AuthStore(
            db, settings.auth_session_ttl_seconds, settings.auth_refresh_ttl_seconds
        )
        app.state.move_store = MoveStore(db, settings.guest_move_ttl_seconds)
        app.state.media_storage = MediaStorage(settings.media_dir, settings.media_max_bytes)
        app.state.snapshot_capture = SnapshotCapture()
        app.state.analysis_store = AnalysisStore(
            db, settings.analysis_timeout_seconds, settings.analysis_demo_seconds
        )
        app.state.comparison_store = ComparisonStore(
            db, settings.analysis_timeout_seconds, settings.analysis_demo_seconds
        )
        app.state.offer_store = OfferStore(
            db, settings.offer_request_hours, settings.offers_demo_seconds
        )
        app.state.offers_demo = settings.offers_demo
        app.state.contract_store = ContractStore(db)
        if settings.offers_demo:
            app.state.offer_store.ensure_demo_vendors()
        vendor_key = settings.vendor_api_key
        app.state.vendor_api_key = vendor_key.get_secret_value() if vendor_key else None
        app.state.analysis_demo = settings.analysis_demo
        app.state.move_chat = MoveChat(settings)
        worker_key = settings.analysis_worker_key
        app.state.analysis_worker_key = worker_key.get_secret_value() if worker_key else None
        key = settings.address_search_api_key
        app.state.address_search = JusoAddressSearch(
            settings.address_search_url,
            key.get_secret_value() if key else None,
            settings.external_api_timeout_seconds,
        )
        data_key = settings.data_go_kr_service_key
        app.state.building_register = HubBuildingRegister(
            settings.building_register_url,
            data_key.get_secret_value() if data_key else None,
            settings.building_register_request_timeout_seconds,
            settings.building_lookup_budget_seconds,
        )
        kakao_key = settings.kakao_rest_api_key
        app.state.router = KakaoRouter(
            settings.kakao_geocode_url,
            settings.kakao_directions_url,
            kakao_key.get_secret_value() if kakao_key else None,
            settings.external_api_timeout_seconds,
            settings.route_lookup_budget_seconds,
        )
        app.state.calendar = KasiCalendar(
            settings.kasi_holiday_url,
            settings.kasi_lunar_url,
            data_key.get_secret_value() if data_key else None,
            settings.calendar_request_timeout_seconds,
            settings.calendar_lookup_budget_seconds,
        )
        try:
            yield
        finally:
            db.close()

    app = FastAPI(title="짐싹 API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        # Idempotency-Key: sent by the browser when requesting vendor offers.
        allow_headers=["Content-Type", "Authorization", "X-Guest-Token", "Idempotency-Key"],
    )

    app.include_router(router)
    app.include_router(auth_router)
    app.include_router(moves_router)
    app.include_router(estimates_router)
    app.include_router(inventory_router)
    app.include_router(comparison_router)
    app.include_router(offers_router)
    app.include_router(vendor_internal_router)
    app.include_router(move_chat_router)
    app.include_router(addresses_router)
    app.include_router(analysis_worker_router)
    app.include_router(comparison_worker_router)
    return app


app = create_app()
