"""FastAPI entry point for JST Laboratory."""
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .api.admin import system as admin_system, users as admin_users
from .api.algorithms import catalog as algo_catalog, parameters as algo_params
from .api.auth import login as auth_login, profile as auth_profile, register as auth_register
from .api.calculations import formulas as calc_formulas, neurons as calc_neurons, trace as calc_trace, weights as calc_weights
from .api.datasets import columns as ds_columns, preview as ds_preview, upload as ds_upload, validation as ds_validation
from .api.evaluation import classification as eval_cls, clustering as eval_clu, regression as eval_reg
from .api.experiments import cancel as exp_cancel, create as exp_create, execute as exp_execute, status as exp_status
from .api.preprocessing import cleaning as prep_clean, encoding as prep_enc, scaling as prep_scale, splitting as prep_split
from .api.reports import excel as rep_excel, pdf as rep_pdf
from .config import APP_NAME, APP_VERSION, FRONTEND_DIR
from .core.exception_handler import register_exception_handlers
from .core.logging_config import logger
from .core.security import hash_password
from .database.connection import init_database
from .database.repositories.user_repo import UserRepository
from .services.dataset_service import DatasetService
from .services.training_service import TrainingService


def bootstrap_system() -> None:
    init_database()
    user_repo = UserRepository()
    if user_repo.count() == 0:
        user_repo.create("admin", "Administrator", "admin@jstlab.local", hash_password("admin123"), role="admin")
        user_repo.create("peneliti", "Peneliti JST", "peneliti@jstlab.local", hash_password("jst2026"), role="researcher")
    DatasetService().seed_builtin_datasets()
    TrainingService().seed_initial_experiments()
    logger.info("JST Laboratory database & starter experiments siap.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    bootstrap_system()
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

# Include all API routers
for router in [
    auth_login.router,
    auth_register.router,
    auth_profile.router,
    admin_users.router,
    admin_system.router,
    ds_upload.router,
    ds_preview.router,
    ds_columns.router,
    ds_validation.router,
    prep_clean.router,
    prep_enc.router,
    prep_scale.router,
    prep_split.router,
    algo_catalog.router,
    algo_params.router,
    exp_create.router,
    exp_execute.router,
    exp_status.router,
    exp_cancel.router,
    calc_trace.router,
    calc_weights.router,
    calc_neurons.router,
    calc_formulas.router,
    eval_cls.router,
    eval_reg.router,
    eval_clu.router,
    rep_pdf.router,
    rep_excel.router,
]:
    app.include_router(router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "app": APP_NAME, "version": APP_VERSION}


# Mount static frontend assets and folders
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
if (FRONTEND_DIR / "components").exists():
    app.mount("/components", StaticFiles(directory=str(FRONTEND_DIR / "components")), name="components")
if (FRONTEND_DIR / "admin").exists():
    app.mount("/admin", StaticFiles(directory=str(FRONTEND_DIR / "admin"), html=True), name="admin")
if (FRONTEND_DIR / "pages").exists():
    app.mount("/pages", StaticFiles(directory=str(FRONTEND_DIR / "pages"), html=True), name="pages")


@app.get("/")
def root_page():
    dashboard = FRONTEND_DIR / "pages" / "dashboard.html"
    if dashboard.exists():
        return FileResponse(str(dashboard))
    return RedirectResponse(url="/docs")


@app.get("/{page_name}.html")
def serve_named_page(page_name: str):
    candidate = FRONTEND_DIR / "pages" / f"{page_name}.html"
    if candidate.exists():
        return FileResponse(str(candidate))
    return FileResponse(str(FRONTEND_DIR / "pages" / "dashboard.html"))
