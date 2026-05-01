import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

class Config:
    # ── Security ──────────────────────────────────────────────────────
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-change-in-production')

    # ── Database ──────────────────────────────────────────────────────
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        'DATABASE_URL',
        f'sqlite:///{BASE_DIR / "plant_disease.db"}'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ── File uploads ──────────────────────────────────────────────────
    UPLOAD_FOLDER    = BASE_DIR / 'static' / 'uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB max upload
    ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

    # ── ML Model ──────────────────────────────────────────────────────
    MODEL_PATH    = Path(os.environ.get(
        'MODEL_PATH',
        str(Path.home() / 'plant_disease_project' / 'models' / 'plant_disease_model.keras')
    ))
    LABEL_MAPS_PATH = Path(os.environ.get(
        'LABEL_MAPS_PATH',
        str(Path.home() / 'plant_disease_project' / 'label_maps.json')
    ))

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False

config = {
    'development' : DevelopmentConfig,
    'production'  : ProductionConfig,
    'default'     : DevelopmentConfig,
}
