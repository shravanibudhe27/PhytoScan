import os
import uuid
from pathlib import Path
from datetime import datetime
from functools import wraps

from flask import (Flask, render_template, request, redirect,
                   url_for, flash, session, send_file, jsonify)
from flask_login import (LoginManager, login_user, logout_user,
                         login_required, current_user)
from werkzeug.utils import secure_filename

from config   import config
from models   import db, User, Prediction
from predictor import PlantPredictor

# ── App factory ───────────────────────────────────────────────────────
def create_app(env='default'):
    app = Flask(__name__)
    app.config.from_object(config[env])

    # Ensure upload folder exists
    app.config['UPLOAD_FOLDER'].mkdir(parents=True, exist_ok=True)

    # Init extensions
    db.init_app(app)

    login_manager = LoginManager(app)
    login_manager.login_view    = 'auth.login'
    login_manager.login_message = 'Please log in to access this page.'
    login_manager.login_message_category = 'warning'

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # Load ML model once
    predictor = PlantPredictor(
        app.config['MODEL_PATH'],
        app.config['LABEL_MAPS_PATH']
    )
    app.predictor = predictor

    # Create tables
    with app.app_context():
        db.create_all()

    # Register blueprints
    from routes.auth    import auth_bp
    from routes.main    import main_bp
    from routes.predict import predict_bp
    from routes.history import history_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(history_bp)

    return app


app = create_app(os.environ.get('FLASK_ENV', 'development'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
