from flask import Blueprint, render_template
from flask_login import login_required, current_user
from models import Prediction
from sqlalchemy import func

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def index():
    return render_template('index.html')

@main_bp.route('/dashboard')
@login_required
def dashboard():
    # Stats for current user
    total_scans   = Prediction.query.filter_by(user_id=current_user.id).count()
    recent_scans  = (Prediction.query
                     .filter_by(user_id=current_user.id)
                     .order_by(Prediction.created_at.desc())
                     .limit(5).all())

    # Most common disease found
    top_disease = (db.session.query(Prediction.disease, func.count(Prediction.disease).label('cnt'))
                   .filter_by(user_id=current_user.id)
                   .group_by(Prediction.disease)
                   .order_by(func.count(Prediction.disease).desc())
                   .first())

    # Disease breakdown counts
    disease_counts = (db.session.query(Prediction.disease, func.count(Prediction.disease).label('cnt'))
                      .filter_by(user_id=current_user.id)
                      .group_by(Prediction.disease)
                      .all())

    healthy_count  = sum(c.cnt for c in disease_counts if c.disease == 'Healthy')
    diseased_count = total_scans - healthy_count

    return render_template('dashboard.html',
        total_scans   = total_scans,
        recent_scans  = recent_scans,
        top_disease   = top_disease.disease if top_disease else 'N/A',
        healthy_count = healthy_count,
        diseased_count= diseased_count,
        disease_counts= disease_counts,
    )

# Import db here to avoid circular import
from models import db
