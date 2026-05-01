import uuid
from pathlib import Path
from flask import (Blueprint, render_template, request,
                   redirect, url_for, flash, current_app)
from flask_login import login_required, current_user
from models import db, Prediction

predict_bp = Blueprint('predict', __name__)

ALLOWED = {'jpg', 'jpeg', 'png'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED

@predict_bp.route('/predict', methods=['GET'])
@login_required
def predict_page():
    return render_template('predict.html')

@predict_bp.route('/predict', methods=['POST'])
@login_required
def predict_upload():
    if 'leaf_image' not in request.files:
        flash('No file selected.', 'danger')
        return redirect(url_for('predict.predict_page'))

    file = request.files['leaf_image']
    if file.filename == '':
        flash('No file selected.', 'danger')
        return redirect(url_for('predict.predict_page'))

    if not allowed_file(file.filename):
        flash('Only JPG and PNG images are allowed.', 'danger')
        return redirect(url_for('predict.predict_page'))

    # Save with unique filename
    ext      = file.filename.rsplit('.', 1)[1].lower()
    filename = f'{uuid.uuid4().hex}.{ext}'
    save_path = current_app.config['UPLOAD_FOLDER'] / filename
    file.save(save_path)

    # Run prediction
    try:
        result = current_app.predictor.predict(save_path)
    except Exception as e:
        flash(f'Prediction failed: {str(e)}', 'danger')
        save_path.unlink(missing_ok=True)
        return redirect(url_for('predict.predict_page'))

    # Save to database
    pred = Prediction(
        user_id            = current_user.id,
        image_filename     = filename,
        species            = result['species'],
        species_confidence = result['species_confidence'],
        disease            = result['disease'],
        disease_confidence = result['disease_confidence'],
        severity           = result['severity'],
        infected_pct       = result['infected_pct'],
        cause              = result['cause'],
        symptoms           = result['symptoms'],
    )
    pred.set_treatment(result['treatment'])
    db.session.add(pred)
    db.session.commit()

    return redirect(url_for('predict.result', pred_id=pred.id))

@predict_bp.route('/result/<int:pred_id>')
@login_required
def result(pred_id):
    pred = Prediction.query.filter_by(
        id=pred_id, user_id=current_user.id
    ).first_or_404()
    return render_template('result.html', pred=pred,
                           treatment=pred.get_treatment())
