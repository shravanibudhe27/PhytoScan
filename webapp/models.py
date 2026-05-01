from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
import bcrypt
import json

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = 'users'

    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(80),  unique=True, nullable=False)
    email      = db.Column(db.String(120), unique=True, nullable=False)
    password   = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationship — one user has many predictions
    predictions = db.relationship('Prediction', backref='user',
                                   lazy=True, cascade='all, delete-orphan')

    def set_password(self, plain_password):
        self.password = bcrypt.hashpw(
            plain_password.encode('utf-8'),
            bcrypt.gensalt()
        ).decode('utf-8')

    def check_password(self, plain_password):
        return bcrypt.checkpw(
            plain_password.encode('utf-8'),
            self.password.encode('utf-8')
        )

    @property
    def scan_count(self):
        return len(self.predictions)

    def __repr__(self):
        return f'<User {self.username}>'


class Prediction(db.Model):
    __tablename__ = 'predictions'

    id             = db.Column(db.Integer, primary_key=True)
    user_id        = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)

    # Image
    image_filename = db.Column(db.String(200), nullable=False)

    # CNN results
    species            = db.Column(db.String(50),  nullable=False)
    species_confidence = db.Column(db.Float,        nullable=False)
    disease            = db.Column(db.String(50),  nullable=False)
    disease_confidence = db.Column(db.Float,        nullable=False)

    # Severity
    severity     = db.Column(db.String(20), nullable=False)
    infected_pct = db.Column(db.Float,      nullable=False)

    # Knowledge base
    cause     = db.Column(db.Text, nullable=False)
    symptoms  = db.Column(db.Text, nullable=False)
    treatment = db.Column(db.Text, nullable=False)   # JSON list stored as string

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_treatment(self, treatment_list):
        self.treatment = json.dumps(treatment_list)

    def get_treatment(self):
        return json.loads(self.treatment)

    @property
    def severity_color(self):
        return {
            'None'    : 'green',
            'Mild'    : 'green',
            'Moderate': 'yellow',
            'Severe'  : 'red',
            'Critical': 'red',
        }.get(self.severity, 'gray')

    @property
    def severity_badge(self):
        return {
            'None'    : 'bg-green-100 text-green-800',
            'Mild'    : 'bg-green-100 text-green-800',
            'Moderate': 'bg-yellow-100 text-yellow-800',
            'Severe'  : 'bg-red-100 text-red-800',
            'Critical': 'bg-red-200 text-red-900',
        }.get(self.severity, 'bg-gray-100 text-gray-800')

    @property
    def is_healthy(self):
        return self.disease == 'Healthy'

    def __repr__(self):
        return f'<Prediction {self.species} - {self.disease}>'
