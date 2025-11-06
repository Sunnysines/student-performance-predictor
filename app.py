from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import pandas as pd
import numpy as np
from models.predictor import RandomForestPredictor
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'  # Change this to a secure secret key
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///student_performance.db'
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load the ML model
predictor = RandomForestPredictor()

# Database Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    entries = db.relationship('LifestyleEntry', backref='user', lazy=True)

class LifestyleEntry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    sleep_duration = db.Column(db.Float, nullable=False)
    study_hours = db.Column(db.Float, nullable=False)
    stress_level = db.Column(db.Integer, nullable=False)
    extracurricular_hours = db.Column(db.Float, nullable=False)
    social_interaction_hours = db.Column(db.Float, nullable=False)
    physical_activity_hours = db.Column(db.Float, nullable=False)
    performance_score = db.Column(db.Float)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# --- Authentication routes ---
from werkzeug.security import generate_password_hash, check_password_hash

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            flash('Logged in successfully!')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if User.query.filter_by(username=username).first():
            flash('Username already exists.')
            return redirect(url_for('register'))
        hashed_pw = generate_password_hash(password)
        user = User(username=username, password=hashed_pw)
        db.session.add(user)
        db.session.commit()
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully.')
    return redirect(url_for('home'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Fetch recent entries (limit 7) and prepare label/score lists for Chart.js
    entries = LifestyleEntry.query.filter_by(user_id=current_user.id).order_by(LifestyleEntry.date.desc()).limit(7).all()
    # The query returns newest-first; reverse to show oldest->newest on the chart
    entries_rev = list(reversed(entries))
    labels = [e.date.strftime('%Y-%m-%d') for e in entries_rev]
    scores = [float(e.performance_score) if e.performance_score is not None else 0.0 for e in entries_rev]

    return render_template('dashboard.html', entries=entries, labels=labels, scores=scores)

@app.route('/log_entry', methods=['GET', 'POST'])
@login_required
def log_entry():
    if request.method == 'POST':
        entry = LifestyleEntry(
            sleep_duration=float(request.form['sleep_duration']),
            study_hours=float(request.form['study_hours']),
            stress_level=int(request.form['stress_level']),
            extracurricular_hours=float(request.form['extracurricular_hours']),
            social_interaction_hours=float(request.form['social_interaction_hours']),
            physical_activity_hours=float(request.form['physical_activity_hours']),
            user_id=current_user.id
        )
        
        # Predict performance
        features = [
            entry.sleep_duration,
            entry.study_hours,
            entry.stress_level,
            entry.extracurricular_hours,
            entry.social_interaction_hours,
            entry.physical_activity_hours
        ]
        
        prediction = predictor.predict([features])[0]
        entry.performance_score = prediction
        
        db.session.add(entry)
        db.session.commit()
        flash('Entry logged successfully!')
        return redirect(url_for('dashboard'))
    
    return render_template('log_entry.html')

@app.route('/insights')
@login_required
def insights():
    entries = LifestyleEntry.query.filter_by(user_id=current_user.id).all()
    if entries:
        df = pd.DataFrame([{
            'sleep_duration': e.sleep_duration,
            'study_hours': e.study_hours,
            'stress_level': e.stress_level,
            'extracurricular_hours': e.extracurricular_hours,
            'social_interaction_hours': e.social_interaction_hours,
            'physical_activity_hours': e.physical_activity_hours,
            'performance_score': e.performance_score
        } for e in entries])

        correlations = df.corr()['performance_score'].sort_values(ascending=False)
        # Only pass the 6 input features to get_recommendations
        last_features = df.iloc[-1][[
            'sleep_duration',
            'study_hours',
            'stress_level',
            'extracurricular_hours',
            'social_interaction_hours',
            'physical_activity_hours'
        ]]
        recommendations = predictor.get_recommendations(last_features)

        # Convert correlations Series to dictionary, excluding performance_score
        correlations_dict = {
            k: float(v)  # Convert numpy float to Python float
            for k, v in correlations.items()
            if k != 'performance_score'
        }

        return render_template('insights.html', 
                             correlations=correlations_dict,
                             recommendations=recommendations)
    return render_template('insights.html')

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)