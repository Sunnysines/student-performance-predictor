from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import pandas as pd
import numpy as np
from models.dual_predictor import DualPredictor
from datetime import datetime, timedelta
import json
import sqlite3
from werkzeug.utils import secure_filename
import io
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'  # Change this to a secure secret key
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///student_performance.db'

# Initialize Flask app
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load the ML model
predictor = DualPredictor()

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
    journal_entry = db.Column(db.Text)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    position = db.Column(db.Integer, default=None)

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

@app.route('/delete_entries', methods=['POST'])
@login_required
def delete_entries():
    entry_ids = request.form.getlist('entry_ids')
    if entry_ids:
        try:
            # Delete selected entries
            LifestyleEntry.query.filter(
                LifestyleEntry.id.in_(entry_ids),
                LifestyleEntry.user_id == current_user.id
            ).delete(synchronize_session=False)
            db.session.commit()
            flash('Selected entries have been deleted.')
        except Exception as e:
            db.session.rollback()
            flash('Error deleting entries: ' + str(e))
    return redirect(url_for('dashboard'))


@app.route('/move_entry', methods=['POST'])
@login_required
def move_entry():
    entry_id = request.form.get('entry_id')
    direction = request.form.get('direction')
    
    if not entry_id or direction not in ('up', 'down'):
        flash('Invalid move request', 'error')
        return redirect(url_for('dashboard'))
    
    try:
        # Get all entries for the current user, ordered by date
        entries = LifestyleEntry.query.filter_by(
            user_id=current_user.id
        ).order_by(LifestyleEntry.date.desc()).all()
        
        # Find the current entry and its index
        current_entry = None
        current_idx = None
        for idx, entry in enumerate(entries):
            if str(entry.id) == str(entry_id):
                current_entry = entry
                current_idx = idx
                break
        
        if current_entry is None:
            flash('Entry not found', 'error')
            return redirect(url_for('dashboard'))
        
        # Calculate swap index based on direction
        swap_idx = current_idx - 1 if direction == 'up' else current_idx + 1
        
        # Check if move is possible
        if swap_idx >= 0 and swap_idx < len(entries):
            # Swap dates to change position
            current_date = current_entry.date
            current_entry.date = entries[swap_idx].date
            entries[swap_idx].date = current_date
            db.session.commit()
            flash('Entry moved successfully', 'success')
        else:
            flash('Cannot move entry further', 'warning')
            
    except Exception as e:
        db.session.rollback()
        flash(f'Error moving entry: {str(e)}', 'error')
        
    return redirect(url_for('dashboard'))

@app.route('/get_performance_data')
@login_required
def get_performance_data():
    time_range = request.args.get('range', 'week')
    
    # Build query based on time range
    query = LifestyleEntry.query.filter_by(user_id=current_user.id)
    
    if time_range == 'day':
        query = query.filter(LifestyleEntry.date >= datetime.now().date())
    elif time_range == 'week':
        query = query.filter(LifestyleEntry.date >= datetime.now() - timedelta(days=7))
    elif time_range == 'month':
        query = query.filter(LifestyleEntry.date >= datetime.now() - timedelta(days=30))
    
    entries = (query.order_by(LifestyleEntry.date.desc()).all())
    
    entries_rev = list(reversed(entries))
    
    # Prepare performance data
    data = {
        'labels': [e.date.strftime('%Y-%m-%d') for e in entries_rev],
        'scores': [float(e.performance_score) if e.performance_score is not None else 0.0 
                  for e in entries_rev],
        'details': [{
            'date': e.date.strftime('%Y-%m-%d'),
            'score': float(e.performance_score) if e.performance_score is not None else 0.0,
            'sleep_duration': e.sleep_duration,
            'study_hours': e.study_hours,
            'stress_level': e.stress_level,
            'extracurricular_hours': e.extracurricular_hours,
            'social_interaction_hours': e.social_interaction_hours,
            'physical_activity_hours': e.physical_activity_hours
        } for e in entries_rev]
    }
    
    # Calculate trends
    if len(entries) > 1:
        df = pd.DataFrame([{
            'sleep_duration': e.sleep_duration,
            'study_hours': e.study_hours,
            'stress_level': e.stress_level,
            'extracurricular_hours': e.extracurricular_hours,
            'social_interaction_hours': e.social_interaction_hours,
            'physical_activity_hours': e.physical_activity_hours,
            'performance_score': e.performance_score,
        } for e in entries])
        
        trends = analyze_trends(df)
        data['trends'] = trends
        
        # Calculate performance change
        first_score = data['scores'][0] if data['scores'] else 0
        last_score = data['scores'][-1] if data['scores'] else 0
        data['performance_change'] = {
            'absolute': round(last_score - first_score, 2),
            'percentage': round(((last_score - first_score) / first_score * 100) if first_score != 0 else 0, 2)
        }
    
    return jsonify(data)

@app.route('/dashboard')
@login_required
def dashboard():
    try:
        # Fetch all entries, ordered by date
        entries = (LifestyleEntry.query
                  .filter_by(user_id=current_user.id)
                  .order_by(LifestyleEntry.date.desc())
                  .all())
        
        # Get data for the performance chart (last 7 days)
        entries_for_chart = entries[:7]  # Only show last 7 days in chart
        entries_rev = list(reversed(entries_for_chart))
        
        labels = [e.date.strftime('%Y-%m-%d') for e in entries_rev]
        scores = [float(e.performance_score) if e.performance_score is not None else 0.0 for e in entries_rev]
        
        # Calculate trend information
        if entries_for_chart:
            latest_score = entries_for_chart[0].performance_score
            avg_7day = sum(e.performance_score for e in entries_for_chart) / len(entries_for_chart)
            
            if len(entries_for_chart) > 1:
                prev_score = entries_for_chart[1].performance_score
                daily_change = latest_score - prev_score
                daily_change_pct = (daily_change / prev_score * 100) if prev_score != 0 else 0
                
                if daily_change > 0:
                    flash(f'Your performance increased by {abs(daily_change_pct):.1f}% since yesterday!', 'success')
                elif daily_change < 0:
                    flash(f'Your performance decreased by {abs(daily_change_pct):.1f}% since yesterday.', 'warning')
            
            flash(f'Current: {latest_score:.1f}% (7-day average: {avg_7day:.1f}%)', 'info')
        
        return render_template('dashboard.html', 
                             entries=entries,
                             labels=labels,
                             scores=scores)
        
    except Exception as e:
        flash(f'Error loading dashboard: {str(e)}', 'error')
        return render_template('dashboard.html', entries=[], labels=[], scores=[])

@app.route('/log_entry', methods=['GET', 'POST'])
@login_required
def log_entry():
    if request.method == 'GET':
        return render_template('log_entry.html', today_date=datetime.now().strftime('%Y-%m-%d'))
    
    if request.method == 'POST':
        # Convert time inputs to hours
        study_hours = time_str_to_hours(request.form['study_hours'])
        extracurricular_hours = time_str_to_hours(request.form['extracurricular_hours'])
        social_interaction_hours = time_str_to_hours(request.form['social_interaction_hours'])
        physical_activity_hours = time_str_to_hours(request.form['physical_activity_hours'])
        
        # Parse entry date
        entry_date = datetime.strptime(request.form['entry_date'], '%Y-%m-%d')
        
        entry = LifestyleEntry(
            date=entry_date,
            sleep_duration=float(request.form['sleep_duration']),
            study_hours=study_hours,
            stress_level=int(request.form['stress_level']),
            extracurricular_hours=extracurricular_hours,
            social_interaction_hours=social_interaction_hours,
            physical_activity_hours=physical_activity_hours,
            journal_entry=request.form.get('journal'),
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
        # Add the new entry to the model training data (online learning via retrain)
        try:
            X_new = pd.DataFrame([{
                'sleep_duration': entry.sleep_duration,
                'study_hours': entry.study_hours,
                'stress_level': entry.stress_level,
                'extracurricular_hours': entry.extracurricular_hours,
                'social_interaction_hours': entry.social_interaction_hours,
                'physical_activity_hours': entry.physical_activity_hours
            }])
            y_new = pd.Series([entry.performance_score])
            predictor.train(X_new, y_new)
        except Exception:
            pass
        flash('Entry logged successfully!')
        return redirect(url_for('dashboard'))
    
    return render_template('log_entry.html')

def analyze_stress_symptoms(level):
    """Get stress symptoms and management tips based on stress level"""
    symptoms = {
        (1,3): ["Minimal tension", "Normal daily pressure", "Generally relaxed"],
        (4,6): ["Muscle tension", "Occasional anxiety", "Difficulty concentrating"],
        (7,8): ["Frequent headaches", "Sleep disturbance", "Irritability"],
        (9,10): ["Physical exhaustion", "Constant anxiety", "Inability to focus"]
    }
    
    for range_key, desc in symptoms.items():
        if range_key[0] <= level <= range_key[1]:
            return desc
    return symptoms[(1,3)]  # fallback to minimal

def get_cause_effect(factor, correlation):
    """Generate cause and effect analysis for a factor"""
    factor = factor.replace('_', ' ').title()
    impact = "positive" if correlation > 0 else "negative"
    strength = abs(correlation)
    
    analyses = {
        'Sleep Duration': {
            'causes': [
                "Quality REM sleep cycles",
                "Mental recovery and consolidation",
                "Physical rest and repair"
            ],
            'effects': [
                "Better focus and attention",
                "Improved memory retention",
                "Enhanced cognitive function"
            ]
        },
        'Study Hours': {
            'causes': [
                "Active learning engagement",
                "Practice and repetition",
                "Knowledge building"
            ],
            'effects': [
                "Better subject understanding",
                "Improved test preparation",
                "Stronger foundational knowledge"
            ]
        },
        'Stress Level': {
            'causes': [
                "Academic pressure",
                "Time management issues",
                "Personal/social challenges"
            ],
            'effects': [
                "Reduced concentration",
                "Memory interference",
                "Physical symptoms affecting study"
            ]
        },
        'Extracurricular Hours': {
            'causes': [
                "Skill development",
                "Leadership opportunities",
                "Creative expression"
            ],
            'effects': [
                "Time management skills",
                "Balanced lifestyle",
                "Practical application of knowledge"
            ]
        },
        'Social Interaction Hours': {
            'causes': [
                "Peer learning",
                "Emotional support",
                "Communication practice"
            ],
            'effects': [
                "Reduced isolation stress",
                "Different perspectives on topics",
                "Better emotional well-being"
            ]
        },
        'Physical Activity Hours': {
            'causes': [
                "Improved blood flow",
                "Stress release",
                "Regular exercise routine"
            ],
            'effects': [
                "Better brain oxygenation",
                "Improved mood and focus",
                "Enhanced energy levels"
            ]
        }
    }
    
    factor_analysis = analyses.get(factor, {
        'causes': ["Various influences", "Multiple factors", "Different conditions"],
        'effects': ["Different outcomes", "Various results", "Multiple effects"]
    })
    
    impact_desc = ""
    if strength > 0.7:
        impact_desc = "Strong"
    elif strength > 0.4:
        impact_desc = "Moderate"
    else:
        impact_desc = "Mild"
    
    return f"""
    {impact_desc} {impact} impact on performance
    
    Key Influences:
    - {' '.join(factor_analysis['causes'][:2])}
    
    Main Effects:
    - {' '.join(factor_analysis['effects'][:2])}
    """

@app.route('/insights')
@login_required
def insights():
    time_range = request.args.get('range', 'week')
    entries_query = LifestyleEntry.query.filter_by(user_id=current_user.id)
    
    # Apply time filter
    if time_range == 'day':
        entries_query = entries_query.filter(
            LifestyleEntry.date >= datetime.utcnow().date()
        )
    elif time_range == 'week':
        entries_query = entries_query.filter(
            LifestyleEntry.date >= (datetime.utcnow() - timedelta(days=7))
        )
    elif time_range == 'month':
        entries_query = entries_query.filter(
            LifestyleEntry.date >= (datetime.utcnow() - timedelta(days=30))
        )
    
    entries = entries_query.all()
    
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

        # Add stress symptoms if stress level is concerning
        if last_features['stress_level'] > 6:
            stress_symptoms = analyze_stress_symptoms(last_features['stress_level'])
            recommendations.append(f"Current stress symptoms may include: {', '.join(stress_symptoms)}")
            recommendations.append("Consider stress management techniques or consulting student support services.")

        # Convert correlations Series to dictionary, excluding performance_score
        correlations_dict = {}
        for k, v in correlations.items():
            if k == 'performance_score':
                continue
            try:
                val = float(v)
                if np.isnan(val):
                    val = 0.0
            except Exception:
                val = 0.0
            correlations_dict[k] = val

        # If all correlations are zero (insufficient data), prepare a gentle note
        if all(v == 0.0 for v in correlations_dict.values()):
            recommendations.append('Not enough varied data to compute reliable correlations. Log more entries or import a richer dataset for better insights.')

        # Analyze journal entries for sentiment if available
        try:
            journal_entries = [e.journal_entry for e in entries if e.journal_entry]
            if journal_entries:
                # Simple sentiment analysis based on keywords
                positive_words = ['happy', 'good', 'great', 'excited', 'productive']
                negative_words = ['tired', 'stressed', 'worried', 'anxious', 'overwhelmed']

                total_pos = sum(any(word in entry.lower() for word in positive_words) for entry in journal_entries)
                total_neg = sum(any(word in entry.lower() for word in negative_words) for entry in journal_entries)

                if total_pos + total_neg > 0:
                    sentiment_ratio = total_pos / (total_pos + total_neg)
                    if sentiment_ratio < 0.4:
                        recommendations.append("Your journal entries indicate some emotional challenges. Consider discussing these with a counselor or trusted friend.")
                    elif sentiment_ratio > 0.7:
                        recommendations.append("Your positive outlook is great! Keep maintaining this mindset.")
        except:
            pass  # Skip sentiment analysis if there's any error

        return render_template('insights.html', 
                             correlations=correlations_dict,
                             recommendations=recommendations,
                             time_range=time_range)

    return render_template('insights.html')


ALLOWED_EXT = {'csv', 'xls', 'xlsx'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


def time_str_to_hours(time_str):
    """Convert HH:MM:SS to decimal hours"""
    h, m, s = map(int, time_str.split(':'))
    return h + m/60 + s/3600

@app.route('/export_entries', methods=['POST'])
@login_required
def export_entries():
    from_date = request.form.get('from_date')
    to_date = request.form.get('to_date')
    format = request.form.get('format', 'csv')
    selected_ids = request.form.getlist('selected_ids')
    
    # If specific IDs were provided, export those only (and ensure they belong to the user)
    if selected_ids:
        try:
            ids = [int(x) for x in selected_ids]
            entries = LifestyleEntry.query.filter(LifestyleEntry.id.in_(ids), LifestyleEntry.user_id == current_user.id).order_by(LifestyleEntry.date).all()
        except Exception:
            entries = []
    else:
        query = LifestyleEntry.query.filter_by(user_id=current_user.id)
        if from_date:
            query = query.filter(LifestyleEntry.date >= datetime.strptime(from_date, '%Y-%m-%d'))
        if to_date:
            query = query.filter(LifestyleEntry.date <= datetime.strptime(to_date, '%Y-%m-%d'))
        entries = query.order_by(LifestyleEntry.date).all()
    
    if not entries:
        flash('No entries found for the selected period.')
        return redirect(url_for('dashboard'))
    
    df = pd.DataFrame([{
        'Date': e.date.strftime('%Y-%m-%d'),
        'Sleep Duration': e.sleep_duration,
        'Study Hours': e.study_hours,
        'Stress Level': e.stress_level,
        'Extracurricular Hours': e.extracurricular_hours,
        'Social Interaction Hours': e.social_interaction_hours,
        'Physical Activity Hours': e.physical_activity_hours,
        'Performance Score': e.performance_score,
        'Journal Entry': e.journal_entry
    } for e in entries])
    
    buffer = io.BytesIO()
    if format == 'excel':
        df.to_excel(buffer, index=False)
        mimetype = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        extension = '.xlsx'
    else:
        df.to_csv(buffer, index=False)
        mimetype = 'text/csv'
        extension = '.csv'
    
    buffer.seek(0)
    filename = f'student_performance_entries_{datetime.now().strftime("%Y%m%d")}{extension}'
    
    return send_file(
        buffer,
        mimetype=mimetype,
        as_attachment=True,
        download_name=filename
    )

@app.route('/upload_dataset', methods=['GET', 'POST'])
@login_required
def upload_dataset():
    if request.method == 'POST':
        file = request.files.get('file')
        include_recent = request.form.get('include_recent') == 'true'
        import_entries = request.form.get('import_entries') == 'true' or request.form.get('import_entries') == 'on'
        
        if not file or file.filename == '':
            flash('No file selected')
            return redirect(url_for('upload_dataset'))
        if not allowed_file(file.filename):
            flash('Unsupported file type')
            return redirect(url_for('upload_dataset'))

        filename = secure_filename(file.filename)
        try:
            content = file.read()
            stream = io.BytesIO(content)
            if filename.lower().endswith('.csv'):
                df = pd.read_csv(stream)
            else:
                df = pd.read_excel(stream)
        except Exception as e:
            flash('Failed to read the file: ' + str(e))
            return redirect(url_for('upload_dataset'))

        try:
            # Process dataset and optionally import rows as entries
            result = process_and_import_dataset(df, include_recent=include_recent, import_entries=import_entries)

            if result.get('error'):
                flash(result['error'])
                return render_template('upload.html', result=result)
            else:
                # if we imported rows into DB, redirect to dashboard so entries and charts refresh
                if result.get('imported_rows', 0) > 0:
                    flash(f"Imported {result.get('imported_rows')} rows and updated your entries.")
                    return redirect(url_for('dashboard'))
                flash('Dataset processed successfully')
                return render_template('upload.html', result=result)
            
        except Exception as e:
            flash(f'Error processing dataset: {str(e)}')
            return render_template('upload.html', result={'error': str(e)})

    return render_template('upload.html')

def process_and_import_dataset(df: pd.DataFrame, include_recent=False, import_entries=False):
    """Process uploaded dataset, generate insights, optionally combine with recent entries and import rows as DB entries."""
    try:
        # map columns to canonical feature names
        mapped = predictor._map_columns(df)
        if not mapped:
            return {'error': 'Could not identify relevant feature columns in uploaded file.'}

        # select and rename mapped cols
        X = df[list(mapped.values())].copy()
        X.columns = list(mapped.keys())

        # coerce columns to numeric where possible, and map simple categorical values
        cat_map = {'very low': 1, 'low': 2, 'moderate': 5, 'high': 8, 'very high': 9}

        def coerce_val(v):
            if pd.isna(v):
                return np.nan
            if isinstance(v, (int, float)):
                return v
            s = str(v).strip()
            # try numeric extraction
            try:
                return float(s)
            except Exception:
                pass
            s_low = s.lower()
            # look for category keywords
            for k in cat_map:
                if k in s_low:
                    return cat_map[k]
            # try to extract first number inside string
            import re
            m = re.search(r"[-+]?[0-9]*\.?[0-9]+", s)
            if m:
                try:
                    return float(m.group(0))
                except Exception:
                    return np.nan
            # fallback
            return np.nan

        for col in X.columns:
            X[col] = X[col].apply(coerce_val)

        # analyze data quality and get insights from predictor
        result = predictor.ingest_external_dataset(pd.concat([X, df.drop(columns=list(mapped.values()), errors='ignore')], axis=1))

        # attach simple summary stats
        result.setdefault('insights', {})
        result['insights'].setdefault('summary', {})
        for c in X.columns:
            result['insights']['summary'][c] = {
                'mean': float(np.nanmean(X[c].values)) if len(X[c].dropna())>0 else None,
                'std': float(np.nanstd(X[c].values)) if len(X[c].dropna())>0 else None,
                'min': float(np.nanmin(X[c].values)) if len(X[c].dropna())>0 else None,
                'max': float(np.nanmax(X[c].values)) if len(X[c].dropna())>0 else None,
            }

        # if include_recent, combine with recent entries for combined insights
        if include_recent:
            recent_entries = LifestyleEntry.query.filter_by(user_id=current_user.id).all()
            if recent_entries:
                recent_df = pd.DataFrame([{
                    'sleep_duration': e.sleep_duration,
                    'study_hours': e.study_hours,
                    'stress_level': e.stress_level,
                    'extracurricular_hours': e.extracurricular_hours,
                    'social_interaction_hours': e.social_interaction_hours,
                    'physical_activity_hours': e.physical_activity_hours,
                    'performance_score': e.performance_score,
                    'date': e.date
                } for e in recent_entries])
                combined_df = pd.concat([X, recent_df[predictor.feature_names]], ignore_index=True, sort=False)
                result['combined_data'] = combined_df
                combined_results = predictor.ingest_external_dataset(combined_df)
                result['combined_insights'] = combined_results.get('insights', {})
                result['combined_recommendations'] = combined_results.get('recommendations', [])

        # If requested, import rows as LifestyleEntry records
        if import_entries:
            created = 0
            # find current max position
            try:
                max_pos = db.session.query(db.func.max(LifestyleEntry.position)).scalar() or 0
            except Exception:
                max_pos = 0

            to_import = X[predictor.feature_names].copy()
            # ensure column order
            to_import = to_import.reindex(columns=predictor.feature_names)

            for idx, row in to_import.iterrows():
                # skip rows with all NaN
                if row.dropna().empty:
                    continue
                try:
                    features = [float(row[c]) if not pd.isna(row[c]) else 0.0 for c in predictor.feature_names]
                except Exception:
                    # coerce errors to zeros
                    features = [float(row[c]) if (c in row and not pd.isna(row[c])) else 0.0 for c in predictor.feature_names]

                score = float(predictor.predict([features])[0])
                entry_date = datetime.utcnow()
                # if uploaded df has a 'date' column mapped, try to use it
                if 'date' in df.columns:
                    try:
                        parsed = pd.to_datetime(df.loc[idx, 'date'])
                        entry_date = parsed.to_pydatetime()
                    except Exception:
                        pass

                max_pos += 1
                new_entry = LifestyleEntry(
                    date=entry_date,
                    sleep_duration=features[0],
                    study_hours=features[1],
                    stress_level=int(features[2]) if not pd.isna(features[2]) else 0,
                    extracurricular_hours=features[3],
                    social_interaction_hours=features[4],
                    physical_activity_hours=features[5],
                    performance_score=score,
                    journal_entry=None,
                    user_id=current_user.id,
                    position=max_pos
                )
                db.session.add(new_entry)
                created += 1

            try:
                db.session.commit()
            except Exception as e:
                db.session.rollback()
                result['import_error'] = str(e)
            result['imported_rows'] = created

            # retrain predictor with freshly imported entries
            try:
                all_entries = LifestyleEntry.query.filter_by(user_id=current_user.id).all()
                df_all = pd.DataFrame([{
                    'sleep_duration': e.sleep_duration,
                    'study_hours': e.study_hours,
                    'stress_level': e.stress_level,
                    'extracurricular_hours': e.extracurricular_hours,
                    'social_interaction_hours': e.social_interaction_hours,
                    'physical_activity_hours': e.physical_activity_hours,
                    'performance_score': e.performance_score
                } for e in all_entries if e.performance_score is not None])
                if not df_all.empty:
                    predictor.train(df_all[predictor.feature_names], df_all['performance_score'])
            except Exception:
                pass

        return result

    except Exception as e:
        return {'error': str(e)}

def analyze_trends(df):
    """Analyze trends in recent data"""
    trends = {
        'improving': [],
        'declining': [],
        'stable': []
    }
    
    for col in predictor.feature_names:
        if len(df) >= 3:  # Need at least 3 points for trend
            values = df[col].values
            diff = np.diff(values)
            
            # Check if consistently increasing/decreasing
            if np.all(diff > 0):
                trends['improving'].append(col)
            elif np.all(diff < 0):
                trends['declining'].append(col)
            else:
                trends['stable'].append(col)
                
    return trends

def _ensure_journal_column():
    # Only run this for SQLite file-based DBs
    db_path = None
    if app.config.get('SQLALCHEMY_DATABASE_URI', '').startswith('sqlite:///'):
        db_path = app.config['SQLALCHEMY_DATABASE_URI'].replace('sqlite:///', '')

    if not db_path:
        return

    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info('lifestyle_entry')")
        cols = [r[1] for r in cur.fetchall()]
        if 'journal_entry' not in cols:
            # Add the new column with a sensible default (NULL)
            cur.execute("ALTER TABLE lifestyle_entry ADD COLUMN journal_entry TEXT")
            conn.commit()
        # ensure 'position' column exists to allow ordering/reordering
        if 'position' not in cols:
            try:
                cur.execute("ALTER TABLE lifestyle_entry ADD COLUMN position INTEGER")
                conn.commit()
            except Exception:
                # SQLite on some platforms won't allow ALTER for complex cases, skip gracefully
                pass
        cur.close()
        conn.close()
    except Exception:
        # If anything goes wrong, skip migration to avoid blocking startup
        pass


def _rebuild_model_from_db():
    """Load existing entries from DB and retrain the predictor with available scored entries."""
    try:
        with app.app_context():
            entries = LifestyleEntry.query.filter(LifestyleEntry.user_id == None).all()
    except Exception:
        # If user_id filtering or DB not ready, try all entries
        with app.app_context():
            entries = LifestyleEntry.query.all()

    try:
        rows = [e for e in entries if e.performance_score is not None]
        if not rows:
            return
        df = pd.DataFrame([{
            'sleep_duration': e.sleep_duration,
            'study_hours': e.study_hours,
            'stress_level': e.stress_level,
            'extracurricular_hours': e.extracurricular_hours,
            'social_interaction_hours': e.social_interaction_hours,
            'physical_activity_hours': e.physical_activity_hours,
            'performance_score': e.performance_score
        } for e in rows])

        X = df[predictor.feature_names]
        y = df['performance_score']
        predictor.train(X, y)
    except Exception:
        pass


# Create tables and run migrations when app starts
def init_db():
    with app.app_context():
        try:
            # Create missing tables
            db.create_all()
        except Exception as e:
            print(f"Error creating tables: {e}")
        # Ensure journal column exists
        _ensure_journal_column()
        # Rebuild model from existing DB entries (if any)
        try:
            _rebuild_model_from_db()
        except Exception:
            pass

# Initialize database when app starts
init_db()

if __name__ == '__main__':
    with app.app_context():
        # create tables if they don't exist
        db.create_all()
        # ensure the new column exists in the existing SQLite table
        _ensure_journal_column()
    app.run(debug=True)