from app import app, db

with app.app_context():
    # Drop all tables and recreate them with current models
    db.drop_all()
    db.create_all()
    print("Database initialized successfully with all tables and columns.")