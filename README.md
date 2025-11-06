# Student Performance Predictor

A web-based application that uses Machine Learning (Random Forest Algorithm) to analyze and predict student academic performance based on lifestyle and behavioral parameters.

## Features

- **User Authentication**: Secure login and registration system
- **Daily Logging**: Track sleep, study hours, stress levels, and other lifestyle factors
- **Performance Prediction**: Machine learning model to predict academic performance
- **Data Visualization**: Interactive charts and graphs showing trends and correlations
- **Personalized Insights**: Data-driven recommendations for improvement

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/student-performance-predictor.git
cd student-performance-predictor
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Unix/macOS
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Flask application:
```bash
python app.py
```

2. Open a web browser and navigate to `http://localhost:5000`

3. Register a new account and start logging your daily activities

## Input Parameters

- Sleep Duration (hours)
- Study Hours
- Stress Level (1-10)
- Extracurricular Activities (hours)
- Social Interaction (hours)
- Physical Activity (hours)

## Machine Learning Model

The application uses a Random Forest Regressor to:
- Analyze patterns in lifestyle data
- Predict academic performance
- Identify important factors affecting performance
- Generate personalized recommendations

## Technologies Used

- Python
- Flask
- SQLAlchemy
- Scikit-learn
- Pandas
- NumPy
- Chart.js
- Bootstrap

## Future Improvements

- Integration with wearable devices
- Weekly progress reports
- Enhanced visualization features
- Mobile application
- API endpoints for external integrations

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.