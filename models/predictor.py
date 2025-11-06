import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

class RandomForestPredictor:
    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = [
            'sleep_duration',
            'study_hours',
            'stress_level',
            'extracurricular_hours',
            'social_interaction_hours',
            'physical_activity_hours'
        ]
        
        # Initialize with sample data
        self._initialize_with_sample_data()
    
    def _initialize_with_sample_data(self):
        # Generate synthetic data for initial training
        np.random.seed(42)
        n_samples = 1000
        
        # Generate reasonable random values for each feature
        data = {
            'sleep_duration': np.random.normal(7, 1, n_samples).clip(4, 10),
            'study_hours': np.random.normal(6, 2, n_samples).clip(0, 12),
            'stress_level': np.random.randint(1, 11, n_samples),
            'extracurricular_hours': np.random.normal(2, 1, n_samples).clip(0, 6),
            'social_interaction_hours': np.random.normal(3, 1, n_samples).clip(0, 8),
            'physical_activity_hours': np.random.normal(1.5, 0.5, n_samples).clip(0, 4)
        }
        
        # Create synthetic target variable based on reasonable assumptions
        X = pd.DataFrame(data)
        y = (
            0.3 * X['sleep_duration'] +  # Sleep is important
            0.25 * X['study_hours'] +    # Study hours directly impact performance
            -0.2 * X['stress_level'] +   # Higher stress reduces performance
            0.1 * X['extracurricular_hours'] +  # Some extracurriculars are good
            0.1 * X['social_interaction_hours'] +  # Balance is important
            0.15 * X['physical_activity_hours']    # Exercise helps cognitive function
        )
        
        # Add some noise
        y += np.random.normal(0, 0.5, n_samples)
        
        # Scale to 0-100 range
        y = ((y - y.min()) / (y.max() - y.min()) * 100).clip(0, 100)
        
        # Train the model
        self.train(X, y)
    
    def train(self, X, y):
        """Train the model with new data"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
    
    def predict(self, X):
        """Make predictions for new data"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self):
        """Get the importance of each feature"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        return dict(zip(self.feature_names, self.model.feature_importances_))
    
    def get_recommendations(self, current_values):
        """Generate personalized recommendations based on current values"""
        recommendations = []
        importance = self.get_feature_importance()
        
        # Convert current values to DataFrame if it's a Series
        if isinstance(current_values, pd.Series):
            current_values = current_values.to_frame().T
        
        current_prediction = self.predict(current_values)[0]
        
        # Test improvements for each feature
        for feature in self.feature_names:
            if feature == 'stress_level':
                # For stress, we want to decrease it
                if current_values[feature].iloc[0] > 3:
                    test_values = current_values.copy()
                    test_values[feature] = test_values[feature] - 2
                    new_prediction = self.predict(test_values)[0]
                    if new_prediction > current_prediction:
                        recommendations.append(
                            f"Reducing stress level by 2 points could improve performance by {new_prediction - current_prediction:.1f}%"
                        )
            else:
                # For other features, test increasing them
                test_values = current_values.copy()
                test_values[feature] = test_values[feature] * 1.2  # Test 20% increase
                new_prediction = self.predict(test_values)[0]
                
                if new_prediction > current_prediction:
                    feature_name = feature.replace('_', ' ').title()
                    recommendations.append(
                        f"Increasing {feature_name} by 20% could improve performance by {new_prediction - current_prediction:.1f}%"
                    )
        
        return recommendations