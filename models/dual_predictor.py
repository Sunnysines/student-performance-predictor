import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import re
from typing import Dict, List, Tuple, Optional


class DualPredictor:
    def __init__(self):
        # Core models
        self.rf_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42))
        ])
        
        self.hgb_model = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', HistGradientBoostingRegressor(random_state=42))
        ])
        
        self.is_trained = False
        self.active_model = 'rf'  # Default to RandomForest

        # Canonical feature names
        self.feature_names = [
            'sleep_duration',
            'study_hours',
            'stress_level',
            'extracurricular_hours',
            'social_interaction_hours',
            'physical_activity_hours'
        ]

        # Training data storage
        self._X_df = pd.DataFrame(columns=self.feature_names)
        self._y = pd.Series(dtype=float)
        self._initialize_with_sample_data()

    def _normalize_col(self, name: str) -> str:
        s = name.lower()
        s = re.sub(r"[^a-z0-9]+", "_", s)
        return s.strip('_')

    def _map_columns(self, df: pd.DataFrame) -> dict:
        mapped = {}
        lower_map = {self._normalize_col(c): c for c in df.columns}
        
        for feat in self.feature_names:
            norm = self._normalize_col(feat)
            if norm in lower_map:
                mapped[feat] = lower_map[norm]
            else:
                for k, orig in lower_map.items():
                    if norm in k or k in norm:
                        mapped[feat] = orig
                        break
        return mapped

    def _initialize_with_sample_data(self):
        np.random.seed(42)
        n_samples = 1000
        data = {
            'sleep_duration': np.random.normal(7, 1.5, n_samples).clip(4, 10),
            'study_hours': np.random.normal(6, 2.5, n_samples).clip(0, 12),
            'stress_level': np.random.randint(1, 11, n_samples),
            'extracurricular_hours': np.random.normal(2, 1.5, n_samples).clip(0, 6),
            'social_interaction_hours': np.random.normal(3, 1.5, n_samples).clip(0, 8),
            'physical_activity_hours': np.random.normal(1.5, 1, n_samples).clip(0, 4)
        }
        X = pd.DataFrame(data)
        
        # More complex performance model with interactions and non-linear terms
        y = (
            0.25 * X['sleep_duration'] + 
            0.2 * X['study_hours'] + 
            -0.15 * X['stress_level'] +
            0.15 * X['extracurricular_hours'] +
            0.15 * X['social_interaction_hours'] +
            0.1 * X['physical_activity_hours'] +
            # Interaction terms
            0.1 * (X['sleep_duration'] * X['study_hours'] / 10) +
            -0.1 * (X['study_hours'] * X['stress_level'] / 10) +
            0.05 * (X['physical_activity_hours'] * X['stress_level'] / 10) +
            # Non-linear terms
            -0.1 * np.square(X['stress_level'] / 10) +
            -0.05 * np.square((X['study_hours'] - 6) / 6)
        )
        
        # Add some random noise
        y += np.random.normal(0, 0.75, n_samples)
        
        # Normalize to 0-100 range
        y = ((y - y.min()) / (y.max() - y.min()) * 100).clip(0, 100)
        
        # Store the training data
        self._X_df = X.copy()
        self._y = pd.Series(y.values)
        
        # Train both models with different hyperparameters
        self.rf_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ))
        ])
        
        self.hgb_model = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            ))
        ])
        
        self.train(self._X_df, self._y)

    def _analyze_data_quality(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """Analyze data quality and determine which model to use"""
        quality_metrics = {
            'missing_values': df.isnull().sum().to_dict(),
            'total_rows': len(df),
            'columns_present': list(df.columns),
        }
        
        has_nan = df.isnull().values.any()
        
        # Choose model based on data quality
        if has_nan:
            self.active_model = 'hgb'  # Use HistGradientBoosting for data with NaN
            quality_metrics['selected_model'] = 'HistGradientBoosting (handles missing values)'
        else:
            self.active_model = 'rf'  # Use RandomForest for clean data
            quality_metrics['selected_model'] = 'RandomForest (optimized for complete data)'
            
        return has_nan, quality_metrics

    def train(self, X: pd.DataFrame, y: pd.Series):
        Xc = pd.DataFrame(X)[self.feature_names]
        
        # Train both models
        if self.active_model == 'rf':
            self.rf_model.fit(Xc, y)
        else:
            self.hgb_model.fit(Xc, y)
        
        self.is_trained = True
        
        # Store training data
        try:
            self._X_df = pd.concat([self._X_df, Xc], ignore_index=True)
            self._y = pd.concat([self._y, pd.Series(y)], ignore_index=True)
        except Exception:
            pass

    def predict(self, X: List[List[float]]) -> np.ndarray:
        X_df = pd.DataFrame(X, columns=self.feature_names)
        
        # Get predictions from both models
        rf_pred = self.rf_model.predict(X_df).clip(0, 100)
        hgb_pred = self.hgb_model.predict(X_df).clip(0, 100)
        
        # Check prediction disagreement
        pred_diff = np.abs(rf_pred - hgb_pred)
        uncertainty_threshold = 15
        
        # Use more conservative estimate when models disagree significantly
        final_pred = np.where(
            pred_diff > uncertainty_threshold,
            np.minimum(rf_pred, hgb_pred),
            np.mean([rf_pred, hgb_pred], axis=0)
        )
        
        return np.clip(final_pred, 0, 100)

    def get_feature_importance(self) -> Dict[str, float]:
        # Get RandomForest feature importance
        rf_importance = self.rf_model.named_steps['regressor'].feature_importances_
        
        # Try to get HistGradientBoosting feature importance
        try:
            hgb_importance = self.hgb_model.named_steps['regressor'].feature_importances_
        except AttributeError:
            # Fallback to RF importance if HGB importance not available
            hgb_importance = rf_importance
            
        # Average the feature importances from both models
        importances = np.mean([rf_importance, hgb_importance], axis=0)
        
        # Ensure importances sum to 1
        importances = importances / np.sum(importances)
        
        return dict(zip(self.feature_names, importances))

    def ingest_external_dataset(self, df: pd.DataFrame) -> dict:
        """Process external dataset and generate insights"""
        # Map columns
        mapped = self._map_columns(df)
        if not mapped:
            return {'error': 'No matching columns found'}

        # Prepare data
        try:
            X = df[list(mapped.values())]
            X.columns = list(mapped.keys())
            
            # Analyze data quality and select model
            has_nan, quality_metrics = self._analyze_data_quality(X)
            
            # Generate insights
            insights = {
                'data_quality': quality_metrics,
                'summary': {
                    col: {
                        'mean': X[col].mean(),
                        'std': X[col].std(),
                        'min': X[col].min(),
                        'max': X[col].max()
                    } for col in X.columns
                }
            }
            
            # Add correlations if possible
            if 'performance_score' in df.columns:
                y = df['performance_score']
                correlations = {col: X[col].corr(y) for col in X.columns}
                insights['correlations'] = correlations
            
            # Generate recommendations based on patterns
            recommendations = self._generate_recommendations(X)
            
            return {
                'mapped': mapped,
                'matched_count': len(mapped),
                'insights': insights,
                'recommendations': recommendations,
                'model_info': {
                    'type': quality_metrics['selected_model'],
                    'feature_importance': self.get_feature_importance()
                }
            }
            
        except Exception as e:
            return {'error': str(e)}

    def _generate_recommendations(self, X: pd.DataFrame) -> List[str]:
        """Generate recommendations based on data patterns"""
        recommendations = []
        # Analyze patterns and produce actionable, prioritized suggestions
        for col in X.columns:
            mean_val = X[col].mean()
            std_val = X[col].std()

            if col == 'sleep_duration':
                if pd.isna(mean_val):
                    continue
                if mean_val < 6:
                    recommendations.append(f"Average sleep duration ({mean_val:.1f}h) is quite low — aim for 7-9 hours and maintain a consistent bedtime.")
                elif mean_val < 7:
                    recommendations.append(f"Average sleep duration ({mean_val:.1f}h) is slightly below optimal — try a regular wind-down routine.")

            elif col == 'study_hours':
                if pd.isna(mean_val):
                    continue
                if mean_val < 3:
                    recommendations.append(f"Study hours ({mean_val:.1f}h) are low. Break study into short, focused Pomodoro sessions and increase weekly practice.")
                elif mean_val < 5:
                    recommendations.append(f"Study hours ({mean_val:.1f}h) are moderate — try targeted practice on weak topics and active recall techniques.")

            elif col == 'stress_level':
                if pd.isna(mean_val):
                    continue
                if mean_val >= 8:
                    recommendations.append("High average stress detected. Prioritize stress-reduction: short daily mindfulness, regular exercise, and consider talking to support services.")
                elif mean_val >= 6:
                    recommendations.append("Above-average stress levels — add recovery activities (walks, brief exercise) and limit late-night studying.")

            elif col == 'extracurricular_hours':
                if pd.isna(mean_val):
                    continue
                if mean_val > 5:
                    recommendations.append("Very high extracurricular load — ensure balance and avoid burnout; delegate or reduce intensity where possible.")

            elif col == 'social_interaction_hours':
                if pd.isna(mean_val):
                    continue
                if mean_val < 1:
                    recommendations.append("Low social interaction detected — try to include brief social activities to improve well-being and motivation.")

            elif col == 'physical_activity_hours':
                if pd.isna(mean_val):
                    continue
                if mean_val < 1:
                    recommendations.append("Low physical activity — short regular workouts or brisk walks can boost focus and mood.")

        # Prioritize and deduplicate recommendations
        seen = set()
        dedup = []
        for r in recommendations:
            if r not in seen:
                dedup.append(r)
                seen.add(r)

        # Return top 6 suggestions to avoid overwhelming the user
        return dedup[:6]
                
        return recommendations

    def get_recommendations(self, features: pd.Series) -> List[str]:
        """Generate personalized recommendations based on current features"""
        recs = []
        
        # Get feature importance
        importance = self.get_feature_importance()
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        # Generate recommendations based on most important features
        for feature, imp in sorted_features[:3]:
            if feature == 'sleep_duration' and features[feature] < 7:
                recs.append(f"Prioritize sleep - current duration ({features[feature]:.1f} hours) is below optimal")
            elif feature == 'study_hours' and features[feature] < 4:
                recs.append(f"Consider increasing study hours (currently {features[feature]:.1f} hours)")
            elif feature == 'stress_level' and features[feature] > 7:
                recs.append("High stress detected - consider stress management techniques")
        
        return recs