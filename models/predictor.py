import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError
import re


class RandomForestPredictor:
    def __init__(self):
        # core model
        self.model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False

        # canonical feature names expected by the app
        self.feature_names = [
            'sleep_duration',
            'study_hours',
            'stress_level',
            'extracurricular_hours',
            'social_interaction_hours',
            'physical_activity_hours'
        ]

        # internal storage for training data so we can retrain incrementally
        self._X_df = pd.DataFrame(columns=self.feature_names)
        self._y = pd.Series(dtype=float)

        # initialize with synthetic data
        self._initialize_with_sample_data()

    # --------------------- data utilities ---------------------
    def _normalize_col(self, name: str) -> str:
        s = name.lower()
        s = re.sub(r"[^a-z0-9]+", "_", s)
        return s.strip('_')

    def _map_columns(self, df: pd.DataFrame) -> dict:
        # attempt to map dataframe columns to expected feature names
        mapped = {}
        lower_map = {self._normalize_col(c): c for c in df.columns}
        for feat in self.feature_names:
            norm = self._normalize_col(feat)
            if norm in lower_map:
                mapped[feat] = lower_map[norm]
            else:
                # try substring matching
                for k, orig in lower_map.items():
                    if norm in k or k in norm:
                        mapped[feat] = orig
                        break
        return mapped

    # --------------------- initialization & training ---------------------
    def _initialize_with_sample_data(self):
        np.random.seed(42)
        n_samples = 800
        data = {
            'sleep_duration': np.random.normal(7, 1, n_samples).clip(4, 10),
            'study_hours': np.random.normal(6, 2, n_samples).clip(0, 12),
            'stress_level': np.random.randint(1, 11, n_samples),
            'extracurricular_hours': np.random.normal(2, 1, n_samples).clip(0, 6),
            'social_interaction_hours': np.random.normal(3, 1, n_samples).clip(0, 8),
            'physical_activity_hours': np.random.normal(1.5, 0.5, n_samples).clip(0, 4)
        }
        X = pd.DataFrame(data)
        y = (
            0.3 * X['sleep_duration'] +
            0.25 * X['study_hours'] +
            -0.2 * X['stress_level'] +
            0.1 * X['extracurricular_hours'] +
            0.1 * X['social_interaction_hours'] +
            0.15 * X['physical_activity_hours']
        )
        y += np.random.normal(0, 0.5, n_samples)
        y = ((y - y.min()) / (y.max() - y.min()) * 100).clip(0, 100)

        # store
        self._X_df = X.copy()
        self._y = pd.Series(y.values)
        self.train(self._X_df, self._y)

    def train(self, X: pd.DataFrame, y: pd.Series):
        # ensure correct column order
        Xc = pd.DataFrame(X)[self.feature_names]
        X_scaled = self.scaler.fit_transform(Xc)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        # store training data (append to existing)
        try:
            self._X_df = pd.concat([self._X_df, Xc], ignore_index=True)
            self._y = pd.concat([self._y, pd.Series(y)], ignore_index=True)
        except Exception:
            pass

    # --------------------- incremental ingestion ---------------------
    def ingest_external_dataset(self, df: pd.DataFrame) -> dict:
        """Try to ingest an external CSV/Excel DataFrame.
        Returns a result dict with status and insights.
        If the dataset contains the required features, retrain the model using its data.
        If a target column is present (performance/score/grade), use it as y; otherwise use existing model to predict pseudo-labels and retrain.
        """
        mapping = self._map_columns(df)
        matched = [k for k in mapping.keys() if mapping.get(k) in df.columns]
        result = {'mapped': mapping, 'matched_count': len(matched)}

        # detect possible target column
        target_col = None
        for c in df.columns:
            cn = self._normalize_col(c)
            if any(x in cn for x in ['performance', 'score', 'grade', 'result']):
                target_col = c
                break

        # If we have mappings for all features, prepare X
        if all(feat in mapping for feat in self.feature_names):
            X = df[[mapping[feat] for feat in self.feature_names]].copy()
            X.columns = self.feature_names
            if target_col is not None:
                y = df[target_col].astype(float)
            else:
                # no target: use current model to pseudo-label
                try:
                    preds = self.predict(X.values)
                    y = pd.Series(preds)
                except Exception:
                    # if model not trained, create a dummy target using heuristics
                    y = pd.Series(np.full(len(X), X['study_hours'].mean()))

            # retrain by combining with existing data
            self.train(X, y)
            result['action'] = 'retrained'
            result['n_rows_used'] = len(X)
            return result

        # If not full match, produce general insights from available numeric columns
        numeric = df.select_dtypes(include=[np.number])
        insights = {}
        if not numeric.empty:
            insights['summary'] = numeric.describe().to_dict()
            # correlation among numeric cols
            if numeric.shape[1] > 1:
                insights['correlations'] = numeric.corr().to_dict()
        result['action'] = 'insights_only'
        result['insights'] = insights
        return result

    # --------------------- prediction & explanations ---------------------
    def predict(self, X):
        if not self.is_trained:
            raise NotFittedError("Model has not been trained")
        arr = np.array(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # ensure shape matches
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {arr.shape[1]}")
        X_scaled = self.scaler.transform(arr)
        return self.model.predict(X_scaled)

    def get_feature_importance(self):
        if not self.is_trained:
            raise NotFittedError("Model has not been trained")
        return dict(zip(self.feature_names, self.model.feature_importances_))

    def get_recommendations(self, current_values):
        # accepts pandas Series or dict-like
        if isinstance(current_values, pd.Series):
            current = current_values.reindex(self.feature_names)
        else:
            current = pd.Series(current_values)[self.feature_names]

        base_pred = None
        try:
            base_pred = float(self.predict(current.values)[0])
        except Exception:
            base_pred = None

        recs = []
        importance = self.get_feature_importance() if self.is_trained else {f: 0 for f in self.feature_names}

        # simple rule-based insights (augmented by model importance)
        if base_pred is not None:
            recs.append(f"Current predicted performance: {base_pred:.1f}%")

        # Suggest improvements per feature
        for feat in self.feature_names:
            val = float(current.get(feat, 0))
            imp = importance.get(feat, 0)
            if feat == 'stress_level':
                if val > 4:
                    recs.append(f"Reducing stress (current {val:.0f}/10) by 1-2 points usually helps cognitive performance.")
            else:
                # generic suggestions
                if feat == 'sleep_duration' and val < 7:
                    recs.append("Increasing sleep towards 7-8 hours is correlated with better focus and results.")
                if feat == 'study_hours' and val < 3:
                    recs.append("A small increase in daily study hours (30-60 mins) can improve retention.")

        # add feature importance summary
        if self.is_trained:
            top_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:3]
            recs.append("Top factors affecting performance: " + ", ".join([f for f, _ in top_feats]))

        return recs