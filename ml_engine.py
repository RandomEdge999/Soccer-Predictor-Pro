"""
Machine Learning Engine for Soccer Predictor Pro
Handles model training, feature engineering, and match predictions
"""

import logging
import os
import joblib
import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import config


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SoccerMLEngine:
    """Main ML engine for soccer predictions"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = []
        self.is_trained = False
        self.matches_data = []
        self.teams_data = {}
        
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Robust date parsing that handles multiple formats"""
        if not date_str or not isinstance(date_str, str):
            return None
            
        # Try different date formats
        date_formats = [
            '%d/%m/%Y',      # UK format: 12/09/2020
            '%Y-%m-%d',      # ISO format: 2020-09-12
            '%d-%m-%Y',      # Alternative: 12-09-2020
            '%Y/%m/%d',      # Alternative: 2020/09/12
            '%d/%m/%y',      # Short year: 12/09/20
            '%Y-%m-%dT%H:%M:%S',  # ISO with time
            '%d/%m/%Y %H:%M',     # UK format with time
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        logger.warning(f"Could not parse date: {date_str}")
        return None
    
    def load_data(self):
        """Load training data from files"""
        try:
            with open(config.PATHS['matches_data'], 'r') as f:
                self.matches_data = json.load(f)
            
            with open(config.PATHS['teams_data'], 'r') as f:
                self.teams_data = json.load(f)
                
            logger.info(f"Loaded {len(self.matches_data)} matches and {len(self.teams_data)} teams")
            
        except FileNotFoundError:
            logger.warning("Data files not found. Run data_scraper.py first to generate data.")
            self.matches_data = []
            self.teams_data = {}
    
    def engineer_features(self, matches: List[Dict]) -> pd.DataFrame:
        """Engineer features from raw match data"""
        logger.info("Engineering features from match data...")
        
        features = []
        
        for match in matches:
            if match['status'] != 'finished':
                continue
                
            try:
                # Basic match features
                match_features = {
                    'home_team': match['home_team'],
                    'away_team': match['away_team'],
                    'league': match['league'],
                    'home_score': match['home_score'],
                    'away_score': match['away_score'],
                    'total_goals': match['home_score'] + match['away_score'],
                    'goal_difference': match['home_score'] - match['away_score']
                }
                
                # Match outcome (target variable)
                if match['home_score'] > match['away_score']:
                    match_features['outcome'] = 'home_win'
                elif match['home_score'] < match['away_score']:
                    match_features['outcome'] = 'away_win'
                else:
                    match_features['outcome'] = 'draw'
                
                # Team form features
                home_form = self._calculate_team_form(match['home_team'], match['date'], matches)
                away_form = self._calculate_team_form(match['away_team'], match['date'], matches)
                
                match_features.update({
                    'home_form_points': home_form['points'],
                    'home_form_goals_for': home_form['goals_for'],
                    'home_form_goals_against': home_form['goals_against'],
                    'home_form_wins': home_form['wins'],
                    'away_form_points': away_form['points'],
                    'away_form_goals_for': away_form['goals_for'],
                    'away_form_goals_against': away_form['goals_against'],
                    'away_form_wins': away_form['wins']
                })
                
                # Head-to-head features
                h2h_stats = self._calculate_head_to_head(
                    match['home_team'], 
                    match['away_team'], 
                    match['date'], 
                    matches
                )
                
                match_features.update({
                    'h2h_home_wins': h2h_stats['home_wins'],
                    'h2h_away_wins': h2h_stats['away_wins'],
                    'h2h_draws': h2h_stats['draws'],
                    'h2h_home_goals': h2h_stats['home_goals'],
                    'h2h_away_goals': h2h_stats['away_goals']
                })
                
                # League position features (mock for now)
                match_features.update({
                                'home_league_position': 10,  # Default position
            'away_league_position': 15,  # Default position
            'home_points': 45,  # Default points
            'away_points': 35   # Default points
                })
                
                features.append(match_features)
                
            except Exception as e:
                logger.warning(f"Error engineering features for match: {e}")
                continue
        
        if not features:
            logger.error("No features could be engineered from the data")
            return pd.DataFrame()
        
        df = pd.DataFrame(features)
        logger.info(f"Engineered {len(df)} feature vectors with {len(df.columns)} features")
        
        return df
    
    def _calculate_team_form(self, team_name: str, match_date: str, matches: List[Dict]) -> Dict:
        """Calculate team form based on recent matches"""
        try:
            match_date_obj = self._parse_date(match_date)
            if not match_date_obj:
                return self._get_default_form_stats()
                
            cutoff_date = match_date_obj - timedelta(days=90)  # Last 3 months
            
            recent_matches = []
            for match in matches:
                if match['status'] != 'finished':
                    continue
                    
                try:
                    m_date_obj = self._parse_date(match['date'])
                    if cutoff_date <= m_date_obj < match_date_obj:
                        if match['home_team'] == team_name:
                            recent_matches.append({
                                'team_score': match['home_score'],
                                'opponent_score': match['away_score'],
                                'is_home': True
                            })
                        elif match['away_team'] == team_name:
                            recent_matches.append({
                                'team_score': match['away_score'],
                                'opponent_score': match['home_score'],
                                'is_home': False
                            })
                except:
                    continue
            
            # Calculate form statistics
            if not recent_matches:
                return self._get_default_form_stats()
            
            form_stats = {
                'points': 0,
                'goals_for': 0,
                'goals_against': 0,
                'wins': 0
            }
            
            for match in recent_matches:
                form_stats['goals_for'] += match['team_score']
                form_stats['goals_against'] += match['opponent_score']
                
                if match['team_score'] > match['opponent_score']:
                    form_stats['wins'] += 1
                    form_stats['points'] += 3
                elif match['team_score'] == match['opponent_score']:
                    form_stats['points'] += 1
            
            return form_stats
            
        except Exception as e:
            logger.warning(f"Error calculating form for {team_name}: {e}")
            return self._get_default_form_stats()
    
    def _get_default_form_stats(self) -> Dict:
        """Return default form statistics when no data is available"""
        return {
            'points': 15,
            'goals_for': 10,
            'goals_against': 10,
            'wins': 5
        }
    
    def _calculate_head_to_head(self, home_team: str, away_team: str, match_date: str, matches: List[Dict]) -> Dict:
        """Calculate head-to-head statistics between two teams"""
        try:
            match_date_obj = self._parse_date(match_date)
            if not match_date_obj:
                return {
                    'home_wins': 0,
                    'away_wins': 0,
                    'draws': 0,
                    'home_goals': 0,
                    'away_goals': 0
                }
                
            cutoff_date = match_date_obj - timedelta(days=365)  # Last year
            
            h2h_matches = []
            for match in matches:
                if match['status'] != 'finished':
                    continue
                    
                try:
                    m_date_obj = self._parse_date(match['date'])
                    if cutoff_date <= m_date_obj < match_date_obj:
                        if ((match['home_team'] == home_team and match['away_team'] == away_team) or
                            (match['home_team'] == away_team and match['away_team'] == home_team)):
                            h2h_matches.append(match)
                except:
                    continue
            
            h2h_stats = {
                'home_wins': 0,
                'away_wins': 0,
                'draws': 0,
                'home_goals': 0,
                'away_goals': 0
            }
            
            for match in h2h_matches:
                if match['home_team'] == home_team:
                    h2h_stats['home_goals'] += match['home_score']
                    h2h_stats['away_goals'] += match['away_score']
                    
                    if match['home_score'] > match['away_score']:
                        h2h_stats['home_wins'] += 1
                    elif match['home_score'] < match['away_score']:
                        h2h_stats['away_wins'] += 1
                    else:
                        h2h_stats['draws'] += 1
                else:
                    h2h_stats['home_goals'] += match['away_score']
                    h2h_stats['away_goals'] += match['home_score']
                    
                    if match['away_score'] > match['home_score']:
                        h2h_stats['home_wins'] += 1
                    elif match['away_score'] < match['home_score']:
                        h2h_stats['away_wins'] += 1
                    else:
                        h2h_stats['draws'] += 1
            
            return h2h_stats
            
        except Exception as e:
            logger.warning(f"Error calculating H2H stats: {e}")
            return {
                'home_wins': 0,
                'away_wins': 0,
                'draws': 0,
                'home_goals': 0,
                'away_goals': 0
            }
    
    def prepare_training_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare training data for model training"""
        logger.info("Preparing training data...")
        
        # Engineer features
        features_df = self.engineer_features(self.matches_data)
        
        if features_df.empty:
            raise ValueError("No features could be engineered from the data")
        
        # Separate features and target
        target_column = 'outcome'
        feature_columns = [col for col in features_df.columns if col != target_column]
        
        X = features_df[feature_columns]
        y = features_df[target_column]
        
        # Handle categorical variables - use copy to avoid warnings
        X_processed = X.copy()
        categorical_columns = X_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            le = LabelEncoder()
            X_processed.loc[:, col] = le.fit_transform(X_processed[col].astype(str))
            self.label_encoders[col] = le
        
        # Store feature names - use the processed DataFrame columns (after encoding)
        self.feature_names = X_processed.columns.tolist()
        logger.info(f"Feature names stored: {self.feature_names}")
        logger.info(f"Number of features: {len(self.feature_names)}")
        
        # Scale numerical features
        numerical_columns = X_processed.select_dtypes(include=['number']).columns
        if len(numerical_columns) > 0:
            scaler = StandardScaler()
            X_processed.loc[:, numerical_columns] = scaler.fit_transform(X_processed[numerical_columns])
            self.scalers['numerical'] = scaler
        
        # Update X to use processed data
        X = X_processed
        
        logger.info(f"Prepared training data: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y
    
    def train_models(self):
        """Train multiple ML models"""
        logger.info("Starting model training...")
        
        try:
            # Prepare training data
            X, y = self.prepare_training_data()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=config.ML_CONFIG['test_size'],
                random_state=config.ML_CONFIG['random_state']
            )
            
            # Train different models
            models_to_train = {
                'random_forest': RandomForestClassifier(
                    n_estimators=100,
                    random_state=config.ML_CONFIG['random_state'],
                    n_jobs=-1
                ),
                'gradient_boosting': GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=config.ML_CONFIG['random_state']
                ),
                'logistic_regression': LogisticRegression(
                    random_state=config.ML_CONFIG['random_state'],
                    max_iter=1000
                )
            }
            
            # Train and evaluate each model
            best_model = None
            best_score = 0
            
            for name, model in models_to_train.items():
                logger.info(f"Training {name}...")
                
                # Train model
                model.fit(X_train, y_train)
                
                # Evaluate
                train_score = model.score(X_train, y_train)
                test_score = model.score(X_test, y_test)
                cv_score = cross_val_score(model, X, y, cv=config.ML_CONFIG['cross_validation_folds']).mean()
                
                logger.info(f"{name} - Train: {train_score:.3f}, Test: {test_score:.3f}, CV: {cv_score:.3f}")
                
                # Store model
                self.models[name] = {
                    'model': model,
                    'train_score': train_score,
                    'test_score': test_score,
                    'cv_score': cv_score
                }
                
                # Track best model
                if cv_score > best_score:
                    best_score = cv_score
                    best_model = name
            
            # Set best model as primary
            self.primary_model = best_model
            logger.info(f"Best model: {best_model} with CV score: {best_score:.3f}")
            
            # Save models
            self.save_models()
            
            self.is_trained = True
            logger.info("Model training completed successfully!")
            
        except Exception as e:
            logger.error(f"Error during model training: {e}")
            raise
    
    def save_models(self):
        """Save trained models to disk"""
        try:
            # Save primary model
            if hasattr(self, 'primary_model') and self.primary_model in self.models:
                model_path = config.PATHS['model_file']
                joblib.dump(self.models[self.primary_model]['model'], model_path)
                logger.info(f"Primary model saved to {model_path}")
            
            # Save scalers and encoders
            scaler_path = config.PATHS['feature_scaler']
            joblib.dump({
                'scalers': self.scalers,
                'encoders': self.label_encoders,
                'feature_names': self.feature_names
            }, scaler_path)
            logger.info(f"Scalers and encoders saved to {scaler_path}")
            
        except Exception as e:
            logger.error(f"Error saving models: {e}")
    
    def load_models(self):
        """Load trained models from disk"""
        try:
            # Load primary model
            model_path = config.PATHS['model_file']
            if os.path.exists(model_path):
                self.models['primary'] = joblib.load(model_path)
                logger.info("Primary model loaded successfully")
                self.is_trained = True
            else:
                logger.warning("No saved model found")
                self.is_trained = False
            
            # Load scalers and encoders
            scaler_path = config.PATHS['feature_scaler']
            if os.path.exists(scaler_path):
                saved_data = joblib.load(scaler_path)
                self.scalers = saved_data['scalers']
                self.label_encoders = saved_data['encoders']
                self.feature_names = saved_data['feature_names']
                logger.info("Scalers and encoders loaded successfully")
                logger.info(f"Loaded feature names: {self.feature_names}")
            else:
                logger.warning("No saved scalers/encoders found")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            self.is_trained = False
    
    def predict_match(self, home_team: str, away_team: str, league: str) -> Dict:
        """Predict outcome for a specific match"""
        if not self.is_trained:
            raise ValueError("Models not trained. Run train_models() first.")
        
        try:
            # Create feature vector for the match
            match_features = self._create_match_features(home_team, away_team, league)
            
            # Transform features
            X = self._transform_features(match_features)
            
            # Make prediction
            model = self.models['primary']
            prediction = model.predict(X)[0]
            probabilities = model.predict_proba(X)[0]
            
            # Map prediction to outcome
            outcome_map = {0: 'away_win', 1: 'draw', 2: 'home_win'}
            predicted_outcome = outcome_map.get(prediction, 'unknown')
            
            # Calculate confidence
            confidence = max(probabilities)
            
            # Predict goals
            goals_prediction = self._predict_goals(home_team, away_team, league)
            
            result = {
                'home_team': home_team,
                'away_team': away_team,
                'league': league,
                'predicted_outcome': predicted_outcome,
                'confidence': round(confidence, 3),
                'probabilities': {
                    'home_win': round(probabilities[2], 3),
                    'draw': round(probabilities[1], 3),
                    'away_win': round(probabilities[0], 3)
                },
                'predicted_goals': goals_prediction,
                'prediction_timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error predicting match: {e}")
            return {
                'error': str(e),
                'home_team': home_team,
                'away_team': away_team,
                'league': league
            }
    
    def _create_match_features(self, home_team: str, away_team: str, league: str) -> Dict:
        """Create feature vector for a specific match using real data"""
        try:
            # Get real team data from scraped data
            home_team_data = self.teams_data.get(home_team, {})
            away_team_data = self.teams_data.get(away_team, {})
            
            # Calculate real team form from historical matches
            home_form = self._calculate_team_form(home_team, datetime.now().strftime('%Y-%m-%d'), self.matches_data)
            away_form = self._calculate_team_form(away_team, datetime.now().strftime('%Y-%m-%d'), self.matches_data)
            
            # Calculate real head-to-head statistics
            h2h_stats = self._calculate_head_to_head(home_team, away_team, datetime.now().strftime('%Y-%m-%d'), self.matches_data)
            
            # Get league position from scraped data
            home_position = home_team_data.get('position', 10)
            away_position = away_team_data.get('position', 10)
            home_points = home_team_data.get('points', 30)
            away_points = away_team_data.get('points', 30)
            
            # Convert position and points to integers if they're strings
            try:
                home_position = int(home_position) if home_position != 'N/A' else 10
                away_position = int(away_position) if away_position != 'N/A' else 10
                home_points = int(home_points) if home_points != 'N/A' else 30
                away_points = int(away_points) if away_points != 'N/A' else 30
            except (ValueError, TypeError):
                home_position = 10
                away_position = 10
                home_points = 30
                away_points = 30
            
            # Create features that exactly match what was used during training
            # We need to ensure the order and names match exactly
            features = {}
            
            # Add features in the exact order they were used during training
            for feature_name in self.feature_names:
                if feature_name == 'home_team':
                    # For categorical features, we need to encode them the same way as during training
                    if 'home_team' in self.label_encoders:
                        features[feature_name] = self.label_encoders['home_team'].transform([home_team])[0]
                    else:
                        features[feature_name] = 0
                elif feature_name == 'away_team':
                    if 'away_team' in self.label_encoders:
                        features[feature_name] = self.label_encoders['away_team'].transform([away_team])[0]
                    else:
                        features[feature_name] = 0
                elif feature_name == 'league':
                    if 'league' in self.label_encoders:
                        features[feature_name] = self.label_encoders['league'].transform([league])[0]
                    else:
                        features[feature_name] = 0
                elif feature_name == 'home_score':
                    features[feature_name] = 0  # Placeholder for prediction
                elif feature_name == 'away_score':
                    features[feature_name] = 0  # Placeholder for prediction
                elif feature_name == 'total_goals':
                    features[feature_name] = 0  # Placeholder for prediction
                elif feature_name == 'goal_difference':
                    features[feature_name] = 0  # Placeholder for prediction
                elif feature_name == 'home_form_points':
                    features[feature_name] = home_form['points']
                elif feature_name == 'home_form_goals_for':
                    features[feature_name] = home_form['goals_for']
                elif feature_name == 'home_form_goals_against':
                    features[feature_name] = home_form['goals_against']
                elif feature_name == 'home_form_wins':
                    features[feature_name] = home_form['wins']
                elif feature_name == 'away_form_points':
                    features[feature_name] = away_form['points']
                elif feature_name == 'away_form_goals_for':
                    features[feature_name] = away_form['goals_for']
                elif feature_name == 'away_form_goals_against':
                    features[feature_name] = away_form['goals_against']
                elif feature_name == 'away_form_wins':
                    features[feature_name] = away_form['wins']
                elif feature_name == 'h2h_home_wins':
                    features[feature_name] = h2h_stats['home_wins']
                elif feature_name == 'h2h_away_wins':
                    features[feature_name] = h2h_stats['away_wins']
                elif feature_name == 'h2h_draws':
                    features[feature_name] = h2h_stats['draws']
                elif feature_name == 'h2h_home_goals':
                    features[feature_name] = h2h_stats['home_goals']
                elif feature_name == 'h2h_away_goals':
                    features[feature_name] = h2h_stats['away_goals']
                elif feature_name == 'home_league_position':
                    features[feature_name] = home_position
                elif feature_name == 'away_league_position':
                    features[feature_name] = away_position
                elif feature_name == 'home_points':
                    features[feature_name] = home_points
                elif feature_name == 'away_points':
                    features[feature_name] = away_points
                else:
                    # For any other features, use default value
                    features[feature_name] = 0
            
            logger.info(f"Created features: {list(features.keys())}")
            
            return features
            
        except Exception as e:
            logger.warning(f"Error creating real match features: {e}, using fallback")
            # Fallback to reasonable defaults if real data fails
            return {
                'home_team': home_team,
                'away_team': away_team,
                'league': league,
                'home_score': 0,
                'away_score': 0,
                'total_goals': 0,
                'goal_difference': 0,
                'home_form_points': 15,
                'home_form_goals_for': 10,
                'home_form_goals_against': 10,
                'home_form_wins': 5,
                'away_form_points': 12,
                'away_form_goals_for': 8,
                'away_form_goals_against': 12,
                'away_form_wins': 4,
                'h2h_home_wins': 2,
                'h2h_away_wins': 1,
                'h2h_draws': 1,
                'h2h_home_goals': 6,
                'h2h_away_goals': 4,
                'home_league_position': 8,
                'away_league_position': 12,
                'home_points': 45,
                'away_points': 35
            }
    
    def _transform_features(self, features: Dict) -> pd.DataFrame:
        """Transform features using saved scalers and encoders"""
        logger.info(f"Transforming features: {list(features.keys())}")
        logger.info(f"Expected feature names: {self.feature_names}")
        
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # Since we now create features in the correct encoded format,
        # we only need to scale numerical variables
        if 'numerical' in self.scalers:
            numerical_columns = df.select_dtypes(include=['number']).columns
            df[numerical_columns] = self.scalers['numerical'].transform(df[numerical_columns])
        
        # Ensure correct feature order and handle missing columns
        missing_columns = set(self.feature_names) - set(df.columns)
        for col in missing_columns:
            df[col] = 0  # Fill missing columns with default values
        
        # Reorder columns to match training order exactly
        df = df[self.feature_names]
        
        logger.info(f"Final transformed features shape: {df.shape}")
        return df
    
    def _predict_goals(self, home_team: str, away_team: str, league: str) -> Dict:
        """Predict goals for both teams using real data"""
        try:
            # Get real team form data
            home_form = self._calculate_team_form(home_team, datetime.now().strftime('%Y-%m-%d'), self.matches_data)
            away_form = self._calculate_team_form(away_team, datetime.now().strftime('%Y-%m-%d'), self.matches_data)
            
            # Calculate average goals per game for each team
            home_avg_goals_for = home_form['goals_for'] / max(home_form['wins'] * 3, 1)
            home_avg_goals_against = home_form['goals_against'] / max(home_form['wins'] * 3, 1)
            away_avg_goals_for = away_form['goals_for'] / max(away_form['wins'] * 3, 1)
            away_avg_goals_against = away_form['goals_against'] / max(away_form['wins'] * 3, 1)
            
            # Apply home advantage factor
            home_advantage = 1.2
            
            # Predict goals using Poisson distribution with real averages
            home_goals = max(0, int(home_avg_goals_for * home_advantage))
            away_goals = max(0, int(away_avg_goals_for))
            
            # Ensure at least some goals (football matches rarely end 0-0)
            if home_goals == 0 and away_goals == 0:
                home_goals = 1
                away_goals = 1
            
            return {
                'home_goals': home_goals,
                'away_goals': away_goals,
                'total_goals': home_goals + away_goals
            }
            
        except Exception as e:
            logger.warning(f"Error predicting goals with real data: {e}, using fallback")
            # Fallback prediction
            home_goals = max(0, int(1.5))
            away_goals = max(0, int(1.2))
            
            return {
                'home_goals': home_goals,
                'away_goals': away_goals,
                'total_goals': home_goals + away_goals
            }
    
    def get_model_performance(self) -> Dict:
        """Get performance metrics for all trained models"""
        if not self.is_trained:
            return {'error': 'Models not trained'}
        
        performance = {}
        for name, model_data in self.models.items():
            if isinstance(model_data, dict) and 'cv_score' in model_data:
                performance[name] = {
                    'train_score': model_data['train_score'],
                    'test_score': model_data['test_score'],
                    'cv_score': model_data['cv_score']
                }
        
        return performance

def train_and_test():
    """Function to train and test the ML engine"""
    logger.info("Starting ML engine training and testing...")
    
    # Initialize engine
    engine = SoccerMLEngine()
    
    try:
        # Train models
        engine.train_models()
        
        # Test prediction
        test_prediction = engine.predict_match(
            home_team="Manchester City",
            away_team="Arsenal",
            league="Premier League"
        )
        
        logger.info("Test prediction result:")
        logger.info(json.dumps(test_prediction, indent=2))
        
        # Get model performance
        performance = engine.get_model_performance()
        logger.info("Model performance:")
        logger.info(json.dumps(performance, indent=2))
        
        logger.info("ML engine training and testing completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training/testing: {e}")

if __name__ == "__main__":
    train_and_test()
