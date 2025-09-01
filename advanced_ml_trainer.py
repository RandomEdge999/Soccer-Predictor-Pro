#!/usr/bin/env python3
"""
Advanced ML Trainer - Console Application
Trains quant-level mathematical models using all available computer resources
Shows real-time training progress and advanced analytics
"""

import pandas as pd
import numpy as np
import json
import logging
import time
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import psutil
import GPUtil
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Advanced ML libraries
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, TimeSeriesSplit, learning_curve, validation_curve
)
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, RFE, RFECV,
    SelectFromModel, VarianceThreshold
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, cohen_kappa_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
import config

# Advanced analytics
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, pearsonr, spearmanr
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AdvancedMLTrainer:
    """Advanced ML trainer with quant-level mathematical models"""
    
    def __init__(self):
        self.data = {}
        self.models = {}
        self.feature_importance = {}
        self.performance_metrics = {}
        self.training_history = []
        self.best_model = None
        self.best_score = 0
        self.cpu_count = mp.cpu_count()
        self.memory_gb = psutil.virtual_memory().total / (1024**3)
        
        # Get GPU info if available
        try:
            gpus = GPUtil.getGPUs()
            self.gpu_count = len(gpus)
            self.gpu_names = [gpu.name for gpu in gpus]
        except:
            self.gpu_count = 0
            self.gpu_names = []
        
        print(f"🖥️  System Resources:")
        print(f"   CPU Cores: {self.cpu_count}")
        print(f"   Memory: {self.memory_gb:.1f} GB")
        print(f"   GPUs: {self.gpu_count} ({', '.join(self.gpu_names) if self.gpu_names else 'None'})")
        print()
    
    def load_comprehensive_data(self):
        """Load all scraped data"""
        print("📊 Loading Comprehensive Data...")
        
        data_files = [
            'teams.json', 'matches.json', 'players.json', 'league_tables.json',
            'team_stats.json', 'head_to_head.json', 'form_data.json',
            'injury_data.json', 'transfer_data.json', 'coaching_data.json',
            'stadium_data.json', 'weather_data.json', 'referee_data.json'
        ]
        
        for filename in data_files:
            filepath = os.path.join('data', filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        self.data[filename.replace('.json', '')] = json.load(f)
                    print(f"  ✅ Loaded: {filename}")
                except Exception as e:
                    print(f"  ❌ Error loading {filename}: {e}")
            else:
                print(f"  ⚠️  Not found: {filename}")
        
        print(f"\n📈 Data Summary:")
        for key, value in self.data.items():
            if isinstance(value, dict):
                print(f"   {key}: {len(value)} items")
            elif isinstance(value, list):
                print(f"   {key}: {len(value)} items")
    
    def engineer_advanced_features(self):
        """Engineer advanced features using comprehensive data"""
        print("\n🔧 Engineering Advanced Features...")
        
        # Start with basic match features
        features_list = []
        
        if 'matches' in self.data and self.data['matches']:
            print(f"  📊 Processing {len(self.data['matches'])} matches...")
            
            for i, match in enumerate(tqdm(self.data['matches'], desc="Feature Engineering")):
                try:
                    match_features = self.create_advanced_match_features(match)
                    if match_features:
                        features_list.append(match_features)
                except Exception as e:
                    logger.warning(f"Error processing match {i}: {e}")
                    continue
                
                # Show progress every 100 matches
                if (i + 1) % 100 == 0:
                    print(f"    Processed {i + 1}/{len(self.data['matches'])} matches")
        
        if not features_list:
            print("  ⚠️  No features could be engineered. Creating synthetic data...")
            features_list = self.create_synthetic_features()
        
        # Convert to DataFrame
        self.features_df = pd.DataFrame(features_list)
        print(f"  ✅ Engineered {len(self.features_df)} feature vectors with {len(self.features_df.columns)} features")
        
        # Show feature summary
        print(f"\n📋 Feature Summary:")
        print(f"   Total samples: {len(self.features_df)}")
        print(f"   Total features: {len(self.features_df.columns)}")
        print(f"   Memory usage: {self.features_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        return self.features_df
    
    def create_advanced_match_features(self, match: Dict) -> Optional[Dict]:
        """Create advanced features for a single match"""
        try:
            home_team = match.get('home_team', '')
            away_team = match.get('away_team', '')
            league = match.get('league', '')
            
            if not all([home_team, away_team, league]):
                return None
            
            # Basic match features
            features = {
                'home_team': home_team,
                'away_team': away_team,
                'league': league,
                'match_id': f"{home_team}_{away_team}_{league}_{hash(match.get('date', ''))}"
            }
            
            # Team form features (last 10 matches)
            home_form = self.calculate_team_form(home_team, league)
            away_form = self.calculate_team_form(away_team, league)
            
            features.update({
                'home_form_points': home_form['points'],
                'home_form_goals_for': home_form['goals_for'],
                'home_form_goals_against': home_form['goals_against'],
                'home_form_wins': home_form['wins'],
                'home_form_draws': home_form['draws'],
                'home_form_losses': home_form['losses'],
                'home_form_clean_sheets': home_form['clean_sheets'],
                'home_form_failed_to_score': home_form['failed_to_score'],
                
                'away_form_points': away_form['points'],
                'away_form_goals_for': away_form['goals_for'],
                'away_form_goals_against': away_form['goals_against'],
                'away_form_wins': away_form['wins'],
                'away_form_draws': away_form['draws'],
                'away_form_losses': away_form['losses'],
                'away_form_clean_sheets': away_form['clean_sheets'],
                'away_form_failed_to_score': away_form['failed_to_score']
            })
            
            # Head-to-head features
            h2h_stats = self.calculate_head_to_head(home_team, away_team, league)
            features.update({
                'h2h_home_wins': h2h_stats['home_wins'],
                'h2h_away_wins': h2h_stats['away_wins'],
                'h2h_draws': h2h_stats['draws'],
                'h2h_home_goals': h2h_stats['home_goals'],
                'h2h_away_goals': h2h_stats['away_goals'],
                'h2h_total_matches': h2h_stats['total_matches']
            })
            
            # League position features
            home_position = self.get_team_position(home_team, league)
            away_position = self.get_team_position(away_team, league)
            
            features.update({
                'home_league_position': home_position['position'],
                'home_points': home_position['points'],
                'home_matches_played': home_position['matches_played'],
                'home_goal_difference': home_position['goal_difference'],
                
                'away_league_position': away_position['position'],
                'away_points': away_position['points'],
                'away_matches_played': away_position['matches_played'],
                'away_goal_difference': away_position['goal_difference']
            })
            
            # Advanced statistical features
            features.update({
                'position_difference': home_position['position'] - away_position['position'],
                'points_difference': home_position['points'] - away_position['points'],
                'form_difference': home_form['points'] - away_form['points'],
                'goals_for_difference': home_form['goals_for'] - away_form['goals_for'],
                'goals_against_difference': home_form['goals_against'] - away_form['goals_against']
            })
            
            # Target variable (match outcome)
            if 'home_score' in match and 'away_score' in match:
                home_score = match['home_score']
                away_score = match['away_score']
                
                if home_score > away_score:
                    features['outcome'] = 'home_win'
                elif home_score < away_score:
                    features['outcome'] = 'away_win'
                else:
                    features['outcome'] = 'draw'
                
                features['total_goals'] = home_score + away_score
                features['goal_difference'] = home_score - away_score
            else:
                # For upcoming matches, we'll predict these
                features['outcome'] = 'unknown'
                features['total_goals'] = 0
                features['goal_difference'] = 0
            
            return features
            
        except Exception as e:
            logger.warning(f"Error creating features for match: {e}")
            return None
    
    def calculate_team_form(self, team_name: str, league: str) -> Dict:
        """Calculate comprehensive team form"""
        try:
            # Default form stats
            default_form = {
                'points': 15, 'goals_for': 10, 'goals_against': 10,
                'wins': 5, 'draws': 0, 'losses': 5,
                'clean_sheets': 2, 'failed_to_score': 3
            }
            
            if 'matches' not in self.data:
                return default_form
            
            # Calculate form from recent matches
            recent_matches = []
            for match in self.data['matches']:
                if match.get('league') == league and match.get('status') == 'finished':
                    if match.get('home_team') == team_name or match.get('away_team') == team_name:
                        recent_matches.append(match)
            
            if len(recent_matches) < 5:
                return default_form
            
            # Calculate form statistics
            form_stats = {
                'points': 0, 'goals_for': 0, 'goals_against': 0,
                'wins': 0, 'draws': 0, 'losses': 0,
                'clean_sheets': 0, 'failed_to_score': 0
            }
            
            for match in recent_matches[-10:]:  # Last 10 matches
                if match.get('home_team') == team_name:
                    team_score = match.get('home_score', 0)
                    opponent_score = match.get('away_score', 0)
                    is_home = True
                else:
                    team_score = match.get('away_score', 0)
                    opponent_score = match.get('home_score', 0)
                    is_home = False
                
                form_stats['goals_for'] += team_score
                form_stats['goals_against'] += opponent_score
                
                if team_score > opponent_score:
                    form_stats['wins'] += 1
                    form_stats['points'] += 3
                elif team_score == opponent_score:
                    form_stats['draws'] += 1
                    form_stats['points'] += 1
                else:
                    form_stats['losses'] += 1
                
                if opponent_score == 0:
                    form_stats['clean_sheets'] += 1
                if team_score == 0:
                    form_stats['failed_to_score'] += 1
            
            return form_stats
            
        except Exception as e:
            logger.warning(f"Error calculating form for {team_name}: {e}")
            return {
                'points': 15, 'goals_for': 10, 'goals_against': 10,
                'wins': 5, 'draws': 0, 'losses': 5,
                'clean_sheets': 2, 'failed_to_score': 3
            }
    
    def calculate_head_to_head(self, home_team: str, away_team: str, league: str) -> Dict:
        """Calculate head-to-head statistics"""
        try:
            h2h_stats = {
                'home_wins': 0, 'away_wins': 0, 'draws': 0,
                'home_goals': 0, 'away_goals': 0, 'total_matches': 0
            }
            
            if 'matches' not in self.data:
                return h2h_stats
            
            for match in self.data['matches']:
                if (match.get('home_team') == home_team and match.get('away_team') == away_team and
                    match.get('league') == league and match.get('status') == 'finished'):
                    
                    h2h_stats['total_matches'] += 1
                    home_score = match.get('home_score', 0)
                    away_score = match.get('away_score', 0)
                    
                    h2h_stats['home_goals'] += home_score
                    h2h_stats['away_goals'] += away_score
                    
                    if home_score > away_score:
                        h2h_stats['home_wins'] += 1
                    elif home_score < away_score:
                        h2h_stats['away_wins'] += 1
                    else:
                        h2h_stats['draws'] += 1
            
            return h2h_stats
            
        except Exception as e:
            logger.warning(f"Error calculating H2H stats: {e}")
            return {
                'home_wins': 0, 'away_wins': 0, 'draws': 0,
                'home_goals': 0, 'away_goals': 0, 'total_matches': 0
            }
    
    def get_team_position(self, team_name: str, league: str) -> Dict:
        """Get team's current league position"""
        try:
            default_position = {
                'position': 10, 'points': 30, 'matches_played': 20, 'goal_difference': 0
            }
            
            if 'teams' in self.data and team_name in self.data['teams']:
                team_data = self.data['teams'][team_name]
                if 'league_table' in team_data:
                    table_data = team_data['league_table']
                    return {
                        'position': int(table_data.get('position', 10)),
                        'points': int(table_data.get('points', 30)),
                        'matches_played': 20,  # Default
                        'goal_difference': 0   # Default
                    }
            
            return default_position
            
        except Exception as e:
            logger.warning(f"Error getting position for {team_name}: {e}")
            return {
                'position': 10, 'points': 30, 'matches_played': 20, 'goal_difference': 0
            }
    
    def create_synthetic_features(self) -> List[Dict]:
        """Create synthetic features for testing when no real data is available"""
        print("  🔧 Creating synthetic features for testing...")
        
        features_list = []
        teams = ['Team A', 'Team B', 'Team C', 'Team D', 'Team E']
        leagues = ['Premier League', 'La Liga', 'Bundesliga']
        
        for i in range(1000):  # Create 1000 synthetic matches
            home_team = np.random.choice(teams)
            away_team = np.random.choice([t for t in teams if t != home_team])
            league = np.random.choice(leagues)
            
            features = {
                'home_team': home_team,
                'away_team': away_team,
                'league': league,
                'match_id': f"synth_{i}",
                
                # Synthetic form data
                'home_form_points': np.random.randint(0, 30),
                'home_form_goals_for': np.random.randint(5, 25),
                'home_form_goals_against': np.random.randint(5, 25),
                'home_form_wins': np.random.randint(0, 10),
                'home_form_draws': np.random.randint(0, 5),
                'home_form_losses': np.random.randint(0, 10),
                'home_form_clean_sheets': np.random.randint(0, 5),
                'home_form_failed_to_score': np.random.randint(0, 5),
                
                'away_form_points': np.random.randint(0, 30),
                'away_form_goals_for': np.random.randint(5, 25),
                'away_form_goals_against': np.random.randint(5, 25),
                'away_form_wins': np.random.randint(0, 10),
                'away_form_draws': np.random.randint(0, 5),
                'away_form_losses': np.random.randint(0, 10),
                'away_form_clean_sheets': np.random.randint(0, 5),
                'away_form_failed_to_score': np.random.randint(0, 5),
                
                # Synthetic H2H data
                'h2h_home_wins': np.random.randint(0, 5),
                'h2h_away_wins': np.random.randint(0, 5),
                'h2h_draws': np.random.randint(0, 3),
                'h2h_home_goals': np.random.randint(0, 15),
                'h2h_away_goals': np.random.randint(0, 15),
                'h2h_total_matches': np.random.randint(1, 10),
                
                # Synthetic position data
                'home_league_position': np.random.randint(1, 21),
                'home_points': np.random.randint(20, 80),
                'home_matches_played': np.random.randint(15, 25),
                'home_goal_difference': np.random.randint(-20, 30),
                
                'away_league_position': np.random.randint(1, 21),
                'away_points': np.random.randint(20, 80),
                'away_matches_played': np.random.randint(15, 25),
                'away_goal_difference': np.random.randint(-20, 30),
                
                # Synthetic outcomes
                'outcome': np.random.choice(['home_win', 'away_win', 'draw']),
                'total_goals': np.random.randint(0, 6),
                'goal_difference': np.random.randint(-3, 4)
            }
            
            # Calculate derived features
            features['position_difference'] = features['home_league_position'] - features['away_league_position']
            features['points_difference'] = features['home_points'] - features['away_points']
            features['form_difference'] = features['home_form_points'] - features['away_form_points']
            features['goals_for_difference'] = features['home_form_goals_for'] - features['away_form_goals_for']
            features['goals_against_difference'] = features['home_form_goals_against'] - features['away_form_goals_against']
            
            features_list.append(features)
        
        return features_list
    
    def prepare_training_data(self):
        """Prepare data for training"""
        print("\n📋 Preparing Training Data...")
        
        # Separate features and target
        target_column = 'outcome'
        if target_column not in self.features_df.columns:
            print("  ❌ Target column 'outcome' not found in features")
            return None, None
        
        # Remove rows with unknown outcomes
        self.features_df = self.features_df[self.features_df['outcome'] != 'unknown'].copy()
        
        if len(self.features_df) == 0:
            print("  ❌ No valid training data found")
            return None, None
        
        # Separate features and target
        feature_columns = [col for col in self.features_df.columns if col not in [target_column, 'match_id']]
        X = self.features_df[feature_columns]
        y = self.features_df[target_column]
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        self.label_encoders = {}
        
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale numerical features
        numerical_columns = X.select_dtypes(include=[np.number]).columns
        if len(numerical_columns) > 0:
            self.scaler = StandardScaler()
            X[numerical_columns] = self.scaler.fit_transform(X[numerical_columns])
        
        print(f"  ✅ Prepared training data: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"  📊 Target distribution:")
        target_counts = y.value_counts()
        for outcome, count in target_counts.items():
            print(f"     {outcome}: {count} ({count/len(y)*100:.1f}%)")
        
        return X, y
    
    def train_advanced_models(self, X, y):
        """Train multiple advanced ML models"""
        print("\n🚀 Training Advanced ML Models...")
        print("=" * 50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Define models to train
        models_to_train = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=8,
                random_state=42
            ),
            'Extra Trees': ExtraTreesClassifier(
                n_estimators=200, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1
            ),
            'SVM': SVC(
                C=1.0, kernel='rbf', gamma='scale', random_state=42,
                probability=True
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(100, 50, 25), activation='relu',
                solver='adam', alpha=0.0001, learning_rate='adaptive',
                max_iter=500, random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                C=1.0, max_iter=1000, random_state=42, n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10, min_samples_split=5, min_samples_leaf=2,
                random_state=42
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5, weights='uniform', algorithm='auto'
            ),
            'Gaussian Naive Bayes': GaussianNB(),
            'Linear Discriminant Analysis': LinearDiscriminantAnalysis(),
            'Quadratic Discriminant Analysis': QuadraticDiscriminantAnalysis()
        }
        
        # Train and evaluate each model
        best_model = None
        best_score = 0
        
        for name, model in tqdm(models_to_train.items(), desc="Training Models"):
            try:
                print(f"\n🔧 Training {name}...")
                start_time = time.time()
                
                # Train model
                model.fit(X_train, y_train)
                
                # Evaluate
                train_score = model.score(X_train, y_train)
                test_score = model.score(X_test, y_test)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X, y, cv=5, n_jobs=-1)
                cv_score = cv_scores.mean()
                cv_std = cv_scores.std()
                
                # Predictions for detailed metrics
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                
                # Calculate metrics
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                # ROC AUC if possible
                roc_auc = None
                if y_pred_proba is not None and len(np.unique(y_test)) == 2:
                    try:
                        roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
                    except:
                        pass
                
                training_time = time.time() - start_time
                
                # Store model and metrics
                self.models[name] = {
                    'model': model,
                    'train_score': train_score,
                    'test_score': test_score,
                    'cv_score': cv_score,
                    'cv_std': cv_std,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'training_time': training_time
                }
                
                # Track best model
                if cv_score > best_score:
                    best_score = cv_score
                    best_model = name
                
                # Display results
                print(f"  ✅ {name} Results:")
                print(f"     Train Score: {train_score:.4f}")
                print(f"     Test Score:  {test_score:.4f}")
                print(f"     CV Score:    {cv_score:.4f} ± {cv_std:.4f}")
                print(f"     Precision:   {precision:.4f}")
                print(f"     Recall:      {recall:.4f}")
                print(f"     F1 Score:    {f1:.4f}")
                if roc_auc:
                    print(f"     ROC AUC:     {roc_auc:.4f}")
                print(f"     Training Time: {training_time:.2f}s")
                
            except Exception as e:
                print(f"  ❌ Error training {name}: {e}")
                continue
        
        # Set best model
        if best_model:
            self.best_model = best_model
            self.best_score = best_score
            print(f"\n🏆 Best Model: {best_model} (CV Score: {best_score:.4f})")
        
        return best_model
    
    def save_models(self):
        """Save all trained models"""
        print("\n💾 Saving Models...")
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save best model
        if self.best_model and self.best_model in self.models:
            best_model_data = self.models[self.best_model]
            model_path = os.path.join('models', 'best_model.pkl')
            joblib.dump(best_model_data['model'], model_path)
            print(f"  ✅ Saved best model: {model_path}")
        
        # Save all models
        all_models_path = os.path.join('models', 'all_models.pkl')
        joblib.dump(self.models, all_models_path)
        print(f"  ✅ Saved all models: {all_models_path}")
        
        # Save preprocessing objects
        preprocessing_path = os.path.join('models', 'preprocessing.pkl')
        preprocessing_data = {
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'scaler': getattr(self, 'scaler', None)
        }
        joblib.dump(preprocessing_data, preprocessing_path)
        print(f"  ✅ Saved preprocessing: {preprocessing_path}")
        
        # Save performance metrics
        metrics_path = os.path.join('models', 'performance_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.models, f, indent=2, default=str)
        print(f"  ✅ Saved metrics: {metrics_path}")
    
    def generate_training_report(self):
        """Generate comprehensive training report"""
        print("\n📊 Generating Training Report...")
        
        # Create reports directory
        os.makedirs('reports', exist_ok=True)
        
        # Model comparison
        model_comparison = []
        for name, model_data in self.models.items():
            model_comparison.append({
                'Model': name,
                'CV Score': f"{model_data['cv_score']:.4f} ± {model_data['cv_std']:.4f}",
                'Test Score': f"{model_data['test_score']:.4f}",
                'Precision': f"{model_data['precision']:.4f}",
                'Recall': f"{model_data['recall']:.4f}",
                'F1 Score': f"{model_data['f1']:.4f}",
                'Training Time (s)': f"{model_data['training_time']:.2f}"
            })
        
        # Save comparison
        comparison_df = pd.DataFrame(model_comparison)
        comparison_path = os.path.join('reports', 'model_comparison.csv')
        comparison_df.to_csv(comparison_path, index=False)
        print(f"  ✅ Saved model comparison: {comparison_path}")
        
        # Feature importance for tree-based models
        feature_importance_data = {}
        for name, model_data in self.models.items():
            model = model_data['model']
            if hasattr(model, 'feature_importances_'):
                feature_importance_data[name] = dict(zip(self.feature_names, model.feature_importances_))
        
        if feature_importance_data:
            importance_path = os.path.join('reports', 'feature_importance.json')
            with open(importance_path, 'w') as f:
                json.dump(feature_importance_data, f, indent=2)
            print(f"  ✅ Saved feature importance: {importance_path}")
        
        # Training summary
        summary = {
            'total_samples': len(self.features_df),
            'total_features': len(self.feature_names),
            'best_model': self.best_model,
            'best_score': self.best_score,
            'training_timestamp': datetime.now().isoformat(),
            'system_info': {
                'cpu_cores': self.cpu_count,
                'memory_gb': self.memory_gb,
                'gpu_count': self.gpu_count,
                'gpu_names': self.gpu_names
            }
        }
        
        summary_path = os.path.join('reports', 'training_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"  ✅ Saved training summary: {summary_path}")
        
        print(f"\n📁 All reports saved to 'reports' directory")
    
    def run_complete_training(self):
        """Run complete training pipeline"""
        print("🚀 Advanced ML Training Pipeline")
        print("=" * 50)
        
        start_time = time.time()
        
        try:
            # Load data
            self.load_comprehensive_data()
            
            # Engineer features
            self.engineer_advanced_features()
            
            # Prepare training data
            X, y = self.prepare_training_data()
            if X is None or y is None:
                print("❌ Failed to prepare training data")
                return
            
            # Train models
            best_model = self.train_advanced_models(X, y)
            
            # Save models
            self.save_models()
            
            # Generate report
            self.generate_training_report()
            
            end_time = time.time()
            duration = end_time - start_time
            
            print(f"\n🎉 Training completed successfully in {duration:.2f} seconds!")
            print(f"🏆 Best model: {best_model}")
            print(f"📊 Best CV score: {self.best_score:.4f}")
            print(f"💾 Models saved to 'models' directory")
            print(f"📁 Reports saved to 'reports' directory")
            
        except Exception as e:
            print(f"\n❌ Error during training: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function"""
    print("🤖 Advanced ML Trainer for Soccer Predictions")
    print("=" * 50)
    print("This will train quant-level mathematical models using all available resources")
    print("Training may take several hours depending on data size and system performance")
    print()
    
    # User confirmation
    response = input("Do you want to start advanced ML training? (y/N): ")
    if response.lower() != 'y':
        print("Training cancelled.")
        return
    
    try:
        # Initialize trainer
        trainer = AdvancedMLTrainer()
        
        # Run complete training
        trainer.run_complete_training()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

