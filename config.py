"""
Configuration file for Soccer Predictor Pro
"""

import os
from datetime import datetime, timedelta

# Application Settings
APP_NAME = "Soccer Predictor Pro"
DEBUG = True
HOST = "localhost"
PORT = 5000

# Data Sources
DATA_SOURCES = {
    "laliga": {
        "name": "La Liga",
        "country": "Spain",
        "scraping_urls": [
            "https://www.laliga.com/en-GB",
            "https://www.transfermarkt.com/laliga/tabelle/wettbewerb/ES1"
        ]
    },
    "premier_league": {
        "name": "Premier League",
        "country": "England",
        "scraping_urls": [
            "https://www.premierleague.com/",
            "https://www.transfermarkt.com/premier-league/tabelle/wettbewerb/GB1"
        ]
    },
    "bundesliga": {
        "name": "Bundesliga",
        "country": "Germany",
        "scraping_urls": [
            "https://www.bundesliga.com/en/",
            "https://www.transfermarkt.com/bundesliga/tabelle/wettbewerb/L1"
        ]
    }
}

# Machine Learning Settings
ML_CONFIG = {
    "model_type": "ensemble",  # ensemble, random_forest, xgboost, neural_network
    "test_size": 0.2,
    "random_state": 42,
    "cross_validation_folds": 5,
    "feature_importance_threshold": 0.01,
    "retrain_frequency_days": 7,
    "min_training_samples": 1000
}

# Feature Engineering
FEATURES = {
    "team_form": {
        "last_matches": 10,
        "weight_decay": 0.9
    },
    "head_to_head": {
        "max_history": 20,
        "recent_weight": 0.7
    },
    "home_away": {
        "home_advantage_multiplier": 1.1,
        "away_penalty_multiplier": 0.9
    },
    "goals": {
        "scoring_window": 15,
        "conceding_window": 15
    }
}

# Scraping Settings
SCRAPING_CONFIG = {
    "request_delay": 2,  # seconds between requests
    "max_retries": 3,
    "timeout": 30,
    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# Data Storage
DATA_DIR = "data"
MODELS_DIR = "models"
LOGS_DIR = "logs"

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# File Paths
PATHS = {
    "teams_data": os.path.join(DATA_DIR, "teams.json"),
    "matches_data": os.path.join(DATA_DIR, "matches.json"),
    "league_tables": os.path.join(DATA_DIR, "league_tables.json"),
    "predictions_data": os.path.join(DATA_DIR, "predictions.json"),
    "model_file": os.path.join(MODELS_DIR, "soccer_predictor_model.pkl"),
    "feature_scaler": os.path.join(MODELS_DIR, "feature_scaler.pkl"),
    "log_file": os.path.join(LOGS_DIR, "app.log")
}

# Update Frequencies
UPDATE_FREQUENCIES = {
    "live_scores": 60,  # seconds
    "odds": 300,  # 5 minutes
    "team_stats": 3600,  # 1 hour
    "model_retraining": 604800  # 1 week
}

# Prediction Settings
PREDICTION_CONFIG = {
    "confidence_threshold": 0.6,
    "max_upcoming_matches": 50,
    "show_odds": True,
    "show_confidence": True
}

# Web Interface
UI_CONFIG = {
    "theme": "dark",  # dark, light
    "refresh_interval": 30,  # seconds
    "max_displayed_matches": 20,
    "show_advanced_stats": True
}

# Logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "max_file_size": "10MB",
    "backup_count": 5
}
