"""
Main Flask Application for Soccer Predictor Pro
Provides web interface and API endpoints for soccer predictions
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import logging
import json
import os
from datetime import datetime
import config
from data_scraper import RealSoccerDataScraper, scrape_and_save_real_data
from ml_engine import SoccerMLEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for scraper and ML engine
scraper = None
ml_engine = None

def initialize_app():
    """Initialize the application with data scraper and ML engine"""
    global scraper, ml_engine
    
    logger.info("Initializing Soccer Predictor Pro...")
    
    try:
        # Initialize data scraper
        scraper = RealSoccerDataScraper()
        
        # Initialize ML engine
        ml_engine = SoccerMLEngine()
        
        # Check if we have trained models
        if not ml_engine.is_trained:
            logger.info("No trained models found. Training new models...")
            
            # Check if we have data files
            if not os.path.exists(config.PATHS['teams_data']) or not os.path.exists(config.PATHS['matches_data']):
                logger.info("No data files found. Starting real data scraping...")
                
                # Scrape real data from the web
                scraped_data = scrape_and_save_real_data()
                if scraped_data:
                    logger.info("Real data scraped successfully!")
                else:
                    logger.warning("Failed to scrape real data, using fallback")
            
            # Load data into ML engine
            ml_engine.load_data()
            
            # Train models
            ml_engine.train_models()
            logger.info("Models trained successfully!")
        else:
            logger.info("Existing models loaded successfully!")
        
        logger.info("Application initialization completed!")
        
    except Exception as e:
        logger.error(f"Error during initialization: {e}")
        raise

# Initialize the application
initialize_app()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/leagues')
def get_leagues():
    """Get available leagues"""
    leagues = [
        {'id': 'premier_league', 'name': 'Premier League', 'country': 'England', 'flag': '🏴󠁧󠁢󠁥󠁮󠁧󠁿'},
        {'id': 'la_liga', 'name': 'La Liga', 'country': 'Spain', 'flag': '🇪🇸'},
        {'id': 'bundesliga', 'name': 'Bundesliga', 'country': 'Germany', 'flag': '🇩🇪'}
    ]
    return jsonify(leagues)

@app.route('/api/teams/<league>')
def get_teams(league):
    """Get teams for a specific league"""
    try:
        if not ml_engine or not ml_engine.teams_data:
            return jsonify([])
        
        # Filter teams by league
        league_teams = []
        for team_name, team_data in ml_engine.teams_data.items():
            if team_data.get('league') == league.replace('_', ' ').title():
                league_teams.append(team_name)
        
        return jsonify(league_teams)
        
    except Exception as e:
        logger.error(f"Error getting teams for {league}: {e}")
        return jsonify([])

@app.route('/api/predict', methods=['POST'])
def predict_match():
    """Predict match outcome"""
    try:
        data = request.get_json()
        home_team = data.get('home_team')
        away_team = data.get('away_team')
        league = data.get('league')
        
        if not all([home_team, away_team, league]):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Make prediction
        prediction = ml_engine.predict_match(home_team, away_team, league)
        
        # Save prediction
        save_prediction(prediction)
        
        return jsonify(prediction)
        
    except Exception as e:
        logger.error(f"Error predicting match: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/upcoming-matches')
def get_upcoming_matches():
    """Get upcoming matches"""
    try:
        if not scraper:
            return jsonify([])
        
        upcoming_matches = scraper.scrape_upcoming_matches()
        return jsonify(upcoming_matches)
        
    except Exception as e:
        logger.error(f"Error getting upcoming matches: {e}")
        return jsonify([])

@app.route('/api/live-odds')
def get_live_odds():
    """Get live betting odds"""
    try:
        if not scraper:
            return jsonify([])
        
        live_odds = scraper.scrape_live_odds()
        return jsonify(live_odds)
        
    except Exception as e:
        logger.error(f"Error getting live odds: {e}")
        return jsonify([])

@app.route('/api/team-stats/<team_name>')
def get_team_stats(team_name):
    """Get team statistics"""
    try:
        if not scraper:
            return jsonify({})
        
        # For now, return basic team info since we don't have detailed stats scraping yet
        team_stats = {
            'team_name': team_name,
            'league': 'Unknown',
            'position': 'N/A',
            'points': 'N/A',
            'matches_played': 'N/A',
            'goals_for': 'N/A',
            'goals_against': 'N/A',
            'form': 'N/A',
            'last_updated': datetime.now().isoformat()
        }
        return jsonify(team_stats)
        
    except Exception as e:
        logger.error(f"Error getting team stats for {team_name}: {e}")
        return jsonify({})

@app.route('/api/model-performance')
def get_model_performance():
    """Get ML model performance metrics"""
    try:
        if not ml_engine:
            return jsonify({'error': 'ML engine not initialized'})
        
        performance = ml_engine.get_model_performance()
        return jsonify(performance)
        
    except Exception as e:
        logger.error(f"Error getting model performance: {e}")
        return jsonify({'error': str(e)})

@app.route('/api/retrain-models', methods=['POST'])
def retrain_models():
    """Retrain ML models with new data"""
    try:
        if not ml_engine:
            return jsonify({'error': 'ML engine not initialized'}), 500
        
        # Retrain models
        ml_engine.train_models()
        
        return jsonify({'message': 'Models retrained successfully'})
        
    except Exception as e:
        logger.error(f"Error retraining models: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/scrape-data', methods=['POST'])
def scrape_new_data():
    """Trigger new data scraping"""
    try:
        if not scraper:
            return jsonify({'error': 'Scraper not initialized'}), 500
        
        # Scrape new data
        scraped_data = scrape_and_save_real_data()
        
        if scraped_data:
            # Reload data in ML engine
            ml_engine.load_data()
            return jsonify({'message': 'Data scraped successfully', 'teams': len(scraped_data['teams']), 'matches': len(scraped_data['matches'])})
        else:
            return jsonify({'error': 'Failed to scrape data'}), 500
        
    except Exception as e:
        logger.error(f"Error scraping data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'ml_engine_ready': ml_engine.is_trained if ml_engine else False,
        'scraper_ready': scraper is not None
    })

def save_prediction(prediction):
    """Save prediction to file"""
    try:
        predictions_file = config.PATHS['predictions_data']
        
        # Load existing predictions
        if os.path.exists(predictions_file):
            with open(predictions_file, 'r') as f:
                predictions = json.load(f)
        else:
            predictions = []
        
        # Add new prediction
        predictions.append(prediction)
        
        # Save updated predictions
        with open(predictions_file, 'w') as f:
            json.dump(predictions, f, indent=2)
            
    except Exception as e:
        logger.error(f"Error saving prediction: {e}")

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG
    )
