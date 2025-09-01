#!/usr/bin/env python3
"""
Demo script for Soccer Predictor Pro
Tests all components and demonstrates the system capabilities
"""

import os
import sys
import json
import time
from datetime import datetime, timedelta

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def print_header(title):
    """Print a formatted header"""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

def print_section(title):
    """Print a formatted section"""
    print(f"\n--- {title} ---")

def print_success(message):
    """Print a success message"""
    print(f"✅ {message}")

def print_error(message):
    """Print an error message"""
    print(f"❌ {message}")

def print_info(message):
    """Print an info message"""
    print(f"ℹ️  {message}")

def test_data_generation():
    """Test data generation functionality"""
    print_section("Testing Data Generation")
    
    try:
        from data_scraper import generate_mock_data
        
        print_info("Generating mock soccer data...")
        teams, matches = generate_mock_data()
        
        print_success(f"Generated {len(teams)} teams")
        print_success(f"Generated {len(matches)} matches")
        
        # Check if files were created
        if os.path.exists('data/teams.json'):
            print_success("Teams data file created")
        else:
            print_error("Teams data file not created")
            
        if os.path.exists('data/matches.json'):
            print_success("Matches data file created")
        else:
            print_error("Matches data file not created")
            
        return True
        
    except Exception as e:
        print_error(f"Data generation failed: {e}")
        return False

def test_ml_engine():
    """Test ML engine functionality"""
    print_section("Testing ML Engine")
    
    try:
        from ml_engine import SoccerMLEngine
        
        print_info("Initializing ML engine...")
        ml_engine = SoccerMLEngine()
        
        print_info("Training ML models...")
        ml_engine.train_models()
        
        print_success("ML models trained successfully")
        
        # Test prediction
        print_info("Testing match prediction...")
        prediction = ml_engine.predict_match(
            home_team="Manchester City",
            away_team="Arsenal",
            league="Premier League"
        )
        
        if 'error' not in prediction:
            print_success("Match prediction successful")
            print(f"   Predicted outcome: {prediction['predicted_outcome']}")
            print(f"   Confidence: {prediction['confidence']:.1%}")
            print(f"   Home goals: {prediction['predicted_goals']['home_goals']}")
            print(f"   Away goals: {prediction['predicted_goals']['away_goals']}")
        else:
            print_error(f"Prediction failed: {prediction['error']}")
            return False
        
        # Test model performance
        performance = ml_engine.get_model_performance()
        print_info("Model performance:")
        for model_name, metrics in performance.items():
            if isinstance(metrics, dict) and 'cv_score' in metrics:
                print(f"   {model_name}: CV Score = {metrics['cv_score']:.3f}")
        
        return True
        
    except Exception as e:
        print_error(f"ML engine test failed: {e}")
        return False

def test_data_scraper():
    """Test data scraper functionality"""
    print_section("Testing Data Scraper")
    
    try:
        from data_scraper import SoccerDataScraper
        
        print_info("Initializing data scraper...")
        scraper = SoccerDataScraper()
        
        # Test team scraping
        print_info("Testing team data scraping...")
        for league in ['premier_league', 'laliga', 'bundesliga']:
            teams = scraper.scrape_team_data(league)
            print(f"   {league}: {len(teams)} teams found")
        
        # Test match scraping
        print_info("Testing match data scraping...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        
        for league in ['premier_league', 'laliga', 'bundesliga']:
            matches = scraper.scrape_match_data(league, start_date, end_date)
            print(f"   {league}: {len(matches)} matches found")
        
        # Test odds scraping
        print_info("Testing odds scraping...")
        odds = scraper.scrape_odds("test_match")
        if odds:
            print_success("Odds scraping successful")
            print(f"   Home win: {odds['home_win']}")
            print(f"   Draw: {odds['draw']}")
            print(f"   Away win: {odds['away_win']}")
        
        # Test team stats
        print_info("Testing team stats scraping...")
        stats = scraper.scrape_team_stats("Manchester City", "Premier League")
        if stats:
            print_success("Team stats scraping successful")
            print(f"   Position: {stats['position']}")
            print(f"   Points: {stats['points']}")
            print(f"   Goals for: {stats['goals_for']}")
        
        scraper.close()
        return True
        
    except Exception as e:
        print_error(f"Data scraper test failed: {e}")
        return False

def test_api_endpoints():
    """Test API endpoints"""
    print_section("Testing API Endpoints")
    
    try:
        # Import Flask app
        from app import app
        
        # Create test client
        with app.test_client() as client:
            
            # Test health endpoint
            print_info("Testing health endpoint...")
            response = client.get('/api/health')
            if response.status_code == 200:
                print_success("Health endpoint working")
                health_data = response.get_json()
                print(f"   Status: {health_data['status']}")
                print(f"   ML Engine: {'Ready' if health_data['ml_engine_ready'] else 'Not Ready'}")
            else:
                print_error(f"Health endpoint failed: {response.status_code}")
            
            # Test leagues endpoint
            print_info("Testing leagues endpoint...")
            response = client.get('/api/leagues')
            if response.status_code == 200:
                print_success("Leagues endpoint working")
                leagues = response.get_json()
                print(f"   Found {len(leagues)} leagues")
            else:
                print_error(f"Leagues endpoint failed: {response.status_code}")
            
            # Test teams endpoint
            print_info("Testing teams endpoint...")
            response = client.get('/api/teams/premier_league')
            if response.status_code == 200:
                print_success("Teams endpoint working")
                teams = response.get_json()
                print(f"   Found {len(teams)} teams in Premier League")
            else:
                print_error(f"Teams endpoint failed: {response.status_code}")
            
            # Test upcoming matches endpoint
            print_info("Testing upcoming matches endpoint...")
            response = client.get('/api/upcoming-matches')
            if response.status_code == 200:
                print_success("Upcoming matches endpoint working")
                matches = response.get_json()
                print(f"   Found {len(matches)} upcoming matches")
            else:
                print_error(f"Upcoming matches endpoint failed: {response.status_code}")
            
            # Test live odds endpoint
            print_info("Testing live odds endpoint...")
            response = client.get('/api/live-odds')
            if response.status_code == 200:
                print_success("Live odds endpoint working")
                odds = response.get_json()
                print(f"   Found {len(odds)} odds entries")
            else:
                print_error(f"Live odds endpoint failed: {response.status_code}")
        
        return True
        
    except Exception as e:
        print_error(f"API testing failed: {e}")
        return False

def test_prediction_workflow():
    """Test complete prediction workflow"""
    print_section("Testing Complete Prediction Workflow")
    
    try:
        from app import app
        
        with app.test_client() as client:
            # Test prediction endpoint
            print_info("Testing prediction endpoint...")
            prediction_data = {
                'home_team': 'Manchester City',
                'away_team': 'Arsenal',
                'league': 'Premier League'
            }
            
            response = client.post('/api/predict', 
                                json=prediction_data,
                                content_type='application/json')
            
            if response.status_code == 200:
                print_success("Prediction endpoint working")
                prediction = response.get_json()
                
                if 'error' not in prediction:
                    print(f"   Predicted outcome: {prediction['predicted_outcome']}")
                    print(f"   Confidence: {prediction['confidence']:.1%}")
                    print(f"   Home goals: {prediction['predicted_goals']['home_goals']}")
                    print(f"   Away goals: {prediction['predicted_goals']['away_goals']}")
                else:
                    print_error(f"Prediction failed: {prediction['error']}")
                    return False
            else:
                print_error(f"Prediction endpoint failed: {response.status_code}")
                return False
        
        return True
        
    except Exception as e:
        print_error(f"Prediction workflow test failed: {e}")
        return False

def run_performance_tests():
    """Run performance tests"""
    print_section("Performance Testing")
    
    try:
        from ml_engine import SoccerMLEngine
        
        print_info("Testing prediction speed...")
        ml_engine = SoccerMLEngine()
        
        # Load models if not already loaded
        if not ml_engine.is_trained:
            print_info("Models not loaded, loading now...")
            ml_engine.load_models()
        
        # Test prediction speed
        start_time = time.time()
        for i in range(10):
            prediction = ml_engine.predict_match(
                home_team=f"Team {i}",
                away_team=f"Team {i+1}",
                league="Premier League"
            )
        
        end_time = time.time()
        avg_time = (end_time - start_time) / 10
        
        print_success(f"Average prediction time: {avg_time:.3f} seconds")
        
        if avg_time < 1.0:
            print_success("Performance: Excellent (< 1 second)")
        elif avg_time < 2.0:
            print_success("Performance: Good (< 2 seconds)")
        else:
            print_error(f"Performance: Slow ({avg_time:.3f} seconds)")
        
        return True
        
    except Exception as e:
        print_error(f"Performance testing failed: {e}")
        return False

def main():
    """Main demo function"""
    print_header("Soccer Predictor Pro - System Demo")
    
    print_info("This demo will test all components of the soccer prediction system")
    print_info("Starting comprehensive system test...")
    
    # Track test results
    test_results = {}
    
    # Run all tests
    test_results['data_generation'] = test_data_generation()
    test_results['ml_engine'] = test_ml_engine()
    test_results['data_scraper'] = test_data_scraper()
    test_results['api_endpoints'] = test_api_endpoints()
    test_results['prediction_workflow'] = test_prediction_workflow()
    test_results['performance'] = run_performance_tests()
    
    # Print summary
    print_header("Demo Results Summary")
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    print(f"Tests Passed: {passed_tests}/{total_tests}")
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {test_name.replace('_', ' ').title()}: {status}")
    
    if passed_tests == total_tests:
        print_success("All tests passed! System is working correctly.")
        print_info("You can now run the application with: python start.py")
    else:
        print_error("Some tests failed. Please check the errors above.")
        print_info("Fix the issues before running the main application.")
    
    print_header("Demo Complete")

if __name__ == "__main__":
    main()

