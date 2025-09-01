#!/usr/bin/env python3
"""
Startup script for Soccer Predictor Pro
This script initializes the application and starts the Flask server
"""

import os
import sys
import logging
from datetime import datetime

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    """Main startup function"""
    print("⚽ Starting Soccer Predictor Pro...")
    print("=" * 50)
    
    try:
        # Check if required directories exist
        required_dirs = ['data', 'models', 'logs', 'templates']
        for directory in required_dirs:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"✅ Created directory: {directory}")
        
        # Check if we have the required data and models
        if not os.path.exists('data/matches.json'):
            print("❌ No match data found. Please run the data scraper first:")
            print("   python advanced_scraper.py")
            return
        
        if not os.path.exists('models/best_model.pkl'):
            print("❌ No trained models found. Please run the ML trainer first:")
            print("   python advanced_ml_trainer.py")
            return
        
        print("✅ Data and models found!")
        
        # Import and start the Flask app
        print("🚀 Starting Flask application...")
        from app import app
        
        print("✅ Application started successfully!")
        print("🌐 Open your browser and navigate to: http://localhost:5000")
        print("⏹️  Press Ctrl+C to stop the application")
        print("=" * 50)
        
        # Start the Flask app
        app.run(
            host='localhost',
            port=5000,
            debug=True
        )
        
    except KeyboardInterrupt:
        print("\n⏹️  Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        logging.error(f"Startup error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
