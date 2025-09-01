#!/usr/bin/env python3
"""
Master Pipeline - Complete Soccer Prediction System
Orchestrates data scraping, ML training, and web application
"""

import os
import sys
import time
import subprocess
import threading
from datetime import datetime

def print_banner():
    """Print application banner"""
    print("=" * 80)
    print("⚽ SOCCER PREDICTOR PRO - MASTER PIPELINE")
    print("=" * 80)
    print("🚀 Complete System: Data Scraping → ML Training → Web Application")
    print("=" * 80)

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("🔍 Checking Dependencies...")
    
    required_packages = [
        ('requests', 'requests'),
        ('beautifulsoup4', 'bs4'),
        ('selenium', 'selenium'),
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('scikit-learn', 'sklearn'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('tqdm', 'tqdm'),
        ('psutil', 'psutil')
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"  ✅ {package_name}")
        except ImportError:
            print(f"  ❌ {package_name} - MISSING")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install " + " ".join(missing_packages))
        return False
    
    print("  ✅ All dependencies are installed!")
    return True

def run_data_scraping():
    """Run comprehensive data scraping"""
    print("\n🌐 STEP 1: COMPREHENSIVE DATA SCRAPING")
    print("-" * 50)
    print("This will scrape data from every corner of the web")
    print("It may take several hours to complete...")
    print()
    
    response = input("Do you want to start data scraping? (y/N): ")
    if response.lower() != 'y':
        print("Data scraping skipped.")
        return False
    
    try:
        print("🚀 Starting advanced data scraper...")
        result = subprocess.run([sys.executable, 'advanced_scraper.py'], 
                              capture_output=False, text=True)
        
        if result.returncode == 0:
            print("✅ Data scraping completed successfully!")
            return True
        else:
            print("❌ Data scraping failed!")
            return False
            
    except Exception as e:
        print(f"❌ Error running data scraper: {e}")
        return False

def run_ml_training():
    """Run advanced ML training"""
    print("\n🤖 STEP 2: ADVANCED ML TRAINING")
    print("-" * 50)
    print("This will train quant-level mathematical models")
    print("Training will use all available computer resources")
    print("It may take several hours depending on data size...")
    print()
    
    response = input("Do you want to start ML training? (y/N): ")
    if response.lower() != 'y':
        print("ML training skipped.")
        return False
    
    try:
        print("🚀 Starting advanced ML trainer...")
        result = subprocess.run([sys.executable, 'advanced_ml_trainer.py'], 
                              capture_output=False, text=True)
        
        if result.returncode == 0:
            print("✅ ML training completed successfully!")
            return True
        else:
            print("❌ ML training failed!")
            return False
            
    except Exception as e:
        print(f"❌ Error running ML trainer: {e}")
        return False

def run_web_application():
    """Run the web application"""
    print("\n🌐 STEP 3: WEB APPLICATION")
    print("-" * 50)
    print("Starting the web-based prediction interface...")
    print()
    
    response = input("Do you want to start the web application? (y/N): ")
    if response.lower() != 'y':
        print("Web application startup skipped.")
        return False
    
    try:
        print("🚀 Starting web application...")
        print("📱 The application will be available at: http://localhost:5000")
        print("⚠️  Press Ctrl+C to stop the web server")
        print()
        
        # Start the web application
        result = subprocess.run([sys.executable, 'start.py'], 
                              capture_output=False, text=True)
        
        return True
        
    except KeyboardInterrupt:
        print("\n⚠️  Web application stopped by user.")
        return True
    except Exception as e:
        print(f"❌ Error running web application: {e}")
        return False

def show_status():
    """Show current system status"""
    print("\n📊 SYSTEM STATUS")
    print("-" * 30)
    
    # Check data files
    data_files = [
        'teams.json', 'matches.json', 'players.json', 'league_tables.json',
        'team_stats.json', 'head_to_head.json', 'form_data.json'
    ]
    
    print("📁 Data Files:")
    for filename in data_files:
        filepath = os.path.join('data', filename)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"  ✅ {filename} ({size:.1f} KB)")
        else:
            print(f"  ❌ {filename} - MISSING")
    
    # Check model files
    print("\n🤖 Model Files:")
    model_files = [
        'best_model.pkl', 'all_models.pkl', 'preprocessing.pkl'
    ]
    
    for filename in model_files:
        filepath = os.path.join('models', filename)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"  ✅ {filename} ({size:.1f} KB)")
        else:
            print(f"  ❌ {filename} - MISSING")
    
    # Check report files
    print("\n📊 Report Files:")
    report_files = [
        'model_comparison.csv', 'feature_importance.json', 'training_summary.json'
    ]
    
    for filename in report_files:
        filepath = os.path.join('reports', filename)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"  ✅ {filename} ({size:.1f} KB)")
        else:
            print(f"  ❌ {filename} - MISSING")

def main_menu():
    """Main menu interface"""
    while True:
        print("\n" + "=" * 50)
        print("🎯 MAIN MENU")
        print("=" * 50)
        print("1. 🔍 Check System Status")
        print("2. 🌐 Run Data Scraping")
        print("3. 🤖 Run ML Training")
        print("4. 🚀 Start Web Application")
        print("5. 🚀 Run Complete Pipeline")
        print("6. ❌ Exit")
        print("=" * 50)
        
        choice = input("Select an option (1-6): ").strip()
        
        if choice == '1':
            show_status()
        elif choice == '2':
            run_data_scraping()
        elif choice == '3':
            run_ml_training()
        elif choice == '4':
            run_web_application()
        elif choice == '5':
            run_complete_pipeline()
        elif choice == '6':
            print("\n👋 Goodbye! Thanks for using Soccer Predictor Pro!")
            break
        else:
            print("❌ Invalid choice. Please select 1-6.")

def run_complete_pipeline():
    """Run the complete pipeline from start to finish"""
    print("\n🚀 COMPLETE PIPELINE EXECUTION")
    print("=" * 50)
    print("This will run the entire system:")
    print("1. Comprehensive data scraping")
    print("2. Advanced ML training")
    print("3. Web application startup")
    print()
    print("⚠️  This may take several hours to complete!")
    print()
    
    response = input("Do you want to run the complete pipeline? (y/N): ")
    if response.lower() != 'y':
        print("Complete pipeline cancelled.")
        return
    
    start_time = time.time()
    
    try:
        # Step 1: Data Scraping
        print("\n" + "=" * 60)
        print("🌐 STEP 1: COMPREHENSIVE DATA SCRAPING")
        print("=" * 60)
        
        if not run_data_scraping():
            print("❌ Data scraping failed. Cannot continue.")
            return
        
        # Step 2: ML Training
        print("\n" + "=" * 60)
        print("🤖 STEP 2: ADVANCED ML TRAINING")
        print("=" * 60)
        
        if not run_ml_training():
            print("❌ ML training failed. Cannot continue.")
            return
        
        # Step 3: Web Application
        print("\n" + "=" * 60)
        print("🌐 STEP 3: WEB APPLICATION")
        print("=" * 60)
        
        if not run_web_application():
            print("❌ Web application failed to start.")
            return
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n🎉 COMPLETE PIPELINE EXECUTED SUCCESSFULLY!")
        print(f"⏱️  Total time: {duration:.2f} seconds ({duration/3600:.2f} hours)")
        print(f"🚀 Your soccer prediction system is now ready!")
        print(f"📱 Access it at: http://localhost:5000")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during pipeline execution: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies before continuing.")
        return
    
    # Show initial status
    show_status()
    
    # Run main menu
    main_menu()

if __name__ == "__main__":
    main()
