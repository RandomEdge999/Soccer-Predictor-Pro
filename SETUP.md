# 🚀 Soccer Predictor Pro - Setup Guide

This guide will walk you through setting up and running the Soccer Predictor Pro application on your local machine.

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.8+** (recommended: Python 3.9 or 3.10)
- **pip** (Python package installer)
- **Git** (for cloning the repository)
- **Chrome/Chromium browser** (for web scraping functionality)

## 🛠️ Installation Steps

### 1. Clone or Download the Project

```bash
# If using Git
git clone <repository-url>
cd Soccer_predictor

# Or simply download and extract the ZIP file
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The installation may take a few minutes as it downloads several ML and web scraping libraries.

### 4. Verify Installation

```bash
python -c "import sklearn, pandas, numpy, flask; print('All packages installed successfully!')"
```

## 🚀 Running the Application

### Option 1: Quick Start (Recommended)

```bash
python start.py
```

This script will:
- Create necessary directories
- Generate mock data if none exists
- Train ML models
- Start the Flask web server

### Option 2: Manual Start

```bash
# Generate mock data first
python data_scraper.py

# Train ML models
python ml_engine.py

# Start the web application
python app.py
```

### Option 3: Test the System

```bash
# Run comprehensive system tests
python demo.py
```

## 🌐 Accessing the Application

Once the application is running:

1. Open your web browser
2. Navigate to: `http://localhost:5000`
3. You should see the Soccer Predictor Pro interface

## 📊 What You'll See

### Main Features:
- **Match Prediction**: Select teams and leagues to get AI-powered predictions
- **Upcoming Matches**: View scheduled matches for the next week
- **Live Odds**: See betting odds for upcoming games
- **Modern UI**: Beautiful, responsive design with real-time updates

### Supported Leagues:
- 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **Premier League** (England)
- 🇪🇸 **La Liga** (Spain)  
- 🇩🇪 **Bundesliga** (Germany)

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root (optional):

```env
FLASK_ENV=development
FLASK_DEBUG=True
LOG_LEVEL=INFO
```

### Customizing Settings

Edit `config.py` to modify:
- Scraping sources and delays
- ML model parameters
- Update frequencies
- UI preferences

## 📁 Project Structure

```
Soccer_predictor/
├── app.py                 # Main Flask application
├── config.py             # Configuration settings
├── data_scraper.py       # Web scraping module
├── ml_engine.py          # Machine learning engine
├── start.py              # Quick start script
├── demo.py               # System testing script
├── requirements.txt      # Python dependencies
├── templates/            # HTML templates
│   └── index.html       # Main web interface
├── data/                 # Data storage (auto-created)
├── models/               # ML models (auto-created)
└── logs/                 # Application logs (auto-created)
```

## 🧪 Testing the System

### Run the Demo

```bash
python demo.py
```

This will test:
- ✅ Data generation
- ✅ ML model training
- ✅ Web scraping
- ✅ API endpoints
- ✅ Prediction workflow
- ✅ Performance metrics

### Manual Testing

1. **Test Data Generation**:
   ```bash
   python -c "from data_scraper import generate_mock_data; generate_mock_data()"
   ```

2. **Test ML Engine**:
   ```bash
   python -c "from ml_engine import SoccerMLEngine; engine = SoccerMLEngine(); engine.train_models()"
   ```

3. **Test Web Interface**:
   - Start the app: `python start.py`
   - Open browser to `http://localhost:5000`
   - Try making a prediction

## 🐛 Troubleshooting

### Common Issues

#### 1. Package Installation Errors

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install with specific versions
pip install -r requirements.txt --force-reinstall
```

#### 2. Chrome Driver Issues

If you get Selenium/Chrome driver errors:

```bash
# The app will automatically download ChromeDriver
# If issues persist, manually install Chrome browser
```

#### 3. Port Already in Use

```bash
# Change port in config.py or app.py
# Or kill the process using port 5000
```

#### 4. Memory Issues

For large datasets, you may need to:
- Reduce the number of training samples in `config.py`
- Use a machine with more RAM
- Process data in smaller batches

### Error Logs

Check the `logs/app.log` file for detailed error information.

## 📈 Performance Optimization

### For Better ML Performance:

1. **Increase Training Data**:
   - Modify `generate_mock_data()` in `data_scraper.py`
   - Increase the number of generated matches

2. **Adjust Model Parameters**:
   - Edit `ML_CONFIG` in `config.py`
   - Experiment with different algorithms

3. **Feature Engineering**:
   - Add more features in `ml_engine.py`
   - Implement domain-specific soccer knowledge

### For Web Scraping:

1. **Respect Rate Limits**:
   - Increase delays in `SCRAPING_CONFIG`
   - Use multiple data sources

2. **Error Handling**:
   - Implement retry mechanisms
   - Add fallback data sources

## 🔄 Updating the System

### Regular Maintenance:

1. **Retrain Models**:
   ```bash
   # Via API
   curl -X POST http://localhost:5000/api/retrain-models
   
   # Or manually
   python -c "from ml_engine import SoccerMLEngine; engine = SoccerMLEngine(); engine.train_models()"
   ```

2. **Update Data**:
   ```bash
   # Via API
   curl -X POST http://localhost:5000/api/scrape-data
   ```

3. **Monitor Performance**:
   ```bash
   curl http://localhost:5000/api/model-performance
   ```

## 🚀 Next Steps

### Enhancements You Can Add:

1. **More Leagues**: Add Serie A, Ligue 1, etc.
2. **Advanced Features**: Player statistics, injury reports
3. **Real-time Data**: Live match updates
4. **Mobile App**: React Native or Flutter
5. **Database**: PostgreSQL or MongoDB for production
6. **Cloud Deployment**: AWS, Google Cloud, or Azure

### Learning Resources:

- **Machine Learning**: scikit-learn documentation
- **Web Scraping**: BeautifulSoup and Selenium tutorials
- **Flask**: Flask documentation and tutorials
- **Soccer Analytics**: Advanced football statistics

## 📞 Support

If you encounter issues:

1. Check the error logs in `logs/app.log`
2. Run `python demo.py` to identify specific problems
3. Verify all dependencies are installed correctly
4. Check Python version compatibility

## 🎯 Success Indicators

You'll know everything is working when:

- ✅ `python demo.py` shows all tests passing
- ✅ Web interface loads at `http://localhost:5000`
- ✅ You can make predictions for any team combination
- ✅ Upcoming matches and odds are displayed
- ✅ ML models show good performance scores

---

**🎉 Congratulations!** You now have a fully functional soccer prediction system running locally on your machine.

**Next**: Try making some predictions, explore the interface, and start customizing the system for your needs!

