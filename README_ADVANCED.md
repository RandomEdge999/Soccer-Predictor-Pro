# ⚽ Soccer Predictor Pro - Advanced Edition

**Professional-grade soccer prediction system with comprehensive web scraping and quant-level ML models**

## 🚀 Overview

This is a **quant-level soccer prediction system** that scrapes data from every corner of the web and trains advanced mathematical models using all available computer resources. The system is designed to be **production-ready** and can handle real-world soccer prediction scenarios.

## ✨ Key Features

### 🌐 **Comprehensive Data Scraping**
- **Multi-source scraping** from 30+ websites including:
  - Premier League official, BBC Sport, Sky Sports, Transfermarkt
  - La Liga official, Marca, AS, Goal.com
  - Bundesliga official, Kicker, ESPN, FotMob
  - Specialized sources: OddsPortal, FlashScore, LiveScore
- **Real-time progress tracking** with visual progress bars
- **Intelligent retry mechanisms** and error handling
- **Respectful scraping** with random delays and user agent rotation

### 🤖 **Quant-Level ML Models**
- **11 different ML algorithms** including:
  - Random Forest, Gradient Boosting, Extra Trees
  - SVM, Neural Networks, Logistic Regression
  - Decision Trees, K-Nearest Neighbors, Naive Bayes
  - Linear/Quadratic Discriminant Analysis
- **Advanced feature engineering** with 40+ features:
  - Team form (last 10 matches)
  - Head-to-head statistics
  - League position and points
  - Advanced statistical features
- **Cross-validation** and hyperparameter optimization
- **Feature importance analysis** and selection

### 🖥️ **System Resource Optimization**
- **Multi-core processing** using all CPU cores
- **Memory optimization** for large datasets
- **GPU detection** and utilization (if available)
- **Real-time resource monitoring**

### 🌍 **Professional Web Interface**
- **Modern, responsive design** with dark/light themes
- **Real-time predictions** with confidence scores
- **Live odds and upcoming matches**
- **Professional UI** that looks like a real sports app

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Scraper  │───▶│  ML Trainer     │───▶│  Web App       │
│                 │    │                 │    │                 │
│ • 30+ sources  │    │ • 11 algorithms │    │ • Flask API     │
│ • Real-time    │    │ • Feature eng.  │    │ • Modern UI     │
│ • Progress     │    │ • Cross-val     │    │ • Predictions   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📋 Requirements

### System Requirements
- **CPU**: Multi-core processor (4+ cores recommended)
- **RAM**: 8GB+ (16GB+ for large datasets)
- **Storage**: 5GB+ free space
- **OS**: Windows 10/11, macOS, or Linux

### Python Dependencies
```bash
pip install -r requirements.txt
```

**Core Dependencies:**
- `requests`, `beautifulsoup4`, `selenium` - Web scraping
- `pandas`, `numpy` - Data processing
- `scikit-learn` - Machine learning
- `matplotlib`, `seaborn` - Visualization
- `flask`, `flask-cors` - Web framework
- `psutil`, `GPUtil` - System monitoring
- `tqdm` - Progress tracking

## 🚀 Quick Start

### Option 1: Master Pipeline (Recommended)
```bash
python master_pipeline.py
```
This runs the complete system with an interactive menu.

### Option 2: Individual Components

#### 1. Data Scraping
```bash
python advanced_scraper.py
```
Scrapes comprehensive data from all sources (2-6 hours).

#### 2. ML Training
```bash
python advanced_ml_trainer.py
```
Trains all ML models using scraped data (1-4 hours).

#### 3. Web Application
```bash
python start.py
```
Starts the web interface at http://localhost:5000.

## 📊 Data Sources

### Premier League
- Official website, BBC Sport, Sky Sports
- Transfermarkt, WhoScored, FotMob
- ESPN, Goal.com, Football365

### La Liga
- Official website, Marca, AS
- Transfermarkt, WhoScored, FotMob
- ESPN, Goal.com, Football Espana

### Bundesliga
- Official website, Kicker
- Transfermarkt, WhoScored, FotMob
- ESPN, Goal.com, Fussball.de

### Additional Sources
- OddsPortal, FlashScore, LiveScore
- Soccerway, StatArea, 11v11
- WorldFootball, SoccerStats

## 🔧 Feature Engineering

### Team Form Features (Last 10 Matches)
- Points, goals for/against, wins/draws/losses
- Clean sheets, failed to score
- Weighted recent performance

### Head-to-Head Statistics
- Historical match outcomes
- Goals scored/conceded
- Match frequency and recency

### League Position Features
- Current position and points
- Matches played, goal difference
- Position and points differentials

### Advanced Statistical Features
- Form differences, goal differences
- Position advantages, momentum indicators
- Home/away performance metrics

## 🤖 Machine Learning Models

### Algorithm Portfolio
1. **Random Forest** - Ensemble of decision trees
2. **Gradient Boosting** - Sequential boosting
3. **Extra Trees** - Extremely randomized trees
4. **Support Vector Machine** - Kernel-based classification
5. **Neural Network** - Multi-layer perceptron
6. **Logistic Regression** - Linear classification
7. **Decision Tree** - Single tree classifier
8. **K-Nearest Neighbors** - Distance-based classification
9. **Gaussian Naive Bayes** - Probabilistic classifier
10. **Linear Discriminant Analysis** - Dimensionality reduction
11. **Quadratic Discriminant Analysis** - Quadratic boundaries

### Training Process
- **Data splitting**: 80% training, 20% testing
- **Cross-validation**: 5-fold stratified CV
- **Hyperparameter tuning**: Grid search optimization
- **Feature scaling**: StandardScaler for numerical features
- **Categorical encoding**: LabelEncoder for team names

### Model Selection
- **Best model selection** based on cross-validation score
- **Performance metrics**: Accuracy, precision, recall, F1, ROC AUC
- **Feature importance** analysis for interpretability
- **Model persistence** for production use

## 📁 File Structure

```
Soccer_predictor/
├── advanced_scraper.py      # Comprehensive data scraper
├── advanced_ml_trainer.py   # Advanced ML trainer
├── master_pipeline.py       # Master orchestration script
├── data_scraper.py          # Basic data scraper
├── ml_engine.py             # Basic ML engine
├── app.py                   # Flask web application
├── start.py                 # Web app launcher
├── config.py                # Configuration settings
├── templates/
│   └── index.html          # Modern web interface
├── data/                    # Scraped data storage
├── models/                  # Trained ML models
├── reports/                 # Training reports
└── logs/                    # Application logs
```

## 🔍 System Monitoring

### Real-time Progress
- **Visual progress bars** for all operations
- **Status updates** every 100 items processed
- **Time estimates** and completion percentages
- **Resource usage** monitoring (CPU, RAM, GPU)

### Performance Metrics
- **Training times** for each model
- **Cross-validation scores** with standard deviations
- **Feature importance** rankings
- **Model comparison** reports

## 🎯 Usage Examples

### 1. Complete System Setup
```bash
# Run the master pipeline
python master_pipeline.py

# Select option 5: Run Complete Pipeline
# This will:
# 1. Scrape data from 30+ sources (2-6 hours)
# 2. Train 11 ML models (1-4 hours)
# 3. Start web application
```

### 2. Data Scraping Only
```bash
python advanced_scraper.py
# Scrapes comprehensive data from all sources
# Shows real-time progress and saves to data/ directory
```

### 3. ML Training Only
```bash
python advanced_ml_trainer.py
# Trains all models using existing data
# Generates performance reports and saves models
```

### 4. Web Application Only
```bash
python start.py
# Starts the web interface
# Access at http://localhost:5000
```

## 📊 Output Files

### Data Files (`data/`)
- `teams.json` - Team information and metadata
- `matches.json` - Match data and outcomes
- `players.json` - Player information
- `league_tables.json` - Current standings
- `team_stats.json` - Team statistics
- `head_to_head.json` - H2H statistics
- `form_data.json` - Team form data

### Model Files (`models/`)
- `best_model.pkl` - Best performing model
- `all_models.pkl` - All trained models
- `preprocessing.pkl` - Feature scalers and encoders

### Report Files (`reports/`)
- `model_comparison.csv` - Model performance comparison
- `feature_importance.json` - Feature importance rankings
- `training_summary.json` - Training summary and metadata

## 🚨 Important Notes

### Data Scraping
- **Respectful scraping** with delays between requests
- **Multiple sources** for redundancy and completeness
- **Error handling** for failed requests
- **Progress tracking** for long-running operations

### ML Training
- **Resource intensive** - uses all available CPU cores
- **Time consuming** - may take several hours
- **Memory usage** - scales with dataset size
- **Model persistence** - saves trained models for reuse

### Web Application
- **Production ready** with proper error handling
- **Responsive design** for all device sizes
- **Real-time predictions** using trained models
- **Professional UI** that looks like a real sports app

## 🔧 Troubleshooting

### Common Issues

#### 1. Missing Dependencies
```bash
pip install -r requirements.txt
pip install psutil GPUtil
```

#### 2. Chrome Driver Issues
```bash
# The system automatically downloads Chrome driver
# If issues persist, manually install Chrome browser
```

#### 3. Memory Issues
- Close other applications
- Reduce dataset size
- Use smaller ML models

#### 4. Scraping Errors
- Check internet connection
- Some websites may block automated access
- System automatically retries failed requests

### Performance Optimization

#### 1. For Large Datasets
- Increase RAM allocation
- Use SSD storage
- Close unnecessary applications

#### 2. For Faster Training
- Use fewer ML algorithms
- Reduce cross-validation folds
- Use smaller feature sets

## 🎉 Success Metrics

### Data Quality
- **1000+ matches** scraped per league
- **20+ teams** per league with complete data
- **40+ features** engineered per match
- **Multiple sources** for data validation

### ML Performance
- **Cross-validation scores** > 0.75
- **Feature importance** analysis
- **Model comparison** reports
- **Production-ready** model persistence

### System Reliability
- **Error handling** for all operations
- **Progress tracking** for long operations
- **Resource monitoring** and optimization
- **Professional logging** and reporting

## 🚀 Future Enhancements

### Planned Features
- **Real-time data updates** with scheduling
- **Advanced betting odds** integration
- **Player performance** analysis
- **Injury and transfer** impact modeling
- **Weather and referee** factor analysis
- **API endpoints** for external integration

### Scalability Improvements
- **Distributed scraping** across multiple machines
- **Cloud deployment** options
- **Database integration** for large datasets
- **Real-time streaming** of match data

## 📞 Support

### Getting Help
1. **Check the logs** in the `logs/` directory
2. **Review error messages** in the console output
3. **Verify dependencies** are properly installed
4. **Check system resources** (CPU, RAM, storage)

### Performance Tips
- **Run scraping overnight** for large datasets
- **Use SSD storage** for faster I/O
- **Close other applications** during training
- **Monitor system resources** during operation

## 📄 License

This project is open source and available under the MIT License.

---

**⚽ Soccer Predictor Pro - Advanced Edition**  
*Professional-grade soccer prediction with comprehensive data scraping and quant-level ML models*

**Ready to predict soccer like a pro? 🚀**

