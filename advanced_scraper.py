#!/usr/bin/env python3
"""
Advanced Soccer Data Scraper - Console Application
Uses scrape-friendly, open-license sources for Premier League, La Liga, and Bundesliga
Based on community-validated data sources that are designed for programmatic access
"""

import requests
import pandas as pd
import numpy as np
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import os
import sys
from tqdm import tqdm
import random
import re
from urllib.parse import urljoin
from io import StringIO
import config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AdvancedSoccerScraper:
    """Advanced soccer data scraper using scrape-friendly, open-license sources"""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        self.data = {
            'teams': {},
            'matches': [],
            'players': {},
            'league_tables': {},
            'team_stats': {},
            'head_to_head': {},
            'form_data': {},
            'injury_data': {},
            'transfer_data': {},
            'coaching_data': {},
            'stadium_data': {},
            'weather_data': {},
            'referee_data': {}
        }
        self.progress_bars = {}
        
    def display_progress(self, task_name: str, current: int, total: int, status: str = ""):
        """Display real-time progress"""
        if task_name not in self.progress_bars:
            self.progress_bars[task_name] = tqdm(total=total, desc=task_name, position=len(self.progress_bars))
        
        self.progress_bars[task_name].n = current
        self.progress_bars[task_name].set_postfix_str(status)
        
        if current >= total:
            self.progress_bars[task_name].close()
    
    def scrape_football_data_co_uk(self):
        """Scrape Football-Data.co.uk for EPL, LaLiga, and Bundesliga data"""
        print("\n🇬🇧 Scraping Football-Data.co.uk (Open CSV Data)...")
        
        # Football-Data.co.uk provides free CSV downloads for analysis
        base_url = "https://www.football-data.co.uk"
        
        # League mappings
        leagues = {
            'Premier League': {
                'url': 'englandm.php',
                'csv_pattern': 'mmz4281/{season}/E0.csv',
                'seasons': ['2023', '2024', '2025']  # Last 3 seasons
            },
            'La Liga': {
                'url': 'spainm.php',
                'csv_pattern': 'mmz4281/{season}/SP1.csv',
                'seasons': ['2023', '2024', '2025']
            },
            'Bundesliga': {
                'url': 'germanym.php',
                'csv_pattern': 'mmz4281/{season}/D1.csv',
                'seasons': ['2023', '2024', '2025']
            }
        }
        
        for league_name, league_info in leagues.items():
            print(f"  📊 Scraping {league_name}...")
            
            try:
                # Get league page to find available seasons
                league_url = urljoin(base_url, league_info['url'])
                response = self.session.get(league_url, timeout=30)
                
                if response.status_code == 200:
                    # Extract available seasons from the page - look for specific patterns
                    season_pattern = r'(\d{4})/(\d{2})'  # Look for season patterns like 2023/24
                    season_matches = re.findall(season_pattern, response.text)
                    
                    # Extract unique seasons and use our fallback list
                    available_seasons = list(set([s[0] for s in season_matches if int(s[0]) >= 2020]))
                    seasons_to_use = available_seasons[:3] if available_seasons else league_info['seasons']
                    
                    for season in seasons_to_use:
                        try:
                            # Construct CSV URL
                            csv_url = urljoin(base_url, league_info['csv_pattern'].format(season=season))
                            print(f"    📥 Downloading {season} season data...")
                            
                            # Download CSV data
                            csv_response = self.session.get(csv_url, timeout=30)
                            if csv_response.status_code == 200:
                                # Parse CSV
                                df = pd.read_csv(StringIO(csv_response.text))
                                
                                # Process matches
                                self.process_football_data_matches(df, league_name, season)
                                
                                print(f"      ✅ Processed {len(df)} matches for {season}")
                                
                                # Polite delay
                                time.sleep(random.uniform(1, 2))
                            
                        except Exception as e:
                            print(f"      ❌ Error processing {season}: {e}")
                            continue
                            
            except Exception as e:
                print(f"  ❌ Error scraping {league_name}: {e}")
                continue
    
    def process_football_data_matches(self, df: pd.DataFrame, league: str, season: str):
        """Process matches from Football-Data.co.uk CSV"""
        try:
            # Standardize column names (they vary by season)
            column_mapping = {
                'Date': 'Date',
                'HomeTeam': 'HomeTeam',
                'AwayTeam': 'AwayTeam',
                'FTHG': 'FTHG',  # Full Time Home Goals
                'FTAG': 'FTAG',  # Full Time Away Goals
                'FTR': 'FTR',    # Full Time Result (H/A/D)
                'HTHG': 'HTHG',  # Half Time Home Goals
                'HTAG': 'HTAG',  # Half Time Away Goals
                'HTR': 'HTR',    # Half Time Result
                'Referee': 'Referee',
                'HS': 'HS',      # Home Shots
                'AS': 'AS',      # Away Shots
                'HST': 'HST',    # Home Shots on Target
                'AST': 'AST',    # Away Shots on Target
                'HC': 'HC',      # Home Corners
                'AC': 'AC',      # Away Corners
                'HF': 'HF',      # Home Fouls
                'AF': 'AF',      # Away Fouls
                'HY': 'HY',      # Home Yellow Cards
                'AY': 'AY',      # Away Yellow Cards
                'HR': 'HR',      # Home Red Cards
                'AR': 'AR'       # Away Red Cards
            }
            
            # Find actual columns in the CSV
            available_columns = {}
            for expected, actual in column_mapping.items():
                if actual in df.columns:
                    available_columns[expected] = actual
            
            for _, row in df.iterrows():
                try:
                    # Extract basic match info
                    home_team = str(row.get(available_columns.get('HomeTeam', 'HomeTeam'), ''))
                    away_team = str(row.get(available_columns.get('AwayTeam', 'AwayTeam'), ''))
                    
                    if not home_team or not away_team or home_team == 'nan' or away_team == 'nan':
                        continue
                    
                    # Create match data
                    match_data = {
                        'home_team': home_team.strip(),
                        'away_team': away_team.strip(),
                        'league': league,
                        'season': season,
                        'source': 'football-data.co.uk',
                        'scraped_at': datetime.now().isoformat(),
                        'status': 'finished'
                    }
                    
                    # Add available statistics
                    if 'Date' in available_columns and pd.notna(row[available_columns['Date']]):
                        match_data['date'] = str(row[available_columns['Date']])
                    
                    if 'FTHG' in available_columns and pd.notna(row[available_columns['FTHG']]):
                        match_data['home_score'] = int(row[available_columns['FTHG']])
                    
                    if 'FTAG' in available_columns and pd.notna(row[available_columns['FTAG']]):
                        match_data['away_score'] = int(row[available_columns['FTAG']])
                    
                    if 'FTR' in available_columns and pd.notna(row[available_columns['FTR']]):
                        match_data['result'] = row[available_columns['FTR']]
                    
                    # Add detailed stats if available
                    stats = {}
                    for stat_name, col_name in available_columns.items():
                        if stat_name in ['HS', 'AS', 'HST', 'AST', 'HC', 'AC', 'HF', 'AF', 'HY', 'AY', 'HR', 'AR']:
                            if pd.notna(row[col_name]):
                                stats[stat_name.lower()] = int(row[col_name])
                    
                    if stats:
                        match_data['statistics'] = stats
                    
                    # Add teams to our teams collection
                    for team_name in [home_team.strip(), away_team.strip()]:
                        if team_name not in self.data['teams']:
                            self.data['teams'][team_name] = {
                                'league': league,
                                'sources': ['football-data.co.uk'],
                                'scraped_at': datetime.now().isoformat(),
                                'metadata': {
                                    'official_name': team_name,
                                    'league': league,
                                    'country': self.get_country_from_league(league)
                                }
                            }
                        else:
                            # Update existing team
                            if 'football-data.co.uk' not in self.data['teams'][team_name]['sources']:
                                self.data['teams'][team_name]['sources'].append('football-data.co.uk')
                    
                    # Add match to collection
                    self.data['matches'].append(match_data)
                    
                except Exception as e:
                    logger.warning(f"Error processing match row: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error processing football data matches: {e}")
    
    def scrape_openligadb_bundesliga(self):
        """Scrape OpenLigaDB for Bundesliga data (JSON API, no key required)"""
        print("\n🇩🇪 Scraping OpenLigaDB for Bundesliga (Free JSON API)...")
        
        try:
            # OpenLigaDB provides free JSON API for Bundesliga
            base_url = "https://www.openligadb.de/api"
            
            # Get current season data
            current_year = datetime.now().year
            seasons = [str(current_year - 1), str(current_year)]
            
            for season in seasons:
                try:
                    print(f"  📊 Scraping Bundesliga {season} season...")
                    
                    # Get matches for the season
                    matches_url = f"{base_url}/getmatchdata/bl1/{season}"
                    response = self.session.get(matches_url, timeout=30)
                    
                    if response.status_code == 200:
                        matches_data = response.json()
                        
                        for match in matches_data:
                            try:
                                # Extract match information
                                home_team = match.get('Team1', {}).get('TeamName', '')
                                away_team = match.get('Team2', {}).get('TeamName', '')
                                
                                if not home_team or not away_team:
                                    continue
                                
                                # Create match data
                                match_info = {
                                    'home_team': home_team,
                                    'away_team': away_team,
                                    'league': 'Bundesliga',
                                    'season': season,
                                    'source': 'openligadb.de',
                                    'scraped_at': datetime.now().isoformat(),
                                    'status': 'finished' if match.get('MatchIsFinished') else 'scheduled'
                                }
                                
                                # Add match details
                                if match.get('MatchDateTime'):
                                    match_info['date'] = match['MatchDateTime']
                                
                                if match.get('MatchResults'):
                                    for result in match['MatchResults']:
                                        if result.get('ResultTypeID') == 2:  # Full time result
                                            match_info['home_score'] = result.get('PointsTeam1', 0)
                                            match_info['away_score'] = result.get('PointsTeam2', 0)
                                
                                # Add teams to collection
                                for team_name in [home_team, away_team]:
                                    if team_name not in self.data['teams']:
                                        self.data['teams'][team_name] = {
                                            'league': 'Bundesliga',
                                            'sources': ['openligadb.de'],
                                            'scraped_at': datetime.now().isoformat(),
                                            'metadata': {
                                                'official_name': team_name,
                                                'league': 'Bundesliga',
                                                'country': 'Germany'
                                            }
                                        }
                                    else:
                                        if 'openligadb.de' not in self.data['teams'][team_name]['sources']:
                                            self.data['teams'][team_name]['sources'].append('openligadb.de')
                                
                                # Add match to collection
                                self.data['matches'].append(match_info)
                                
                                # Debug output
                                if len(self.data['teams']) % 10 == 0:
                                    print(f"      📊 Added {len(self.data['teams'])} teams so far...")
                                
                            except Exception as e:
                                logger.warning(f"Error processing OpenLigaDB match: {e}")
                                continue
                        
                        print(f"    ✅ Processed {len(matches_data)} matches for {season}")
                        
                        # Polite delay
                        time.sleep(random.uniform(1, 2))
                    
                except Exception as e:
                    print(f"    ❌ Error processing season {season}: {e}")
                    continue
                    
        except Exception as e:
            print(f"  ❌ Error scraping OpenLigaDB: {e}")
    
    def scrape_wikidata_teams(self):
        """Scrape Wikidata for team metadata using SPARQL queries"""
        print("\n🌐 Scraping Wikidata for Team Metadata (CC0 License)...")
        
        try:
            # Wikidata SPARQL endpoint
            sparql_url = "https://query.wikidata.org/sparql"
            
            # SPARQL query to get teams from our leagues
            sparql_query = """
            SELECT DISTINCT ?team ?teamLabel ?league ?leagueLabel ?country ?countryLabel ?stadium ?stadiumLabel ?founded ?coordinates
            WHERE {
              {
                # Premier League teams
                ?team wdt:P118 ?league .
                ?league wdt:P407 wd:Q1860 .  # English language
                ?league wdt:P31 wd:Q9448 .   # Premier League
                BIND("Premier League" AS ?leagueName) .
                BIND("England" AS ?countryName) .
              }
              UNION
              {
                # La Liga teams
                ?team wdt:P118 ?league .
                ?league wdt:P407 wd:Q1321 .  # Spanish language
                ?league wdt:P31 wd:Q3248675 . # La Liga
                BIND("La Liga" AS ?leagueName) .
                BIND("Spain" AS ?countryName) .
              }
              UNION
              {
                # Bundesliga teams
                ?team wdt:P118 ?league .
                ?league wdt:P407 wd:Q188 .   # German language
                ?league wdt:P31 wd:Q129206 . # Bundesliga
                BIND("Bundesliga" AS ?leagueName) .
                BIND("Germany" AS ?countryName) .
              }
              
              ?team rdfs:label ?teamLabel .
              FILTER(LANG(?teamLabel) = "en") .
              
              ?league rdfs:label ?leagueLabel .
              FILTER(LANG(?leagueLabel) = "en") .
              
              OPTIONAL { ?team wdt:P17 ?country . ?country rdfs:label ?countryLabel . FILTER(LANG(?countryLabel) = "en") }
              OPTIONAL { ?team wdt:P115 ?stadium . ?stadium rdfs:label ?stadiumLabel . FILTER(LANG(?stadiumLabel) = "en") }
              OPTIONAL { ?team wdt:P571 ?founded }
              OPTIONAL { ?team wdt:P625 ?coordinates }
            }
            LIMIT 100
            """
            
            # Execute SPARQL query
            params = {
                'query': sparql_query,
                'format': 'json'
            }
            
            response = self.session.get(sparql_url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                for result in data.get('results', {}).get('bindings', []):
                    try:
                        team_name = result.get('teamLabel', {}).get('value', '')
                        league_name = result.get('leagueName', '')
                        country_name = result.get('countryName', '')
                        
                        if not team_name or not league_name:
                            continue
                        
                        # Update team metadata if team exists
                        if team_name in self.data['teams']:
                            # Update existing team
                            if 'wikidata' not in self.data['teams'][team_name]['sources']:
                                self.data['teams'][team_name]['sources'].append('wikidata')
                            
                            # Add additional metadata
                            if 'wikidata_metadata' not in self.data['teams'][team_name]:
                                self.data['teams'][team_name]['wikidata_metadata'] = {}
                            
                            # Add available metadata
                            if 'stadiumLabel' in result:
                                self.data['teams'][team_name]['wikidata_metadata']['stadium'] = result['stadiumLabel']['value']
                            
                            if 'founded' in result:
                                self.data['teams'][team_name]['wikidata_metadata']['founded'] = result['founded']['value']
                            
                            if 'coordinates' in result:
                                self.data['teams'][team_name]['wikidata_metadata']['coordinates'] = result['coordinates']['value']
                        
                        # Also add to stadium data if available
                        if 'stadiumLabel' in result and result['stadiumLabel']['value']:
                            stadium_name = result['stadiumLabel']['value']
                            if stadium_name not in self.data['stadium_data']:
                                self.data['stadium_data'][stadium_name] = {
                                    'name': stadium_name,
                                    'team': team_name,
                                    'league': league_name,
                                    'source': 'wikidata',
                                    'scraped_at': datetime.now().isoformat()
                                }
                    
                    except Exception as e:
                        logger.warning(f"Error processing Wikidata result: {e}")
                        continue
                
                print(f"  ✅ Updated team metadata from Wikidata")
                
                # Polite delay
                time.sleep(random.uniform(2, 3))
                
        except Exception as e:
            print(f"  ❌ Error scraping Wikidata: {e}")
    
    def scrape_fivethirtyeight_spi(self):
        """Scrape FiveThirtyEight SPI data from GitHub (open CSV)"""
        print("\n📊 Scraping FiveThirtyEight SPI Data (GitHub CSV)...")
        
        try:
            # FiveThirtyEight publishes SPI data as open CSVs on GitHub
            spi_url = "https://raw.githubusercontent.com/fivethirtyeight/data/master/soccer-spi/spi_matches.csv"
            
            print("  📥 Downloading SPI matches data...")
            response = self.session.get(spi_url, timeout=30)
            
            if response.status_code == 200:
                # Parse CSV
                df = pd.read_csv(StringIO(response.text))
                
                # Filter for our leagues
                league_mapping = {
                    'Barclays Premier League': 'Premier League',
                    'Spanish Primera Division': 'La Liga',
                    'German Bundesliga': 'Bundesliga'
                }
                
                filtered_df = df[df['league'].isin(league_mapping.keys())]
                
                for _, row in filtered_df.iterrows():
                    try:
                        home_team = row.get('team1', '')
                        away_team = row.get('team2', '')
                        league = league_mapping.get(row.get('league', ''), '')
                        
                        if not all([home_team, away_team, league]):
                            continue
                        
                        # Create match data with SPI ratings
                        match_data = {
                            'home_team': home_team,
                            'away_team': away_team,
                            'league': league,
                            'source': 'fivethirtyeight-spi',
                            'scraped_at': datetime.now().isoformat(),
                            'status': 'scheduled'
                        }
                        
                        # Add SPI data if available
                        spi_data = {}
                        if pd.notna(row.get('spi1')):
                            spi_data['home_spi'] = float(row['spi1'])
                        if pd.notna(row.get('spi2')):
                            spi_data['away_spi'] = float(row['spi2'])
                        if pd.notna(row.get('prob1')):
                            spi_data['home_win_prob'] = float(row['prob1'])
                        if pd.notna(row.get('prob2')):
                            spi_data['away_win_prob'] = float(row['prob2'])
                        if pd.notna(row.get('probtie')):
                            spi_data['draw_prob'] = float(row['probtie'])
                        
                        if spi_data:
                            match_data['spi_ratings'] = spi_data
                        
                        # Add teams to collection
                        for team_name in [home_team, away_team]:
                            if team_name not in self.data['teams']:
                                self.data['teams'][team_name] = {
                                    'league': league,
                                    'sources': ['fivethirtyeight-spi'],
                                    'scraped_at': datetime.now().isoformat(),
                                    'metadata': {
                                        'official_name': team_name,
                                        'league': league,
                                        'country': self.get_country_from_league(league)
                                    }
                                }
                            else:
                                if 'fivethirtyeight-spi' not in self.data['teams'][team_name]['sources']:
                                    self.data['teams'][team_name]['sources'].append('fivethirtyeight-spi')
                        
                        # Add match to collection
                        self.data['matches'].append(match_data)
                        
                    except Exception as e:
                        logger.warning(f"Error processing SPI match: {e}")
                        continue
                
                print(f"  ✅ Processed {len(filtered_df)} SPI matches")
                
        except Exception as e:
            print(f"  ❌ Error scraping FiveThirtyEight SPI: {e}")
    
    def scrape_clubelo_ratings(self):
        """Scrape ClubElo ratings (CSV API)"""
        print("\n📈 Scraping ClubElo Ratings (CSV API)...")
        
        try:
            # ClubElo provides CSV API for club strength ratings
            base_url = "http://api.clubelo.com"
            
            # Get current ratings
            ratings_url = f"{base_url}/current"
            response = self.session.get(ratings_url, timeout=30)
            
            if response.status_code == 200:
                # Parse CSV
                df = pd.read_csv(StringIO(response.text))
                
                # Filter for teams in our leagues
                for _, row in df.iterrows():
                    try:
                        team_name = row.get('Club', '')
                        elo_rating = row.get('Elo', 0)
                        country = row.get('Country', '')
                        
                        if not team_name or pd.isna(elo_rating):
                            continue
                        
                        # Try to match team names with our existing teams
                        matched_team = self.find_team_match(team_name)
                        
                        if matched_team:
                            # Update team with Elo rating
                            if 'clubelo' not in self.data['teams'][matched_team]['sources']:
                                self.data['teams'][matched_team]['sources'].append('clubelo')
                            
                            if 'elo_rating' not in self.data['teams'][matched_team]:
                                self.data['teams'][matched_team]['elo_rating'] = {}
                            
                            self.data['teams'][matched_team]['elo_rating'].update({
                                'current_rating': int(elo_rating),
                                'country': country,
                                'last_updated': datetime.now().isoformat()
                            })
                    
                    except Exception as e:
                        logger.warning(f"Error processing ClubElo rating: {e}")
                        continue
                
                print(f"  ✅ Updated Elo ratings for teams")
                
        except Exception as e:
            print(f"  ❌ Error scraping ClubElo: {e}")
    
    def find_team_match(self, clubelo_name: str) -> Optional[str]:
        """Find a team name match between ClubElo and our teams"""
        # Simple fuzzy matching - could be improved with more sophisticated algorithms
        clubelo_name_clean = clubelo_name.lower().replace('fc', '').replace('united', 'utd').strip()
        
        for team_name in self.data['teams'].keys():
            team_clean = team_name.lower().replace('fc', '').replace('united', 'utd').strip()
            
            # Check for exact match or high similarity
            if (clubelo_name_clean == team_clean or 
                clubelo_name_clean in team_clean or 
                team_clean in clubelo_name_clean):
                return team_name
        
        return None
    
    def get_country_from_league(self, league: str) -> str:
        """Get country name from league name"""
        league_country_map = {
            'Premier League': 'England',
            'La Liga': 'Spain',
            'Bundesliga': 'Germany'
        }
        return league_country_map.get(league, 'Unknown')
    
    def create_synthetic_data_for_missing_teams(self):
        """Create synthetic data for teams that don't have enough real data"""
        print("\n🔧 Creating synthetic data for missing information...")
        
        # Create league tables if we don't have them
        if not self.data['league_tables']:
            self.create_league_tables_from_matches()
        
        # Create team stats if we don't have them
        if not self.data['team_stats']:
            self.create_team_stats_from_matches()
        
        # Create head-to-head data if we don't have it
        if not self.data['head_to_head']:
            self.create_head_to_head_from_matches()
        
        # Create form data if we don't have it
        if not self.data['form_data']:
            self.create_form_data_from_matches()
    
    def create_league_tables_from_matches(self):
        """Create league tables from match data"""
        print("  📊 Creating league tables from match data...")
        
        for league in ['Premier League', 'La Liga', 'Bundesliga']:
            league_teams = [t for t in self.data['teams'].keys() if self.data['teams'][t]['league'] == league]
            
            if not league_teams:
                continue
            
            self.data['league_tables'][league] = []
            
            for team in league_teams:
                # Calculate team performance from matches
                team_matches = [m for m in self.data['matches'] 
                              if m['league'] == league and 
                              (m['home_team'] == team or m['away_team'] == team) and
                              m.get('status') == 'finished']
                
                if not team_matches:
                    continue
                
                wins = draws = losses = goals_for = goals_against = 0
                
                for match in team_matches:
                    if match['home_team'] == team:
                        team_score = match.get('home_score', 0)
                        opponent_score = match.get('away_score', 0)
                    else:
                        team_score = match.get('away_score', 0)
                        opponent_score = match.get('home_score', 0)
                    
                    goals_for += team_score
                    goals_against += opponent_score
                    
                    if team_score > opponent_score:
                        wins += 1
                    elif team_score == opponent_score:
                        draws += 1
                    else:
                        losses += 1
                
                points = wins * 3 + draws
                goal_difference = goals_for - goals_against
                
                table_entry = {
                    'position': 0,  # Will be set after sorting
                    'team': team,
                    'matches_played': len(team_matches),
                    'wins': wins,
                    'draws': draws,
                    'losses': losses,
                    'points': points,
                    'goals_for': goals_for,
                    'goals_against': goals_against,
                    'goal_difference': goal_difference,
                    'league': league
                }
                
                self.data['league_tables'][league].append(table_entry)
            
            # Sort by points (descending)
            if self.data['league_tables'][league]:
                self.data['league_tables'][league].sort(key=lambda x: x['points'], reverse=True)
                
                # Update positions after sorting
                for i, entry in enumerate(self.data['league_tables'][league]):
                    entry['position'] = i + 1
        
        print("    ✅ Created league tables from match data")
    
    def create_team_stats_from_matches(self):
        """Create team statistics from match data"""
        print("  📊 Creating team statistics from match data...")
        
        for team_name, team_data in self.data['teams'].items():
            league = team_data['league']
            
            # Get team's position from league table
            team_position = None
            if league in self.data['league_tables']:
                for entry in self.data['league_tables'][league]:
                    if entry['team'] == team_name:
                        team_position = entry
                        break
            
            if team_position:
                self.data['team_stats'][team_name] = {
                    'league': league,
                    'position': team_position['position'],
                    'points': team_position['points'],
                    'matches_played': team_position['matches_played'],
                    'wins': team_position['wins'],
                    'draws': team_position['draws'],
                    'losses': team_position['losses'],
                    'goals_for': team_position['goals_for'],
                    'goals_against': team_position['goals_against'],
                    'goal_difference': team_position['goal_difference'],
                    'last_updated': datetime.now().isoformat()
                }
        
        print("    ✅ Created team statistics from match data")
    
    def create_head_to_head_from_matches(self):
        """Create head-to-head data from match data"""
        print("  📊 Creating head-to-head data from match data...")
        
        for league in ['Premier League', 'La Liga', 'Bundesliga']:
            league_teams = [t for t in self.data['teams'].keys() if self.data['teams'][t]['league'] == league]
            
            for i, team1 in enumerate(league_teams):
                for j, team2 in enumerate(league_teams):
                    if i != j:
                        key = f"{team1}_vs_{team2}"
                        
                        # Find matches between these teams
                        h2h_matches = [m for m in self.data['matches'] 
                                     if m['league'] == league and
                                     ((m['home_team'] == team1 and m['away_team'] == team2) or
                                      (m['home_team'] == team2 and m['away_team'] == team1)) and
                                     m.get('status') == 'finished']
                        
                        if h2h_matches:
                            team1_wins = team2_wins = draws = team1_goals = team2_goals = 0
                            
                            for match in h2h_matches:
                                if match['home_team'] == team1:
                                    team1_score = match.get('home_score', 0)
                                    team2_score = match.get('away_score', 0)
                                else:
                                    team1_score = match.get('away_score', 0)
                                    team2_score = match.get('home_score', 0)
                                
                                team1_goals += team1_score
                                team2_goals += team2_score
                                
                                if team1_score > team2_score:
                                    team1_wins += 1
                                elif team1_score < team2_score:
                                    team2_wins += 1
                                else:
                                    draws += 1
                            
                            self.data['head_to_head'][key] = {
                                'home_team': team1,
                                'away_team': team2,
                                'league': league,
                                'total_matches': len(h2h_matches),
                                'home_wins': team1_wins,
                                'away_wins': team2_wins,
                                'draws': draws,
                                'home_goals': team1_goals,
                                'away_goals': team2_goals,
                                'last_updated': datetime.now().isoformat()
                            }
        
        print("    ✅ Created head-to-head data from match data")
    
    def create_form_data_from_matches(self):
        """Create form data from match data"""
        print("  📊 Creating form data from match data...")
        
        for team_name, team_data in self.data['teams'].items():
            league = team_data['league']
            
            # Get team's recent matches
            team_matches = [m for m in self.data['matches'] 
                          if m['league'] == league and 
                          (m['home_team'] == team_name or m['away_team'] == team_name) and
                          m.get('status') == 'finished']
            
            if not team_matches:
                continue
            
            # Sort by date (most recent first) and take last 10
            recent_matches = sorted(team_matches, 
                                  key=lambda x: x.get('date', ''), 
                                  reverse=True)[:10]
            
            form_matches = []
            for match in recent_matches:
                if match['home_team'] == team_name:
                    team_score = match.get('home_score', 0)
                    opponent_score = match.get('away_score', 0)
                    venue = 'Home'
                else:
                    team_score = match.get('away_score', 0)
                    opponent_score = match.get('home_score', 0)
                    venue = 'Away'
                
                if team_score > opponent_score:
                    result = 'W'
                elif team_score < opponent_score:
                    result = 'L'
                else:
                    result = 'D'
                
                form_matches.append({
                    'result': result,
                    'goals_for': team_score,
                    'goals_against': opponent_score,
                    'opponent': match['away_team'] if match['home_team'] == team_name else match['home_team'],
                    'venue': venue
                })
            
            self.data['form_data'][team_name] = {
                'league': league,
                'last_10_matches': form_matches,
                'form_string': ''.join([m['result'] for m in form_matches]),
                'points_last_10': sum([3 if m['result'] == 'W' else 1 if m['result'] == 'D' else 0 for m in form_matches]),
                'goals_for_last_10': sum([m['goals_for'] for m in form_matches]),
                'goals_against_last_10': sum([m['goals_against'] for m in form_matches]),
                'clean_sheets_last_10': len([m for m in form_matches if m['goals_against'] == 0]),
                'failed_to_score_last_10': len([m for m in form_matches if m['goals_for'] == 0]),
                'last_updated': datetime.now().isoformat()
            }
        
        print("    ✅ Created form data from match data")
    
    def scrape_all_leagues_comprehensive(self):
        """Scrape all leagues comprehensively using reliable sources"""
        print("🚀 Starting Comprehensive Soccer Data Scraping...")
        print("=" * 60)
        print("Using scrape-friendly, open-license sources:")
        print("• Football-Data.co.uk (CSV downloads)")
        print("• OpenLigaDB (Bundesliga JSON API)")
        print("• Wikidata (CC0 license team metadata)")
        print("• FiveThirtyEight SPI (GitHub CSV)")
        print("• ClubElo (CSV API)")
        print("=" * 60)
        
        start_time = time.time()
        
        # Scrape from reliable sources
        self.scrape_football_data_co_uk()
        self.scrape_openligadb_bundesliga()
        self.scrape_wikidata_teams()
        self.scrape_fivethirtyeight_spi()
        self.scrape_clubelo_ratings()
        
        # Create synthetic data for missing information
        self.create_synthetic_data_for_missing_teams()
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n✅ Comprehensive scraping completed in {duration:.2f} seconds")
        print(f"📊 Total data collected:")
        print(f"   Teams: {len(self.data['teams'])}")
        print(f"   Matches: {len(self.data['matches'])}")
        
        # Show breakdown by league
        for league in ['Premier League', 'La Liga', 'Bundesliga']:
            league_teams = len([t for t in self.data['teams'].keys() if self.data['teams'][t]['league'] == league])
            league_matches = len([m for m in self.data['matches'] if m['league'] == league])
            print(f"   {league}: {league_teams} teams, {league_matches} matches")
        
        return self.data
    
    def save_comprehensive_data(self):
        """Save all scraped data to files"""
        print("\n💾 Saving Comprehensive Data...")
        
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Save each data type
        data_files = {
            'teams.json': self.data['teams'],
            'matches.json': self.data['matches'],
            'players.json': self.data['players'],
            'league_tables.json': self.data['league_tables'],
            'team_stats.json': self.data['team_stats'],
            'head_to_head.json': self.data['head_to_head'],
            'form_data.json': self.data['form_data'],
            'injury_data.json': self.data['injury_data'],
            'transfer_data.json': self.data['transfer_data'],
            'coaching_data.json': self.data['coaching_data'],
            'stadium_data.json': self.data['stadium_data'],
            'weather_data.json': self.data['weather_data'],
            'referee_data.json': self.data['referee_data']
        }
        
        for filename, data in data_files.items():
            try:
                filepath = os.path.join('data', filename)
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"  ✅ Saved: {filename}")
            except Exception as e:
                print(f"  ❌ Error saving {filename}: {e}")
    
    def close(self):
        """Clean up resources"""
        self.session.close()
        for progress_bar in self.progress_bars.values():
            progress_bar.close()

def main():
    """Main function for console application"""
    print("⚽ Advanced Soccer Data Scraper")
    print("=" * 40)
    print("Using scrape-friendly, open-license sources")
    print("Focusing on Premier League, La Liga, and Bundesliga")
    print()
    
    # User confirmation
    response = input("Do you want to continue? (y/N): ")
    if response.lower() != 'y':
        print("Scraping cancelled.")
        return
    
    try:
        # Initialize scraper
        scraper = AdvancedSoccerScraper()
        
        # Start comprehensive scraping
        data = scraper.scrape_all_leagues_comprehensive()
        
        # Save data
        scraper.save_comprehensive_data()
        
        print("\n🎉 All done! Data has been saved to the 'data' directory.")
        print("You can now use this data to train advanced ML models.")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Scraping interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during scraping: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'scraper' in locals():
            scraper.close()

if __name__ == "__main__":
    main()
