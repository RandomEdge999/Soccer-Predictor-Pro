#!/usr/bin/env python3
"""
Test script for the real data scraper
"""

import asyncio
import json
from data_scraper import RealSoccerDataScraper, scrape_and_save_real_data

def test_real_scraper():
    """Test the real data scraper"""
    print("🧪 Testing Real Data Scraper...")
    print("=" * 50)
    
    try:
        # Test the scraper
        scraper = RealSoccerDataScraper()
        
        print("✅ Scraper initialized successfully")
        
        # Test scraping all leagues
        print("\n🌍 Scraping data from all leagues...")
        all_data = scraper.scrape_all_leagues_data()
        
        if all_data and all_data['teams']:
            print(f"✅ Successfully scraped {len(all_data['teams'])} teams")
            print(f"✅ Successfully scraped {len(all_data['matches'])} matches")
            
            # Show some sample data
            print("\n📊 Sample Teams:")
            for i, (team_name, team_data) in enumerate(list(all_data['teams'].items())[:5]):
                print(f"  {i+1}. {team_name} - {team_data.get('league', 'Unknown')}")
            
            print("\n⚽ Sample Matches:")
            for i, match in enumerate(all_data['matches'][:3]):
                print(f"  {i+1}. {match['home_team']} vs {match['away_team']} ({match['league']})")
            
            # Test saving data
            print("\n💾 Testing data saving...")
            result = scrape_and_save_real_data()
            
            if result:
                print("✅ Data saved successfully!")
            else:
                print("❌ Failed to save data")
                
        else:
            print("❌ No data scraped")
            
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        if 'scraper' in locals():
            scraper.close()
            print("\n🧹 Scraper cleaned up")

if __name__ == "__main__":
    test_real_scraper()

