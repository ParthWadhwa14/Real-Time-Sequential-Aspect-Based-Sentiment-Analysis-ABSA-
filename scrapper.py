from google_play_scraper import Sort, reviews
import pandas as pd

def scrape_app_complaints(app_package, count=200):
    print(f"🕵️‍♂️ Scraping reviews for {app_package}...")
    
    # Fetch reviews directly from the Play Store
    result, continuation_token = reviews(
        app_package,
        lang='en', 
        country='in', 
        sort=Sort.NEWEST, 
        count=count
    )
    
    raw_reviews = []
    
    for review in result:

            clean_text = review['content'].replace('\n', ' ').strip()
            # Only keep reviews long enough to actually contain an aspect
            if len(clean_text) > 30:
                raw_reviews.append({'raw_text': clean_text})
                
    df = pd.DataFrame(raw_reviews)
    df.to_csv('adobe.csv', index=False)
    print(f"✅ Scraping complete! Harvested {len(df)} app reviews.")

if __name__ == "__main__":
    # Example: Zomato (Restaurant delivery fits your existing 'food' domain nicely)
    # You can change this to any package name (e.g., 'com.whatsapp', 'com.spotify.music')
    scrape_app_complaints('com.pinterest', count=1000)