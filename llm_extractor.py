import pandas as pd
import os
import time
from groq import Groq
from dotenv import load_dotenv
load_dotenv()
# Initialize the Groq client
# Make sure your GROQ_API_KEY environment variable is set in your terminal
GROQ_API_KEY=os.getenv('GROQ_API_KEY')
client = Groq()


def extract_triplets(text):
    """Feeds raw text to Llama 3 via Groq to output the M-ABSA format."""
    
    system_prompt = """
    You are an autonomous data engineering agent for an Aspect-Based Sentiment Analysis pipeline.
    Your job is to extract complaints from raw app reviews.
    
    RULES:
    1. Extract the aspect term, the aspect category, and the sentiment (MUST BE 'negative').
    2. Output STRICTLY in this exact string format, nothing else:
    [Raw Text]####[['aspect_term', 'category', 'negative']]
    3. Do NOT use markdown code blocks. Do NOT say "Here is the output".
    4. If there is no clear aspect, output: [Raw Text]####[]
    """
    
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b", 
            temperature=0.0, # Zero creativity ensures it follows our strict string format
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Extract triplets from this review:\n\n{text}"}
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️ API Error: {e}")
        return None

def run_extraction_pipeline():
    print("🚀 Booting up Groq/GPT Extraction Agent...")
    
    try:
        df = pd.read_csv('combined_output.csv')
    except FileNotFoundError:
        print("❌ Could not find combined_output.csv. Run scraper.py first.")
        return

    formatted_data = []
    total_rows = len(df)
    
    for index, row in df.iterrows():
        raw_text = row['raw_text']
        print(f"Processing {index + 1}/{total_rows}...")
        
        extracted_line = extract_triplets(raw_text)
        
        # Validation check to ensure Llama didn't hallucinate extra text
        if extracted_line and "####" in extracted_line:
            formatted_data.append(extracted_line)
            
        # Groq is incredibly fast, but we still pace slightly to respect free tier rate limits
        time.sleep(0.5)
        
    # Save directly to your synthetic data folder
    output_path = 'data/synthetic_data/train.txt'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Append mode ('a') so you can run this script multiple times and build a massive dataset
    with open(output_path, 'a', encoding='utf-8') as f:
        for line in formatted_data:
            f.write(line + '\n')
            
    print(f"\n✅ ETL Pipeline Complete! Extracted {len(formatted_data)} clean rows.")
    print(f"Data saved to: {output_path}")

if __name__ == "__main__":
    run_extraction_pipeline()