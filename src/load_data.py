import os
import logging
import requests

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'data_loading.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# List of public raw GitHub URLs hosting the Kaggle Twitter Entity Sentiment validation dataset
DATASET_URLS = [
    "https://raw.githubusercontent.com/collins-ugwu/Twitter-Entity-Sentiment-Analysis/main/twitter_validation.csv",
    "https://raw.githubusercontent.com/11Shraddha/SentimentAnalysis_NLP/main/twitter_validation.csv",
    "https://raw.githubusercontent.com/11Shraddha/SentimentAnalysis_NLP/master/twitter_validation.csv",
    "https://raw.githubusercontent.com/collins-ugwu/Twitter-Entity-Sentiment-Analysis/master/twitter_validation.csv"
]

def download_twitter_data(output_path):
    """
    Downloads raw Twitter Sentiment validation CSV trying a list of fallback URLs.
    """
    logger.info("Initializing Twitter sentiment dataset download...")
    
    success = False
    for url in DATASET_URLS:
        logger.info(f"Attempting to fetch data from: {url}")
        try:
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                logger.info(f"Success! Status Code: 200. Content length: {len(response.content)} bytes.")
                # Ensure target directory exists
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                # Save to local csv
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                logger.info(f"Saved Twitter sentiment dataset to: {os.path.abspath(output_path)}")
                success = True
                break
            else:
                logger.warning(f"URL returned status code {response.status_code}. Trying next fallback URL...")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to fetch from {url} due to request error: {e}. Trying next fallback...")
            
    if not success:
        raise ConnectionError("Failed to download the Twitter sentiment dataset from all fallback URLs.")

def main():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_file = os.path.join(base_dir, '..', 'data', 'twitter_sentiment.csv')
        download_twitter_data(output_file)
    except Exception as e:
        logger.error(f"Critical execution error in load_data.py main: {e}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    main()
