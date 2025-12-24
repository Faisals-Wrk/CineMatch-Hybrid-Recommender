# This script handles the "ETL" (Extract, Transform, Load
import pandas as pd
import requests
import zipfile
import io
import os

def load_data():
    """
    Downloads and loads the MovieLens Small dataset.
    """
    # URL for the MovieLens Small dataset
    URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    SAVE_PATH = "ml-latest-small"  # Variable name fixed

    # 1. Download Data if missing
    if not os.path.exists(SAVE_PATH):
        print(f"Downloading MovieLens Dataset from {URL}...")
        try:
            response = requests.get(URL)
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                z.extractall(".")
            print("Download Complete!")
        except Exception as e:
            print(f"Error downloading data: {e}")
            return None, None, None, None

    # 2. Load CSV files
    try:
        movies_df = pd.read_csv(os.path.join(SAVE_PATH, "movies.csv"))
        ratings_df = pd.read_csv(os.path.join(SAVE_PATH, "ratings.csv"))
        tags_df = pd.read_csv(os.path.join(SAVE_PATH, "tags.csv"))
        links_df = pd.read_csv(os.path.join(SAVE_PATH, "links.csv"))
        return movies_df, ratings_df, tags_df, links_df
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return None, None, None, None

if __name__ == "__main__":
    m, r, t, l = load_data()
    if m is not None:
        print(f"Success! Movies: {m.shape[0]}")