# CineMatch-Hybrid-Recommender
# CineMatch: Hybrid Movie Recommendation Engine 🎬

![App Screenshot](<img width="890" height="592" alt="screenshot" src="https://github.com/user-attachments/assets/03ba040a-010b-404e-ba6a-d6c3a4464ab3" />)

## Project Overview
CineMatch is a full-stack machine learning web application that provides personalized movie recommendations. Unlike simple recommenders, CineMatch utilizes a **Hybrid Architecture** combining two distinct algorithms to solve the "Cold Start" and "User Preference" problems simultaneously.

1.  **Content-Based Engine (TF-IDF):** Analyzes movie metadata (Titles, Genres, and Keywords) to find semantic similarities. This allows users to find similar movies even without prior rating history.
2.  **Collaborative Filtering Engine (SVD):** Uses Matrix Factorization (Truncated SVD) with mean-centering normalization to predict a specific user's rating (1-5 stars) for a movie they haven't seen.

## Key Features
* **Interactive UI:** Built with Streamlit, featuring a real-time search and clean grid layout.
* **Real-Time Data Fetching:** Integrates with the **TMDB API** to fetch high-resolution movie posters dynamically.
* **Advanced NLP:** Implements a "Metadata Soup" approach, weighting Titles (3x), Genres, and Tags to improve similarity matching for sequels and franchises.
* **Mathematical Rigor:** The collaborative model employs **Mean Centering** to handle user bias (optimists vs. pessimists) before matrix decomposition.

## Technical Architecture
* **Frontend:** Streamlit (Python)
* **Machine Learning:** Scikit-Learn (TF-IDF, Cosine Similarity, Truncated SVD)
* **Data Processing:** Pandas (ETL pipeline to merge MovieLens ratings, tags, and TMDB links)
* **API Integration:** The Movie Database (TMDB) API

## Project Structure
* `app.py`: The frontend application logic, handling state management and API calls for posters.
* `recommender.py`: The ML core. Contains the `MovieRecommender` class which encapsulates the vectorization and matrix factorization logic.
* `data_loader.py`: An ETL script that automatically downloads, extracts, and cleans the MovieLens Small dataset.

## How to Run Locally
1.  Clone the repository:
    ```bash
    git clone [https://github.com/YOUR_USERNAME/CineMatch-Hybrid-Recommender.git](https://github.com/YOUR_USERNAME/CineMatch-Hybrid-Recommender.git)
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the application:
    ```bash
    streamlit run app.py
    ```

---
*Author: Mohammed Faisal Khan*
