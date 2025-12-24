import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

class MovieRecommender:
    def __init__(self, movies_df, ratings_df, tags_df, links_df):
        self.movies_df = movies_df
        self.ratings_df = ratings_df
        self.tags_df = tags_df
        self.links_df = links_df
        
        self._prepare_data()
        self._build_content_model()
        self._build_collaborative_model()

    def _prepare_data(self):
        # 1. Clean Titles
        self.movies_df['clean_title'] = self.movies_df['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True)
        
        # 2. Clean Genres
        self.movies_df['genres_str'] = self.movies_df['genres'].fillna('').str.replace('|', ' ')
        
        # 3. Clean Tags
        self.tags_df['tag'] = self.tags_df['tag'].fillna('')
        movie_tags = self.tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x)).reset_index()
        
        # 4. Merge everything
        self.movies_df = pd.merge(self.movies_df, movie_tags, on='movieId', how='left')
        self.movies_df = pd.merge(self.movies_df, self.links_df, on='movieId', how='left')
        self.movies_df['tag'] = self.movies_df['tag'].fillna('')
        
        # 5. Create Metadata Soup (Weighted)
        self.movies_df['soup'] = (
            (self.movies_df['clean_title'] + " ") * 3 + 
            self.movies_df['genres_str'] + " " + 
            self.movies_df['tag']
        )
        
        # Reverse mapping
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title']).drop_duplicates()

    def _build_content_model(self):
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies_df['soup'])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def _build_collaborative_model(self):
        # Pivot matrix: Users x Movies
        self.user_movie_matrix = self.ratings_df.pivot(index='userId', columns='movieId', values='rating')
        
        # Mean Centering (Subtract user average)
        self.user_means = self.user_movie_matrix.mean(axis=1)
        self.matrix_centered = self.user_movie_matrix.sub(self.user_means, axis=0).fillna(0)
        
        # SVD
        self.svd = TruncatedSVD(n_components=20, random_state=42)
        self.matrix_reduced = self.svd.fit_transform(self.matrix_centered)
        self.matrix_reconstructed = self.svd.inverse_transform(self.matrix_reduced)
        
        # Add mean back
        self.preds_df = pd.DataFrame(self.matrix_reconstructed, index=self.user_movie_matrix.index, columns=self.user_movie_matrix.columns)
        self.preds_df = self.preds_df.add(self.user_means, axis=0)

    def get_content_recommendations(self, title, num_recommendations=5):
        if title not in self.indices:
            return pd.DataFrame()
            
        idx = self.indices[title]
        if isinstance(idx, pd.Series): idx = idx.iloc[0]

        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:num_recommendations+1]
        
        movie_indices = [i[0] for i in sim_scores]
        return self.movies_df.iloc[movie_indices]

    def predict_user_rating(self, user_id, movie_title):
        movie_matches = self.movies_df[self.movies_df['title'] == movie_title]
        if movie_matches.empty: return None
        
        movie_id = movie_matches['movieId'].values[0]
        
        if user_id in self.preds_df.index and movie_id in self.preds_df.columns:
            pred = self.preds_df.loc[user_id, movie_id]
            return max(0.5, min(5.0, pred))
        return None