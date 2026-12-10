
import unittest

import numpy as np
import pandas as pd

from src.movie_recommender import (
    similar_movies,
    filter_movies,
    UserBasedRecommender
)


class TestMovieRecommender(unittest.TestCase):

    def setUp(self):
        self.movies = pd.DataFrame({
            "movieId": [1, 2, 3],
            "title": [
                "Toy Story (1995)",
                "Toy Story 2 (1999)",
                "Heat (1995)"
            ],
            "genres": [
                "Adventure|Animation|Children|Comedy",
                "Adventure|Animation|Children|Comedy",
                "Action|Crime|Thriller"
            ]
        })

        self.ratings = pd.DataFrame({
            "userId": [1, 2, 1, 2, 3],
            "movieId": [1, 1, 2, 2, 3],
            "rating": [5.0, 4.0, 4.0, 3.0, 5.0]
        })

    def test_similar_movies(self):
        title, results = similar_movies(
            self.movies,
            "Toy Story",
            n=1
        )

        self.assertEqual(title, "Toy Story (1995)")
        self.assertEqual(len(results), 1)
        self.assertIn("similarity", results.columns)

    def test_filter_movies(self):
        results = filter_movies(
            self.movies,
            self.ratings,
            genre="Adventure",
            start_year=1990,
            end_year=2000,
            min_ratings=1,
            n=10
        )

        self.assertFalse(results.empty)
        self.assertTrue(
            results["genres"].str.contains("Adventure").all()
        )

    def test_model_training(self):
        model = UserBasedRecommender(k=2)
        model.fit(self.ratings)

        self.assertIsNotNone(model.similarity)
        self.assertEqual(len(model.users), 3)

    def test_prediction(self):
        model = UserBasedRecommender(k=2)
        model.fit(self.ratings)

        predictions = model.predict_for_user(1)

        self.assertEqual(len(predictions), 3)
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
