
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FOLDER = DATA_DIR / "ml-latest-small"
RANDOM_STATE = 42

movies = pd.read_csv(FOLDER / "movies.csv")
ratings = pd.read_csv(FOLDER / "ratings.csv")

movies = movies.drop_duplicates(subset="movieId")
ratings = ratings.drop_duplicates(subset=["userId", "movieId"])

movies["genres"] = movies["genres"].fillna("(no genres listed)")

movies["year"] = pd.to_numeric(
    movies["title"].str.extract(r"\((\d{4})\)\s*$")[0],
    errors="coerce"
)

movies["genres_list"] = movies["genres"].apply(
    lambda value: value.split("|")
)

ratings["rating"] = ratings["rating"].clip(0.5, 5.0)

train_ratings, temporary_ratings = train_test_split(
    ratings,
    test_size=0.20,
    random_state=RANDOM_STATE
)

validation_ratings, test_ratings = train_test_split(
    temporary_ratings,
    test_size=0.50,
    random_state=RANDOM_STATE
)

movie_stats = train_ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
).reset_index()

cleaned_movies = movies.merge(
    movie_stats,
    on="movieId",
    how="left"
)

cleaned_movies["average_rating"] = cleaned_movies["average_rating"].fillna(0)
cleaned_movies["rating_count"] = cleaned_movies["rating_count"].fillna(0).astype(int)

cleaned_movies.to_csv(DATA_DIR / "cleaned_movies.csv", index=False)
ratings.to_csv(DATA_DIR / "cleaned_ratings.csv", index=False)
train_ratings.to_csv(DATA_DIR / "train_ratings.csv", index=False)
validation_ratings.to_csv(DATA_DIR / "validation_ratings.csv", index=False)
test_ratings.to_csv(DATA_DIR / "test_ratings.csv", index=False)

print("DATA PREPROCESSING COMPLETED!")
print("-" * 40)

print("Total movies:", len(cleaned_movies))
print("Total ratings:", len(ratings))

print("\nDATASET SPLIT")
print("-" * 40)

print(f"Training ratings: {len(train_ratings)} ({len(train_ratings) / len(ratings) * 100:.1f}%)")
print(f"Validation ratings: {len(validation_ratings)} ({len(validation_ratings) / len(ratings) * 100:.1f}%)")
print(f"Testing ratings: {len(test_ratings)} ({len(test_ratings) / len(ratings) * 100:.1f}%)")

print("\nFEATURE ENGINEERING")
print("-" * 40)

print("Movies without training ratings:", (cleaned_movies["rating_count"] == 0).sum())
print("Average movie ratings calculated using training data only.")

print("\nSAVED FILES")
print("-" * 40)

print("data/cleaned_movies.csv")
print("data/cleaned_ratings.csv")
print("data/train_ratings.csv")
print("data/validation_ratings.csv")
print("data/test_ratings.csv")
