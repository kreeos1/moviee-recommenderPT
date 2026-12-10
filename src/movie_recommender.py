
import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FOLDER = DATA_DIR / "ml-latest-small"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "user_recommender.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
LOG_PATH = DATA_DIR / "prediction_logs.csv"

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
RANDOM_STATE = 42
K_VALUES = [10, 20, 30, 40, 50]


def load_data():
    ratings_path = FOLDER / "ratings.csv"

    if not ratings_path.exists():
        print("Downloading MovieLens dataset...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        with urllib.request.urlopen(URL, timeout=60) as response:
            zipfile.ZipFile(
                io.BytesIO(response.read())
            ).extractall(DATA_DIR)

    movies = pd.read_csv(FOLDER / "movies.csv")
    ratings = pd.read_csv(FOLDER / "ratings.csv")

    return movies, ratings


def load_prepared_splits():
    required_files = [
        "cleaned_movies.csv",
        "train_ratings.csv",
        "validation_ratings.csv",
        "test_ratings.csv"
    ]

    missing_files = [
        file for file in required_files
        if not (DATA_DIR / file).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing prepared datasets: "
            + ", ".join(missing_files)
            + ". Run py src\\data_preprocessing.py first."
        )

    movies = pd.read_csv(DATA_DIR / "cleaned_movies.csv")
    train = pd.read_csv(DATA_DIR / "train_ratings.csv")
    validation = pd.read_csv(DATA_DIR / "validation_ratings.csv")
    test = pd.read_csv(DATA_DIR / "test_ratings.csv")

    return movies, train, validation, test


def save_model(model, best_k, results, training_count):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model": "User-Based Collaborative Filtering",
        "dataset": "MovieLens ml-latest-small",
        "best_k": best_k,
        "training_ratings": training_count,
        "test_rmse": round(float(results["rmse"]), 3),
        "test_mae": round(float(results["mae"]), 3),
        "baseline_rmse": round(float(results["baseline_rmse"]), 3),
        "baseline_mae": round(float(results["baseline_mae"]), 3),
        "saved_at": datetime.now().isoformat()
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nTRAINED MODEL SAVED")
    print("-" * 40)
    print(f"Model: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")


def load_saved_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


def similar_movies(movies, title, n=10):
    matches = movies[
        movies.title.str.contains(
            title,
            case=False,
            regex=False,
            na=False
        )
    ]

    if matches.empty:
        raise SystemExit(f"No movie matching '{title}'")

    i = matches.index[0]

    genres = movies["genres"].fillna("(no genres listed)")

    genre_pipeline = Pipeline([
        ("vectorizer", CountVectorizer(token_pattern=r"[^|]+"))
    ])

    genre_numbers = genre_pipeline.fit_transform(genres)

    scores = cosine_similarity(
        genre_numbers[i], genre_numbers
    ).ravel()

    scores[i] = -1

    top = np.argsort(-scores, kind="stable")[:n]

    return movies.title.iloc[i], movies.iloc[top].assign(
        similarity=scores[top].round(2)
    )


def filter_movies(
    movies,
    ratings,
    genre=None,
    start_year=2000,
    end_year=2020,
    n=10,
    min_ratings=5
):
    result = movies.drop(
        columns=["average_rating", "rating_count"],
        errors="ignore"
    ).copy()

    result["year"] = pd.to_numeric(
        result["title"].str.extract(r"\((\d{4})\)\s*$")[0],
        errors="coerce"
    )

    if genre and genre != "All Genres":
        genre_match = result["genres"].fillna("").str.split(
            "|", regex=False
        ).apply(
            lambda genres: genre.lower() in [
                g.lower() for g in genres
            ]
        )
    else:
        genre_match = pd.Series(
            True,
            index=result.index
        )

    year_match = result["year"].between(
        start_year,
        end_year
    )

    result = result[genre_match & year_match]

    if result.empty:
        return result

    movie_ratings = ratings.groupby("movieId").agg(
        average_rating=("rating", "mean"),
        rating_count=("rating", "count")
    ).reset_index()

    result = result.merge(
        movie_ratings,
        on="movieId",
        how="left"
    )

    result["average_rating"] = result["average_rating"].fillna(0)
    result["rating_count"] = (
        result["rating_count"].fillna(0).astype(int)
    )

    result = result[
        result["rating_count"] >= min_ratings
    ]

    if result.empty:
        return result

    result = result.sort_values(
        by=["average_rating", "rating_count"],
        ascending=[False, False]
    )

    return result[
        [
            "title",
            "genres",
            "year",
            "average_rating",
            "rating_count"
        ]
    ].head(n).round(
        {"average_rating": 2}
    ).reset_index(drop=True)


class UserBasedRecommender:

    def __init__(self, k=30):
        self.k = k

    def fit(self, train):
        self.avg = train.rating.mean()

        table = train.pivot_table(
            index="userId",
            columns="movieId",
            values="rating",
            fill_value=0
        )

        self.users = table.index
        self.movies = table.columns

        self.ratings = table.to_numpy()
        self.rated = (self.ratings > 0).astype(float)

        self.similarity = cosine_similarity(self.ratings)

        np.fill_diagonal(self.similarity, 0)

        return self

    def predict_for_user(self, user_id):
        u = self.users.get_loc(user_id)

        neighbors = np.argsort(
            -self.similarity[u]
        )[:self.k]

        weights = self.similarity[u, neighbors]

        total = weights @ self.ratings[neighbors]
        count = weights @ self.rated[neighbors]

        safe_count = np.where(count > 0, count, 1)

        return np.where(
            count > 0,
            total / safe_count,
            self.avg
        )


def rmse(predicted, actual):
    return np.sqrt(
        np.mean(
            (np.array(predicted) - np.array(actual)) ** 2
        )
    )


def evaluate(model, test, movies=None):
    guesses = []
    cache = {}

    for user, movie in zip(test.userId, test.movieId):
        if user not in model.users or movie not in model.movies:
            guesses.append(model.avg)
            continue

        if user not in cache:
            cache[user] = model.predict_for_user(user)

        guesses.append(
            cache[user][model.movies.get_loc(movie)]
        )

    actual = test.rating.to_numpy()
    predictions = np.array(guesses)

    errors = np.abs(predictions - actual)

    error_examples = test[
        ["userId", "movieId", "rating"]
    ].copy()

    error_examples["predicted_rating"] = predictions
    error_examples["absolute_error"] = errors

    if movies is not None:
        error_examples = error_examples.merge(
            movies[["movieId", "title"]],
            on="movieId",
            how="left"
        )

    error_examples = error_examples.sort_values(
        "absolute_error",
        ascending=False
    ).head(10)

    return {
        "rmse": rmse(predictions, actual),
        "mae": mean_absolute_error(actual, predictions),
        "baseline_rmse": rmse(
            [model.avg] * len(actual),
            actual
        ),
        "baseline_mae": mean_absolute_error(
            actual,
            [model.avg] * len(actual)
        ),
        "predictions": predictions,
        "actual": actual,
        "errors": errors,
        "error_examples": error_examples
    }


def tune_model(train, validation, movies):
    model = UserBasedRecommender(k=30).fit(train)

    results = []

    for k in K_VALUES:
        model.k = k

        scores = evaluate(model, validation, movies)

        results.append({
            "k": k,
            "validation_rmse": scores["rmse"],
            "validation_mae": scores["mae"]
        })

    comparison = pd.DataFrame(results)

    best_k = int(
        comparison.loc[
            comparison["validation_rmse"].idxmin(),
            "k"
        ]
    )

    return best_k, comparison


def recommend(
    model,
    movies,
    train,
    user_id,
    n=10,
    min_ratings=5
):
    if user_id not in model.users:
        raise SystemExit(f"Unknown user {user_id}")

    scores = pd.Series(
        model.predict_for_user(user_id),
        index=model.movies
    )

    watched = train.loc[
        train.userId == user_id,
        "movieId"
    ]

    counts = train.movieId.value_counts()

    popular = counts[
        counts >= min_ratings
    ].index

    scores = scores[
        scores.index.isin(popular)
        & ~scores.index.isin(watched)
    ]

    top = scores.nlargest(n)

    result = movies.set_index("movieId").loc[
        top.index,
        ["title", "genres"]
    ]

    result["predicted_rating"] = top.round(2)

    return result


def log_recommendation_activity(user_id, requested_count, recommendations):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    record = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user_id": user_id,
        "requested_count": requested_count,
        "generated_count": len(recommendations),
        "recommended_movies": json.dumps(
            recommendations["title"].tolist()
        )
    }])

    record.to_csv(
        LOG_PATH,
        mode="a",
        header=not LOG_PATH.exists(),
        index=False
    )


def load_prediction_logs():
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=[
            "timestamp",
            "user_id",
            "requested_count",
            "generated_count",
            "recommended_movies"
        ])

    return pd.read_csv(LOG_PATH)


def main():
    parser = argparse.ArgumentParser(
        description="Movie Recommendation System"
    )

    parser.add_argument("--movie")
    parser.add_argument("--genre")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2020)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--min-ratings", type=int, default=5)
    parser.add_argument("--user", type=int, default=1)

    args = parser.parse_args()

    if args.limit < 1:
        raise SystemExit("Error: Limit must be at least 1.")

    if args.min_ratings < 1:
        raise SystemExit("Error: Minimum ratings must be at least 1.")

    movies, ratings = load_data()

    print(
        f"Loaded {len(ratings)} ratings, "
        f"{ratings.userId.nunique()} users, "
        f"{len(movies)} movies"
    )

    if args.genre:
        if args.start_year > args.end_year:
            raise SystemExit(
                "Error: Start year cannot be greater than end year."
            )

        result = filter_movies(
            movies,
            ratings,
            args.genre,
            args.start_year,
            args.end_year,
            n=args.limit,
            min_ratings=args.min_ratings
        )

        print(
            f"\nTop {args.genre} Movies "
            f"({args.start_year}-{args.end_year}):"
        )

        if not result.empty:
            print(result.to_string(index=False))
        else:
            print("No matching movies found.")

        return

    if args.movie:
        try:
            title, result = similar_movies(
                movies,
                args.movie,
                n=args.limit
            )
        except SystemExit as error:
            print(error)
            return

        print(f"\nMovies similar to {title}:")

        print(
            result[
                ["title", "genres", "similarity"]
            ].to_string(index=False)
        )

        return

    movies, train, validation, test = load_prepared_splits()

    print("\nDATASET SPLIT")
    print("-" * 40)
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(test)}")

    print("\nHYPERPARAMETER TUNING")
    print("-" * 40)

    best_k, comparison = tune_model(
        train,
        validation,
        movies
    )

    print(comparison.to_string(index=False))
    print(f"\nBest k value: {best_k}")

    final_train = pd.concat(
        [train, validation],
        ignore_index=True
    )

    print("\nTRAINING FINAL MODEL")
    print("-" * 40)

    model = UserBasedRecommender(
        k=best_k
    ).fit(final_train)

    results = evaluate(
        model,
        test,
        movies
    )

    save_model(
        model,
        best_k,
        results,
        len(final_train)
    )

    print("\nFINAL TEST RESULTS")
    print("-" * 40)
    print(f"Baseline RMSE: {results['baseline_rmse']:.3f}")
    print(f"Model RMSE: {results['rmse']:.3f}")
    print(f"Baseline MAE: {results['baseline_mae']:.3f}")
    print(f"Model MAE: {results['mae']:.3f}")

    errors = results["errors"]

    print("\nERROR ANALYSIS")
    print("-" * 40)
    print(f"Average Absolute Error: {errors.mean():.3f}")
    print(f"Predictions within 0.5: {(errors <= 0.5).mean() * 100:.2f}%")
    print(f"Predictions within 1.0: {(errors <= 1.0).mean() * 100:.2f}%")
    print(f"Predictions above 1.0 error: {(errors > 1.0).mean() * 100:.2f}%")

    print("\n10 MOST INACCURATE PREDICTIONS")
    print("-" * 40)
    print(
        results["error_examples"].to_string(index=False)
    )

    print(f"\nTop picks for user {args.user}:")

    try:
        print(
            recommend(
                model,
                movies,
                final_train,
                args.user,
                min_ratings=5
            ).to_string()
        )
    except SystemExit as error:
        print(error)

    experiment = comparison.copy()
    experiment["selected"] = experiment["k"] == best_k
    experiment["test_rmse"] = results["rmse"]
    experiment["test_mae"] = results["mae"]
    experiment["dataset"] = "MovieLens ml-latest-small"

    experiment.to_csv(
        DATA_DIR / "experiment_results.csv",
        index=False
    )

    print("\nExperiment results saved to data/experiment_results.csv")


if __name__ == "__main__":
    main()
