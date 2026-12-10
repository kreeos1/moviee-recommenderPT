
import streamlit as st
import pandas as pd

from src.movie_recommender import (
    DATA_DIR,
    load_prepared_splits,
    load_saved_model,
    save_model,
    similar_movies,
    filter_movies,
    UserBasedRecommender,
    evaluate,
    recommend,
    tune_model,
    log_recommendation_activity,
    load_prediction_logs
)

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write("Discover similar movies, search by genre, and get personalized recommendations.")


def display_movie_cards(data):
    if data is None or data.empty:
        st.info("No movies to display.")
        return

    for start in range(0, len(data), 3):
        columns = st.columns(3)

        for column, (_, movie) in zip(
            columns,
            data.iloc[start:start + 3].iterrows()
        ):
            with column:
                with st.container(border=True):
                    title = movie.get("title", "Unknown Movie")
                    genres = movie.get("genres", "Unknown")
                    year = movie.get("year", None)
                    average_rating = movie.get("average_rating", None)
                    rating_count = movie.get("rating_count", None)
                    predicted_rating = movie.get("predicted_rating", None)

                    st.subheader(str(title))

                    if pd.notna(year):
                        st.caption(f"Release Year: {int(year)}")

                    st.write(f"**Genres:** {genres}")

                    if pd.notna(average_rating) and float(average_rating) > 0:
                        st.write(f"**Average Rating:** {float(average_rating):.2f} / 5")

                    if pd.notna(rating_count):
                        st.write(f"**Number of Ratings:** {int(rating_count):,}")

                    if pd.notna(predicted_rating):
                        st.write(f"**Predicted Rating:** {float(predicted_rating):.2f} / 5")


@st.cache_data
def get_data():
    return load_prepared_splits()


@st.cache_resource
def train_model():
    movies, train, validation, test = get_data()

    final_train = pd.concat(
        [train, validation],
        ignore_index=True
    )

    model = load_saved_model()

    experiment_path = DATA_DIR / "experiment_results.csv"

    if model is not None and experiment_path.exists():
        tuning_results = pd.read_csv(experiment_path)

        tuning_results = tuning_results[
            ["k", "validation_rmse", "validation_mae"]
        ]

        best_k = model.k

        results = evaluate(
            model,
            test,
            movies
        )

        model_status = "Saved trained model loaded successfully."

    else:
        best_k, tuning_results = tune_model(
            train,
            validation,
            movies
        )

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

        experiment = tuning_results.copy()
        experiment["selected"] = experiment["k"] == best_k
        experiment["test_rmse"] = results["rmse"]
        experiment["test_mae"] = results["mae"]
        experiment["dataset"] = "MovieLens ml-latest-small"

        experiment.to_csv(
            experiment_path,
            index=False
        )

        model_status = "New model trained and saved successfully."

    return (
        movies,
        train,
        validation,
        test,
        final_train,
        model,
        results,
        best_k,
        tuning_results,
        model_status
    )


try:
    (
        movies,
        train,
        validation,
        test,
        final_train,
        model,
        results,
        best_k,
        tuning_results,
        model_status
    ) = train_model()

except Exception as error:
    st.error(f"Unable to load or train the recommendation model: {error}")
    st.stop()


st.success(model_status)

metric1, metric2, metric3 = st.columns(3)

metric1.metric("Total Movies", f"{len(movies):,}")
metric2.metric("Total Ratings", f"{len(train) + len(validation) + len(test):,}")
metric3.metric("Selected K Value", best_k)


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Similar Movies",
    "Movie Search",
    "Personalized Recommendations",
    "Model Evaluation",
    "Prediction Monitoring"
])


with tab1:
    st.header("Find Similar Movies")
    st.write("Enter a movie title to discover movies with similar genres.")

    movie_title = st.text_input(
        "Movie title",
        placeholder="Example: Toy Story"
    )

    if st.button("Find Similar Movies"):
        if movie_title.strip():
            try:
                matched_title, similar_results = similar_movies(
                    movies,
                    movie_title,
                    n=10
                )

                if matched_title and similar_results is not None and not similar_results.empty:
                    selected_movie = movies[
                        movies["title"] == matched_title
                    ]

                    st.subheader("Selected Movie")

                    if not selected_movie.empty:
                        display_movie_cards(selected_movie)

                    st.subheader("10 Similar Movies")

                    display_movie_cards(similar_results)

                else:
                    st.warning("Movie not found. Please try another title.")

            except SystemExit as error:
                st.warning(str(error))

        else:
            st.warning("Please enter a movie title.")


with tab2:
    st.header("Search Movies")
    st.write("Find movies based on genre and release year.")

    genres = sorted({
        genre
        for genre_list in movies["genres"].dropna()
        for genre in genre_list.split("|")
        if genre != "(no genres listed)"
    })

    col1, col2 = st.columns(2)

    with col1:
        selected_genre = st.selectbox(
            "Select genre",
            ["All Genres"] + genres
        )

    with col2:
        year_range = st.slider(
            "Release year",
            min_value=1900,
            max_value=2026,
            value=(2000, 2020)
        )

    min_ratings = st.number_input(
        "Minimum number of ratings",
        min_value=0,
        max_value=1000,
        value=20
    )

    if st.button("Search Movies"):
        genre_filter = (
            None if selected_genre == "All Genres"
            else selected_genre
        )

        filtered = filter_movies(
            movies,
            final_train,
            genre=genre_filter,
            start_year=year_range[0],
            end_year=year_range[1],
            min_ratings=int(min_ratings)
        )

        if filtered is not None and not filtered.empty:
            display_movie_cards(filtered)

            st.caption(f"{len(filtered)} movies found.")

        else:
            st.warning("No movies matched your filters.")


with tab3:
    st.header("Personalized Movie Recommendations")
    st.write("Get movie suggestions based on a user's previous ratings.")

    user_ids = sorted(final_train["userId"].unique().tolist())

    selected_user = st.selectbox(
        "Select user ID",
        user_ids
    )

    recommendation_count = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10
    )

    if st.button("Generate Recommendations"):
        recommendations = recommend(
            model,
            movies,
            final_train,
            int(selected_user),
            n=recommendation_count,
            min_ratings=5
        )

        if recommendations is not None and not recommendations.empty:
            log_recommendation_activity(
                int(selected_user),
                recommendation_count,
                recommendations
            )

            display_movie_cards(recommendations)

            st.success("Recommendation activity recorded successfully.")

        else:
            st.warning("No recommendations available for this user.")


with tab4:
    st.header("Model Evaluation")
    st.write("Compare the recommendation model against the baseline.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Baseline RMSE",
            f"{results['baseline_rmse']:.3f}"
        )

        st.metric(
            "Baseline MAE",
            f"{results['baseline_mae']:.3f}"
        )

    with col2:
        st.metric(
            "Model RMSE",
            f"{results['rmse']:.3f}"
        )

        st.metric(
            "Model MAE",
            f"{results['mae']:.3f}"
        )

    st.subheader("Hyperparameter Tuning")
    st.write("The model tests different values of k using the validation dataset.")

    st.dataframe(
        tuning_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Performance Comparison")

    comparison = pd.DataFrame({
        "Metric": ["RMSE", "MAE"],
        "Baseline": [
            results["baseline_rmse"],
            results["baseline_mae"]
        ],
        "Recommendation Model": [
            results["rmse"],
            results["mae"]
        ]
    })

    st.bar_chart(
        comparison.set_index("Metric")
    )

    errors = results["errors"]

    st.subheader("Error Analysis")

    error_col1, error_col2, error_col3 = st.columns(3)

    error_col1.metric(
        "Average Absolute Error",
        f"{errors.mean():.3f}"
    )

    error_col2.metric(
        "Predictions Within 0.5",
        f"{(errors <= 0.5).mean() * 100:.2f}%"
    )

    error_col3.metric(
        "Predictions Above 1.0 Error",
        f"{(errors > 1.0).mean() * 100:.2f}%"
    )

    st.subheader("10 Most Inaccurate Predictions")

    st.dataframe(
        results["error_examples"],
        use_container_width=True,
        hide_index=True
    )


with tab5:
    st.header("Prediction Activity Monitoring")
    st.write("Monitor recorded personalized recommendation requests.")

    logs = load_prediction_logs()

    if not logs.empty:
        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Total Requests",
            len(logs)
        )

        metric2.metric(
            "Unique Users",
            logs["user_id"].nunique()
        )

        metric3.metric(
            "Movies Recommended",
            int(logs["generated_count"].sum())
        )

        st.subheader("Recommendation Activity")

        st.dataframe(
            logs.sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No recommendation activity has been recorded yet.")


st.divider()
st.caption("Machine Learning Project | Movie Recommendation System")
