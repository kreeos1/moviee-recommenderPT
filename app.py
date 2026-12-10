
import streamlit as st
import pandas as pd

from src.movie_recommender import (
    load_prepared_splits,
    similar_movies,
    filter_movies,
    UserBasedRecommender,
    evaluate,
    recommend,
    tune_model
)

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write("Discover similar movies, search by genre, and get personalized recommendations.")

@st.cache_data
def get_data():
    return load_prepared_splits()

@st.cache_resource
def train_model():
    movies, train, validation, test = get_data()

    best_k, tuning_results = tune_model(train, validation, movies)

    final_train = pd.concat(
        [train, validation],
        ignore_index=True
    )

    model = UserBasedRecommender(k=best_k)
    model.fit(final_train)

    results = evaluate(model, test, movies)

    return (
        movies,
        train,
        validation,
        test,
        final_train,
        model,
        results,
        best_k,
        tuning_results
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
        tuning_results
    ) = train_model()

except Exception as error:
    st.error(f"Unable to load or train the recommendation model: {error}")
    st.stop()

st.success("Dataset loaded and recommendation model is ready.")

metric1, metric2, metric3 = st.columns(3)

metric1.metric("Total Movies", f"{len(movies):,}")
metric2.metric("Total Ratings", f"{len(train) + len(validation) + len(test):,}")
metric3.metric("Selected K Value", best_k)

tab1, tab2, tab3, tab4 = st.tabs([
    "Similar Movies",
    "Movie Search",
    "Personalized Recommendations",
    "Model Evaluation"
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
                    st.dataframe(
                        selected_movie[["title", "genres"]],
                        use_container_width=True,
                        hide_index=True
                    )

                st.subheader("10 Similar Movies")

                st.dataframe(
                    similar_results,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("Movie not found. Please try another title.")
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
            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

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
            st.dataframe(
                recommendations,
                use_container_width=True,
                hide_index=True
            )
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

st.divider()
st.caption("Machine Learning Project | Movie Recommendation System")
