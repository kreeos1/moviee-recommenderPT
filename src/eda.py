
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons

FOLDER = "ml-latest-small"

movies = pd.read_csv(f"{FOLDER}/movies.csv")
ratings = pd.read_csv(f"{FOLDER}/ratings.csv")

print("=" * 50)
print("MOVIE RECOMMENDER - DATA EXPLORATION")
print("=" * 50)

print("\n1. DATASET INFORMATION")

print("\nMovies dataset:")
print("Total movies:", len(movies))
print("Total columns:", len(movies.columns))

print("\nRatings dataset:")
print("Total ratings:", len(ratings))
print("Total users:", ratings["userId"].nunique())
print("Total rated movies:", ratings["movieId"].nunique())

print("\n2. MISSING VALUES")

print("\nMovies:")
print(movies.isnull().sum())

print("\nRatings:")
print(ratings.isnull().sum())

print("\n3. DUPLICATE RECORDS")

print("Duplicate movies:", movies.duplicated().sum())
print("Duplicate ratings:", ratings.duplicated().sum())

print("\n4. RATING DISTRIBUTION")

print(ratings["rating"].value_counts().sort_index())

print("\nAverage rating:", round(ratings["rating"].mean(), 2))
print("Lowest rating:", ratings["rating"].min())
print("Highest rating:", ratings["rating"].max())

print("\n5. MOVIE GENRE DISTRIBUTION")

genres = (
    movies["genres"]
    .str.split("|")
    .explode()
)

genres = genres[genres != "(no genres listed)"]

genre_counts = genres.value_counts()

print("\nTop 10 genres:")
print(genre_counts.head(10))

print("\n6. MOST RATED MOVIES")

movie_counts = ratings["movieId"].value_counts()

popular_movies = (
    movies.set_index("movieId")
    .join(movie_counts.rename("rating_count"))
    .sort_values("rating_count", ascending=False)
    .head(10)
)

print(
    popular_movies[["title", "rating_count"]].to_string()
)

print("\n7. INTERACTIVE DATA VISUALIZATION")

fig, ax = plt.subplots(figsize=(12, 7))

plt.subplots_adjust(left=0.08, right=0.72, top=0.90, bottom=0.12)

radio_ax = fig.add_axes([0.76, 0.35, 0.22, 0.32])

chart_options = RadioButtons(
    radio_ax,
    (
        "Rating Distribution",
        "Top 10 Movie Genres",
        "Ratings per Movie"
    ),
    active=0
)

radio_ax.set_title(
    "CHART OPTIONS",
    fontsize=12,
    fontweight="bold",
    pad=20
)

for label in chart_options.labels:
    label.set_fontsize(10)

def show_chart(option):

    ax.clear()

    if option == "Rating Distribution":

        ratings["rating"].hist(
            bins=10,
            edgecolor="black",
            ax=ax
        )

        ax.set_title("Distribution of Movie Ratings", fontsize=14)
        ax.set_xlabel("Rating")
        ax.set_ylabel("Number of Ratings")

    elif option == "Top 10 Movie Genres":

        genre_counts.head(10).sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_title("Top 10 Movie Genres", fontsize=14)
        ax.set_xlabel("Number of Movies")
        ax.set_ylabel("Genre")

    elif option == "Ratings per Movie":

        movie_counts.hist(
            bins=30,
            edgecolor="black",
            ax=ax
        )

        ax.set_title("Distribution of Ratings per Movie", fontsize=14)
        ax.set_xlabel("Number of Ratings")
        ax.set_ylabel("Number of Movies")

    ax.grid(axis="x", alpha=0.3)
    fig.canvas.draw_idle()


chart_options.on_clicked(show_chart)

show_chart("Rating Distribution")

print("\nDATA EXPLORATION COMPLETED!")
print("Select a chart using the options on the right.")

plt.show()
