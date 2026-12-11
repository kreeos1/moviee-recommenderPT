# MOVIEMODE – Movie Recommendation System

## 1. Project Overview

**MOVIEMODE** is a machine learning application that helps users discover movies through content-based filtering and personalized recommendations.

The system uses the MovieLens Small dataset from GroupLens Research. It analyzes movie genres and user rating behavior to identify similar movies and recommend movies that users may enjoy.

The application is developed using Python and Streamlit, providing an interactive interface for searching movies, generating recommendations, evaluating model performance, and monitoring model and recommendation activity.

## 2. Project Objectives

- Develop a content-based filtering system to identify movies with similar genres.
- Implement user-based collaborative filtering to generate personalized movie recommendations.
- Process and analyze movie rating data.
- Evaluate model performance using RMSE and MAE.
- Tune model hyperparameters using validation data.
- Provide an interactive web application for demonstrating the recommendation system.
- Record recommendation activity for application monitoring.
- Implement basic offline data drift analysis to compare rating distributions.

## 3. Main Features

### Similar Movies
Find movies similar to a selected movie using genre information and cosine similarity.

### Movie Search
Search and filter movies based on:
- Genre
- Release year
- Minimum number of ratings

### Personalized Recommendations
Generate movie recommendations based on the selected user's previous ratings using user-based collaborative filtering.

### Model Evaluation
Evaluate the recommendation model through:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Baseline comparison
- Hyperparameter tuning results
- Prediction error analysis

### Data Drift Monitoring
Compare the rating distributions of the training and test datasets using the Population Stability Index (PSI).

The monitoring section displays:
- Drift status
- PSI score
- Training and test rating distributions
- Average training and test ratings
- Comparison record count

### Recommendation Activity Monitoring
Record recommendation activity, including timestamps, user IDs, requested recommendation counts, generated recommendation counts, and recommended movie titles.

## 4. Technologies Used

- **Python** – Main programming language
- **Pandas** – Data processing and manipulation
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine learning algorithms and evaluation metrics
- **Matplotlib** – Data visualization
- **Streamlit** – Interactive web application
- **Joblib** – Saving and loading the trained model
- **Git** – Version control

## 5. Dataset

The project uses the **MovieLens ml-latest-small dataset** provided by GroupLens Research.

Dataset source: https://grouplens.org/datasets/movielens/

| Description | Total |
|---|---:|
| Movies | 9,742 |
| Ratings | 100,836 |
| Users | 610 |

The dataset contains movie titles, genres, user IDs, movie IDs, and ratings.

## 6. Data Preprocessing and Exploration

The dataset undergoes preprocessing before model training.

The preprocessing steps include:

- Removing duplicate movie and rating records.
- Handling missing genre values.
- Extracting release years from movie titles.
- Keeping ratings within the valid MovieLens rating range.
- Computing movie statistics using training data.
- Separating the rating dataset into training, validation, and testing sets.

### Dataset Splitting

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 80% | 80,668 |
| Validation | 10% | 10,084 |
| Testing | 10% | 10,084 |
| **Total** | **100%** | **100,836** |

Exploratory Data Analysis (EDA) is also performed to examine rating distributions, movie genres, missing values, and dataset characteristics.

## 7. Machine Learning Algorithms

### Content-Based Filtering

The system uses movie genre information to find movies with similar characteristics.

CountVectorizer converts genre information into numerical feature vectors, while cosine similarity measures how similar the movie genre representations are.

### User-Based Collaborative Filtering

The system analyzes user rating patterns and identifies users with similar preferences.

Cosine similarity is used to measure similarities between users. The model then uses ratings from similar users to predict ratings for movies that the selected user has not rated.

### Hyperparameter Tuning

The model tests different values of K:

- K = 10
- K = 20
- K = 30
- K = 40
- K = 50

The best value is selected based on validation RMSE.

The selected configuration for the final model is **K = 50**.

## 8. Model Evaluation

The recommendation model is evaluated using a separate testing dataset.

A global-average rating baseline is used for comparison.

### Final Evaluation Results

| Evaluation Metric | Baseline | Recommendation Model |
|---|---:|---:|
| RMSE | 1.055 | 0.993 |
| MAE | 0.834 | 0.764 |

The recommendation model achieved lower RMSE and MAE values than the baseline.

This indicates that the trained model produced smaller rating prediction errors on the testing dataset compared with the baseline.

### Error Analysis

The system examines prediction errors to identify cases where the model produces less accurate predictions.

This helps assess model limitations and provides opportunities for future improvements.

## 9. Data Drift Monitoring

The system implements basic offline data drift monitoring using the Population Stability Index (PSI).

It compares the distribution of ratings in the training dataset against the distribution in the test dataset.

### PSI Interpretation

| PSI Value | Interpretation |
|---|---|
| Below 0.10 | Stable |
| 0.10 to below 0.20 | Moderate Drift |
| 0.20 or higher | Significant Drift |

These are heuristic interpretation thresholds.

### Monitoring Results

The current comparison produced the following results:

| Metric | Result |
|---|---:|
| Drift Status | Stable |
| PSI Score | 0.0016 |
| Training Ratings | 80,668 |
| Comparison Ratings | 10,084 |
| Training Average Rating | 3.503 |
| Test Average Rating | 3.476 |

The results indicate that the training and test rating distributions are similar.

**Note:** This is an offline demonstration using existing MovieLens datasets. It does not represent real-time production data drift detection.

## 10. Installation and Setup

### Requirements

Make sure Python is installed on your computer.

Install the required libraries:

```bash
py -m pip install -r requirements.txt
```

### Run the Application

Start the Streamlit application:

```bash
py -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 11. Run Automated Tests

To execute the project's unit tests, run:

```bash
py -m unittest discover -s tests -v
```

The current test suite covers:

- Movie filtering
- Model training
- Rating prediction
- Similar movie recommendations

The latest test execution completed successfully with **4 tests passed**.

## 12. Recommendation Activity Monitoring

The application records personalized recommendation activity in:

```text
data/prediction_logs.csv
```

The monitoring section displays:

- Total recommendation requests
- Number of unique users
- Total movies recommended
- Recommendation activity history

This provides basic monitoring of application usage and recommendation activity.

## 13. Project Structure

```text
moviee-recommenderPT/
│
├── data/
│   ├── ml-latest-small/
│   ├── cleaned_movies.csv
│   ├── cleaned_ratings.csv
│   ├── train_ratings.csv
│   ├── validation_ratings.csv
│   ├── test_ratings.csv
│   ├── experiment_results.csv
│   └── prediction_logs.csv
│
├── src/
│   ├── movie_recommender.py
│   ├── data_preprocessing.py
│   ├── drift_monitoring.py
│   └── eda.py
│
├── models/
│   ├── user_recommender.pkl
│   └── model_metadata.json
│
├── tests/
│   └── test_recommender.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 14. Limitations and Future Improvements

The current system uses the MovieLens Small dataset and relies on available user rating histories.

Potential improvements include:

- Adding more movie information, such as actors, directors, and descriptions.
- Improving recommendations for new users with limited rating history.
- Improving prediction accuracy through additional algorithms and feature engineering.
- Implementing real-time data collection and production model drift monitoring.
- Integrating verified movie poster images.
- Adding containerization for more consistent deployment.

## 15. Conclusion

MOVIEMODE demonstrates the application of machine learning techniques in recommending movies based on content similarities and user preferences.

Through content-based filtering, user-based collaborative filtering, model evaluation, data drift analysis, and an interactive Streamlit application, the project provides a working demonstration of a machine learning recommendation system.