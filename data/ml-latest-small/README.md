# Movie Recommendation System

## Project Overview

The Movie Recommendation System is a machine learning project that recommends movies based on movie genres and user rating behavior. It uses the MovieLens Small dataset from GroupLens.

## Features

- Content-Based Filtering using movie genres.
- Collaborative Filtering using user ratings.
- Similar movie recommendations.
- Movie searching and filtering by genre, year, and rating count.
- Personalized movie recommendations.
- Model evaluation using RMSE and MAE.
- Hyperparameter tuning to select the best number of similar users.
- Interactive web application using Streamlit.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## Dataset

The project uses the MovieLens Small dataset containing 9,742 movies and 100,836 ratings from 610 users.

## Installation

Install the required libraries:

```bash
py -m pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
py -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Run Automated Tests

```bash
py -m unittest discover -s tests -v
```

## Model Evaluation

The collaborative filtering model is evaluated using RMSE and MAE.

The final model achieved:

- Baseline RMSE: 1.055
- Model RMSE: 0.993
- Baseline MAE: 0.834
- Model MAE: 0.764

The results indicate that the model performs better than the global-average baseline on the test dataset.

## Project Structure

```text
moviee-recommenderPT/
├── data/
├── src/
├── models/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```