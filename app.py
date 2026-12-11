import html
import time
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

from src.drift_monitoring import monitor_rating_drift
st.set_page_config(
    page_title="MOVIE MODE | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --black: #101010;
    --background: #090909;
    --surface: #171717;
    --surface-light: #222222;
    --white: #F5F5F5;
    --muted: #A0A0A0;
    --volt: #D7FF00;
    --border: #303030;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--white);
}

[data-testid="stAppViewContainer"] {
    background: var(--background);
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    display: none !important;
    height: 0 !important;
}

[data-testid="stSidebar"],
[data-testid="collapsedControl"] {
    display: none !important;
}

[data-testid="stAppViewContainer"] > .main {
    margin-top: 0 !important;
}

.block-container {
    max-width: 1450px;
    padding-top: 0.5rem !important;
    padding-bottom: 4rem;
}

.top-brand {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 39px;
    font-weight: 900;
    letter-spacing: -1.5px;
    line-height: 1;
    color: #F5F5F5;
    white-space: nowrap;
}

.top-brand span {
    color: #D7FF00;
}

.top-brand-caption {
    color: #777777;
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1.7px;
    margin-top: 7px;
    white-space: nowrap;
}

div[role="radiogroup"] {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    flex-wrap: nowrap;
    gap: 5px;
    background: transparent;
    border: none;
    padding: 0;
}

div[role="radiogroup"] label {
    background: #191919 !important;
    border: 1px solid #303030 !important;
    border-radius: 5px !important;
    padding: 9px 12px !important;
    margin: 0 !important;
    transition: all 0.2s ease;
    white-space: nowrap;
}

div[role="radiogroup"] label:hover {
    border-color: #D7FF00 !important;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #D7FF00 !important;
    border-color: #D7FF00 !important;
}

div[role="radiogroup"] label p {
    color: #EEEEEE !important;
    font-size: 10px !important;
    font-weight: 800 !important;
    white-space: nowrap;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: #101010 !important;
}

.page-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 17px;
    padding-bottom: 19px;
    margin-bottom: 24px;
    border-top: 1px solid #292929;
    border-bottom: 1px solid #292929;
}

.page-topline span {
    color: #858585;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.online-label {
    color: #D7FF00 !important;
}

.hero {
    position: relative;
    overflow: hidden;
    min-height: 330px;
    padding: 40px;
    margin-bottom: 30px;
    background:
        radial-gradient(circle at 85% 20%, #343c09 0%, transparent 30%),
        linear-gradient(120deg, #1d1d1d, #101010 65%);
    border: 1px solid #363636;
    border-radius: 12px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    right: 4%;
    top: 4%;
    border: 1px solid rgba(215,255,0,0.16);
    border-radius: 50%;
    box-shadow:
        0 0 0 35px rgba(215,255,0,0.025),
        0 0 0 70px rgba(215,255,0,0.025);
    pointer-events: none;
}

.hero-kicker {
    color: #D7FF00;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 20px;
}

.hero-title {
    position: relative;
    z-index: 1;
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 900;
    font-size: clamp(48px, 7vw, 83px);
    line-height: 0.88;
    letter-spacing: -2px;
    color: #F5F5F5;
}

.hero-title span {
    color: #D7FF00;
}

.hero-description {
    position: relative;
    z-index: 1;
    max-width: 560px;
    color: #B9B9B9;
    font-size: 13px;
    line-height: 1.9;
    margin-top: 23px;
}

.hero-footer {
    position: relative;
    z-index: 1;
    color: #777777;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-top: 32px;
}

.section-kicker {
    color: #D7FF00;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.5px;
    margin-bottom: 8px;
}

.section-title {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 38px;
    font-weight: 800;
    line-height: 1.05;
    color: #F5F5F5;
    margin-bottom: 8px;
}

.section-description {
    color: #999999;
    font-size: 12px;
    line-height: 1.8;
    margin-bottom: 24px;
}

.metric-card {
    background: #171717;
    border: 1px solid #303030;
    border-radius: 9px;
    padding: 20px;
    min-height: 112px;
    margin-bottom: 12px;
}

.metric-label {
    color: #999999;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.8px;
}

.metric-value {
    color: #F5F5F5;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 37px;
    font-weight: 800;
    margin-top: 8px;
    line-height: 1;
}

.metric-note {
    color: #888888;
    font-size: 10px;
    margin-top: 9px;
}

.feature-card {
    background: #171717;
    border: 1px solid #303030;
    border-radius: 9px;
    padding: 23px;
    min-height: 165px;
}

.feature-number {
    color: #D7FF00;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 31px;
    font-weight: 800;
}

.feature-title {
    color: #FFFFFF;
    font-size: 15px;
    font-weight: 800;
    margin-top: 10px;
}

.feature-description {
    color: #999999;
    font-size: 11px;
    line-height: 1.8;
    margin-top: 8px;
}

.movie-card {
    overflow: hidden;
    background: #171717;
    border: 1px solid #303030;
    border-radius: 9px;
    margin-bottom: 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.movie-card:hover {
    transform: translateY(-3px);
    border-color: #D7FF00;
}

.movie-art {
    min-height: 170px;
    padding: 17px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(140deg, #303527, #171717);
}

.art-1 {
    background: linear-gradient(140deg, #293337, #171717);
}

.art-2 {
    background: linear-gradient(140deg, #3a3026, #171717);
}

.art-3 {
    background: linear-gradient(140deg, #343044, #171717);
}

.art-4 {
    background: linear-gradient(140deg, #25392e, #171717);
}

.art-5 {
    background: linear-gradient(140deg, #3b2633, #171717);
}

.movie-art-top {
    color: #A5A5A5;
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 2px;
    display: flex;
    justify-content: space-between;
}

.movie-art-word {
    color: #D7FF00;
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 32px;
    font-weight: 900;
    text-transform: uppercase;
    line-height: 1;
    overflow-wrap: anywhere;
}

.movie-art-bottom {
    color: #969696;
    font-size: 8px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.movie-body {
    padding: 17px;
}

.movie-title {
    color: #F5F5F5;
    font-size: 15px;
    font-weight: 800;
    line-height: 1.45;
    min-height: 42px;
}

.movie-genres {
    color: #999999;
    font-size: 10px;
    line-height: 1.7;
    margin-top: 6px;
    min-height: 32px;
}

.movie-divider {
    border-top: 1px solid #303030;
    margin: 14px 0;
}

.movie-stat-label {
    color: #777777;
    font-size: 8px;
    letter-spacing: 1px;
    font-weight: 800;
}

.movie-stat-value {
    color: #EEEEEE;
    font-size: 12px;
    font-weight: 700;
    margin-top: 4px;
}

.movie-highlight {
    color: #D7FF00;
}

.page-footer {
    border-top: 1px solid #292929;
    margin-top: 45px;
    padding-top: 18px;
    color: #727272;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
    display: flex;
    justify-content: space-between;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #D7FF00 !important;
    color: #101010 !important;
    border: 1px solid #D7FF00 !important;
    border-radius: 5px !important;
    font-weight: 900 !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    min-height: 43px;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #C2E800 !important;
    border-color: #C2E800 !important;
    color: #101010 !important;
}

.stTextInput input,
.stNumberInput input {
    background: #191919 !important;
    color: #F5F5F5 !important;
    border-color: #393939 !important;
}

[data-baseweb="select"] > div {
    background: #191919 !important;
    border-color: #393939 !important;
    color: #F5F5F5 !important;
}

[data-testid="stSlider"] {
    padding-top: 10px;
}

[data-testid="stMetric"] {
    background: #171717;
    border: 1px solid #303030;
    border-radius: 8px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #A0A0A0 !important;
}

[data-testid="stMetricValue"] {
    color: #D7FF00 !important;
    font-weight: 800;
}

.stDataFrame {
    border: 1px solid #303030;
    border-radius: 8px;
}

[data-testid="stAlert"] {
    border-radius: 7px;
}

h1, h2, h3 {
    color: #F5F5F5;
}

.stMarkdown p,
.stMarkdown li,
label {
    color: #D0D0D0;
}

hr {
    border-color: #303030;
}

@media (max-width: 1000px) {
    div[role="radiogroup"] {
        flex-wrap: wrap;
        justify-content: flex-start;
    }
}

@media (max-width: 700px) {
    .hero {
        padding: 25px;
        min-height: 300px;
    }

    .hero-title {
        font-size: 54px;
    }

    .section-title {
        font-size: 31px;
    }

    .top-brand {
        font-size: 32px;
    }

    .page-topline {
        gap: 10px;
        align-items: flex-start;
        flex-direction: column;
    }
}

/* Compact, responsive MOVIEMODE layout */

.block-container {
    max-width: 1600px !important;
    padding: 0.35rem 1.5rem 2rem !important;
}

div[data-testid="stHorizontalBlock"]:has(.top-brand) {
    position: sticky;
    top: 0;
    z-index: 999;
    background: #090909;
    padding: 9px 0;
    border-bottom: 1px solid #292929;
    margin-bottom: 8px;
}

.top-brand {
    font-size: 32px;
}

.top-brand-caption {
    font-size: 7px;
    letter-spacing: 1.3px;
}

div[role="radiogroup"] {
    gap: 4px;
}

div[role="radiogroup"] label {
    padding: 7px 9px !important;
}

div[role="radiogroup"] label p {
    font-size: 9px !important;
}

.page-topline {
    padding-top: 8px;
    padding-bottom: 10px;
    margin-bottom: 16px;
}

.hero {
    min-height: 215px;
    padding: 25px 30px;
    margin-bottom: 20px;
}

.hero:after {
    width: 220px;
    height: 220px;
}

.hero-kicker {
    margin-bottom: 12px;
}

.hero-title {
    font-size: clamp(42px, 5.5vw, 68px);
}

.hero-description {
    margin-top: 13px;
    font-size: 12px;
    line-height: 1.6;
}

.hero-footer {
    margin-top: 17px;
}

.section-kicker {
    margin-bottom: 5px;
}

.section-title {
    font-size: 31px;
    margin-bottom: 5px;
}

.section-description {
    font-size: 11px;
    line-height: 1.6;
    margin-bottom: 15px;
}

.metric-card {
    min-height: 88px;
    padding: 14px;
    margin-bottom: 8px;
}

.metric-value {
    font-size: 30px;
    margin-top: 6px;
}

.metric-note {
    font-size: 9px;
    margin-top: 6px;
}

.feature-card {
    min-height: 120px;
    padding: 15px;
}

.feature-number {
    font-size: 25px;
}

.feature-title {
    font-size: 12px;
    margin-top: 6px;
}

.feature-description {
    font-size: 9px;
    line-height: 1.6;
    margin-top: 5px;
}

.movie-art {
    height: 142px;
    min-height: 142px;
    box-sizing: border-box;
    padding: 14px;
    position: relative;
    overflow: hidden;
    background: radial-gradient(circle at 78% 24%, rgba(215,255,0,.18), transparent 34%), linear-gradient(135deg,#303527,#171717);
}

.movie-art::after {
    content: "";
    position: absolute;
    width: 130px;
    height: 130px;
    right: -35px;
    bottom: -75px;
    border: 1px solid rgba(215,255,0,.25);
    border-radius: 50%;
    box-shadow: 0 0 0 18px rgba(215,255,0,.035);
}

.movie-art > * {
    position: relative;
    z-index: 1;
}

.movie-art.art-0 {
    background: radial-gradient(circle at 78% 24%, #56602c, transparent 38%), linear-gradient(135deg,#303527,#171717);
}

.movie-art.art-1 {
    background: radial-gradient(circle at 78% 24%, #40565b, transparent 38%), linear-gradient(135deg,#293337,#171717);
}

.movie-art.art-2 {
    background: radial-gradient(circle at 78% 24%, #624638, transparent 38%), linear-gradient(135deg,#3a3026,#171717);
}

.movie-art.art-3 {
    background: radial-gradient(circle at 78% 24%, #514365, transparent 38%), linear-gradient(135deg,#343044,#171717);
}

.movie-art.art-4 {
    background: radial-gradient(circle at 78% 24%, #385b43, transparent 38%), linear-gradient(135deg,#25392e,#171717);
}

.movie-art.art-5 {
    background: radial-gradient(circle at 78% 24%, #653849, transparent 38%), linear-gradient(135deg,#3b2633,#171717);
}

.movie-art-word {
    font-size: clamp(20px, 2vw, 28px);
    max-width: 90%;
    overflow-wrap: anywhere;
}

.movie-art-word {
    font-size: 24px;
}

.movie-art-top,
.movie-art-bottom {
    font-size: 7px;
}

.movie-body {
    padding: 12px;
}

.movie-title {
    font-size: 12px;
    min-height: 36px;
}

.movie-genres {
    font-size: 9px;
    min-height: 26px;
}

.movie-divider {
    margin: 9px 0;
}

.movie-stat-label {
    font-size: 7px;
}

.movie-stat-value {
    font-size: 10px;
}

.stButton > button,
.stFormSubmitButton > button {
    min-height: 38px;
}

.page-footer {
    margin-top: 22px;
    padding-top: 12px;
}

@media (max-width: 1050px) {
    div[data-testid="stHorizontalBlock"]:has(.top-brand) {
        position: relative;
    }

    div[role="radiogroup"] {
        justify-content: flex-start;
        flex-wrap: wrap;
    }
}

@media (max-width: 700px) {
    .block-container {
        padding-left: 0.8rem !important;
        padding-right: 0.8rem !important;
    }

    .hero {
        min-height: 195px;
        padding: 20px;
    }

    .hero-title {
        font-size: 45px;
    }

    .section-title {
        font-size: 27px;
    }
}


/* Final movie-card sizing adjustments */
.movie-card {
    width: 100%;
    min-width: 0;
    margin-bottom: 12px;
    box-sizing: border-box;
}

.movie-art {
    height: 112px;
    min-height: 112px;
    padding: 11px;
}

.movie-art-word {
    font-size: clamp(17px, 1.7vw, 23px);
    line-height: 1.05;
}

.movie-body {
    padding: 10px;
    min-width: 0;
}

.movie-title {
    font-size: 11px;
    line-height: 1.35;
    min-height: 30px;
    overflow-wrap: anywhere;
}

.movie-genres {
    font-size: 8px;
    line-height: 1.45;
    min-height: 23px;
    overflow-wrap: anywhere;
}

.movie-divider {
    margin: 7px 0;
}

.movie-stat-label {
    font-size: 6px;
    letter-spacing: .6px;
    overflow-wrap: anywhere;
}

.movie-stat-value {
    font-size: 9px;
    overflow-wrap: anywhere;
}

@media (max-width: 900px) {
    .movie-art {
        height: 100px;
        min-height: 100px;
    }
}

@media (max-width: 600px) {
    .movie-art {
        height: 92px;
        min-height: 92px;
    }
    .movie-body {
        padding: 9px;
    }
}


/* MOVIEMODE READABILITY OVERRIDES */

html, body, [class*="css"] {
    font-size: 15px;
}

.top-brand {
    font-size: 39px;
}

.top-brand-caption {
    font-size: 9px;
}

div[role="radiogroup"] label p {
    font-size: 12px !important;
}

.page-topline span {
    font-size: 11px;
}

.hero-kicker {
    font-size: 12px;
}

.hero-title {
    font-size: clamp(52px, 6vw, 76px);
}

.hero-description {
    font-size: 15px;
    line-height: 1.7;
}

.hero-footer {
    font-size: 10px;
}

.section-kicker {
    font-size: 11px;
}

.section-title {
    font-size: 36px;
}

.section-description {
    font-size: 14px;
    line-height: 1.7;
}

.metric-label {
    font-size: 11px;
}

.metric-value {
    font-size: 36px;
}

.metric-note {
    font-size: 12px;
}

.feature-number {
    font-size: 29px;
}

.feature-title {
    font-size: 15px;
}

.feature-description {
    font-size: 12px;
    line-height: 1.7;
}

.movie-art-word {
    font-size: 28px;
}

.movie-art-top,
.movie-art-bottom {
    font-size: 9px;
}

.movie-title {
    font-size: 15px;
}

.movie-genres {
    font-size: 11px;
    line-height: 1.6;
}

.movie-stat-label {
    font-size: 9px;
}

.movie-stat-value {
    font-size: 13px;
}

.stButton > button,
.stFormSubmitButton > button {
    font-size: 13px !important;
}

.stTextInput input,
.stNumberInput input {
    font-size: 14px !important;
}

[data-baseweb="select"] {
    font-size: 14px !important;
}

[data-testid="stDataFrame"] {
    font-size: 13px;
}

.stMarkdown p,
.stMarkdown li {
    font-size: 14px;
    line-height: 1.7;
}

.metric-card {
    padding: 17px;
}

@media (max-width: 700px) {
    .hero-title {
        font-size: 48px;
    }

    .section-title {
        font-size: 30px;
    }

    .top-brand {
        font-size: 34px;
    }
}


/* MOVIEMODE BRAND AND READABILITY FINAL */

.top-brand {
    display: block;
    width: 100%;
    margin: 0 !important;
    padding: 0 !important;
    text-align: left !important;
    font-size: 42px !important;
    line-height: 0.95 !important;
    letter-spacing: -1.8px;
}

.top-brand-caption {
    display: block;
    width: 100%;
    margin: 6px 0 0 0 !important;
    padding: 0 !important;
    text-align: left !important;
    font-size: 10.5px !important;
    line-height: 1.4 !important;
    letter-spacing: 1.2px !important;
    white-space: nowrap;
}

div[role="radiogroup"] label p {
    font-size: 12px !important;
    font-weight: 800 !important;
}

.page-topline span {
    font-size: 11px !important;
}

.hero-kicker {
    font-size: 12px !important;
}

.hero-description {
    font-size: 15px !important;
    line-height: 1.75 !important;
}

.hero-footer {
    font-size: 10px !important;
}

.section-kicker {
    font-size: 12px !important;
}

.section-title {
    font-size: 38px !important;
    line-height: 1.1 !important;
}

.section-description {
    font-size: 14.5px !important;
    line-height: 1.7 !important;
}

.metric-label {
    font-size: 12px !important;
}

.metric-value {
    font-size: 40px !important;
}

.metric-note {
    font-size: 12.5px !important;
    line-height: 1.5 !important;
}

.feature-number {
    font-size: 30px !important;
}

.feature-title {
    font-size: 16px !important;
}

.feature-description {
    font-size: 13px !important;
    line-height: 1.7 !important;
}

.movie-art-top,
.movie-art-bottom {
    font-size: 9px !important;
}

.movie-art-word {
    font-size: 30px !important;
}

.movie-title {
    font-size: 17px !important;
    font-weight: 800 !important;
    line-height: 1.4 !important;
    min-height: 48px;
}

.movie-genres {
    font-size: 13px !important;
    line-height: 1.6 !important;
    min-height: 38px;
}

.movie-stat-label {
    font-size: 10px !important;
    line-height: 1.4 !important;
}

.movie-stat-value {
    font-size: 15px !important;
    line-height: 1.4 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    font-size: 13px !important;
}

.stTextInput input,
.stNumberInput input {
    font-size: 15px !important;
}

[data-baseweb="select"] {
    font-size: 15px !important;
}

[data-testid="stWidgetLabel"] p {
    font-size: 13px !important;
}

[data-testid="stMetricLabel"] {
    font-size: 12px !important;
}

[data-testid="stDataFrame"] {
    font-size: 14px !important;
}

.stMarkdown p,
.stMarkdown li {
    font-size: 14px;
    line-height: 1.7;
}

@media (max-width: 700px) {
    .top-brand {
        font-size: 35px !important;
    }

    .top-brand-caption {
        font-size: 9px !important;
    }

    .section-title {
        font-size: 30px !important;
    }

    .movie-title {
        font-size: 16px !important;
    }
}


/* MOVIEMODE HEADER ALIGNMENT FIX */

div[data-testid="stHorizontalBlock"]:has(.top-brand) {
    display: flex !important;
    align-items: center !important;
    gap: 20px !important;
    padding: 8px 0 14px !important;
    margin: 0 0 10px !important;
    border-bottom: 1px solid #303030 !important;
}

div[data-testid="stHorizontalBlock"]:has(.top-brand) > div[data-testid="column"] {
    display: flex;
    flex-direction: column;
    justify-content: center !important;
}

.top-brand {
    display: block !important;
    text-align: left !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
}

.top-brand-caption {
    display: block !important;
    width: 100% !important;
    text-align: left !important;
    margin: 5px 0 0 !important;
    padding: 0 !important;
    line-height: 1.3 !important;
}

div[data-testid="stHorizontalBlock"]:has(.top-brand) div[role="radiogroup"] {
    align-items: center !important;
    justify-content: flex-end !important;
    margin: 0 !important;
    padding: 0 !important;
}

.page-topline {
    border-top: none !important;
    border-bottom: 1px solid #292929 !important;
    margin-top: 0 !important;
    padding-top: 5px !important;
}

</style>
""", unsafe_allow_html=True)


def section_header(kicker, title, description):
    st.markdown(
        f"""
        <div class="section-kicker">{html.escape(kicker.upper())}</div>
        <div class="section-title">{html.escape(title)}</div>
        <div class="section-description">{html.escape(description)}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label).upper())}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def feature_card(number, title, description):
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-number">{html.escape(number)}</div>
            <div class="feature-title">{html.escape(title)}</div>
            <div class="feature-description">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def display_movie_cards(data):
    if data is None or data.empty:
        st.info("No movies to display.")
        return

    for start in range(0, len(data), 4):
        columns = st.columns(4, gap="small")

        for index, (column, (_, movie)) in enumerate(
            zip(columns, data.iloc[start:start + 4].iterrows())
        ):
            with column:
                title = html.escape(str(movie.get("title", "Unknown Movie")))
                genres = str(movie.get("genres", "Unknown"))
                safe_genres = html.escape(genres)

                genre_list = [
                    item.strip()
                    for item in genres.split("|")
                    if item.strip()
                ]

                main_genre = (
                    genre_list[0].upper()
                    if genre_list else "CINEMA"
                )

                year = movie.get("year")
                average_rating = movie.get("average_rating")
                rating_count = movie.get("rating_count")
                predicted_rating = movie.get("predicted_rating")
                similarity = movie.get("similarity")

                art_style = (start + index) % 6

                stats = []

                if pd.notna(year):
                    stats.append(
                        f"""
                        <div>
                            <div class="movie-stat-label">RELEASE YEAR</div>
                            <div class="movie-stat-value">{int(year)}</div>
                        </div>
                        """
                    )

                if pd.notna(average_rating) and float(average_rating) > 0:
                    stats.append(
                        f"""
                        <div>
                            <div class="movie-stat-label">AVG. RATING</div>
                            <div class="movie-stat-value movie-highlight">
                                {float(average_rating):.2f} / 5
                            </div>
                        </div>
                        """
                    )

                if pd.notna(rating_count):
                    stats.append(
                        f"""
                        <div>
                            <div class="movie-stat-label">USER RATINGS</div>
                            <div class="movie-stat-value">
                                {int(rating_count):,}
                            </div>
                        </div>
                        """
                    )

                if pd.notna(predicted_rating):
                    stats.append(
                        f"""
                        <div>
                            <div class="movie-stat-label">PREDICTED RATING</div>
                            <div class="movie-stat-value movie-highlight">
                                {float(predicted_rating):.2f} / 5
                            </div>
                        </div>
                        """
                    )

                if pd.notna(similarity):
                    stats.append(
                        f"""
                        <div>
                            <div class="movie-stat-label">GENRE SIMILARITY</div>
                            <div class="movie-stat-value movie-highlight">
                                {float(similarity):.2f}
                            </div>
                        </div>
                        """
                    )

                stats_html = "".join(stats)

                card = f"""
                <div class="movie-card">
                    <div class="movie-art art-{art_style}">
                        <div class="movie-art-top">
                            <span>MOVIE MODE / DISCOVERY</span>
                            <span>{start + index + 1:02d}</span>
                        </div>
                        <div class="movie-art-word">
                            {html.escape(main_genre)}
                        </div>
                        <div class="movie-art-bottom">
                            GENRE PROFILE / MOVIELENS
                        </div>
                    </div>
                    <div class="movie-body">
                        <div class="movie-title">{title}</div>
                        <div class="movie-genres">{safe_genres}</div>
                        <div class="movie-divider"></div>
                        <div style="
                            display:grid;
                            grid-template-columns:repeat(2,minmax(0,1fr));
                            gap:13px;
                        ">
                            {stats_html}
                        </div>
                    </div>
                </div>
                """

                card = "\n".join(line.strip() for line in card.splitlines())
                st.markdown(card, unsafe_allow_html=True)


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


brand_column, navigation_column = st.columns(
    [1.15, 4.85],
    vertical_alignment="center"
)

with brand_column:
    st.markdown(
        """
        <div class="top-brand">MOVIE<span>MODE</span></div>
        <div class="top-brand-caption">YOUR PERSONAL CINEMA GUIDE</div>
        """,
        unsafe_allow_html=True
    )

with navigation_column:
    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Home",
            "Movies",
            "For You",
            "Model Lab",
            "Activity"
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation"
    )


st.markdown(
    """
    <div class="page-topline">
        <span>MOVIE DISCOVERY / MACHINE LEARNING</span>
        <span class="online-label">● RECOMMENDATION ENGINE READY</span>
    </div>
    """,
    unsafe_allow_html=True
)


if page == "Home":

    total_ratings = len(train) + len(validation) + len(test)
    total_users = final_train["userId"].nunique()

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">YOUR NEXT MOVIE STARTS HERE</div>
            <div class="hero-title">
                LESS SCROLLING.<br>
                <span>BETTER PICKS.</span>
            </div>
            <div class="hero-description">
                Discover movies that match your interests.
                Explore genre similarities and personalized
                recommendations powered by machine learning.
            </div>
            <div class="hero-footer">
                CONTENT-BASED FILTERING &nbsp; / &nbsp;
                COLLABORATIVE FILTERING &nbsp; / &nbsp;
                MOVIELENS DATA
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_header(
        "SYSTEM OVERVIEW",
        "THE NUMBERS BEHIND THE CINEMA",
        "An overview of the dataset and recommendation engine."
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        metric_card(
            "Total Movies",
            f"{len(movies):,}",
            "Available in MovieLens"
        )

    with metric2:
        metric_card(
            "Total Ratings",
            f"{total_ratings:,}",
            "Processed user ratings"
        )

    with metric3:
        metric_card(
            "Total Users",
            f"{total_users:,}",
            "Unique training users"
        )

    with metric4:
        metric_card(
            "Selected K",
            best_k,
            "Best validation configuration"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "EXPLORE THE PLATFORM",
        "YOUR CINEMA WORKSPACE",
        "Choose a feature from the navigation above to start exploring."
    )

    feature_columns = st.columns(4, gap="medium")

    with feature_columns[0]:
        feature_card(
            "01",
            "DISCOVER MOVIES",
            "Find similar movies or browse by genre, year, and rating count."
        )

    with feature_columns[1]:
        feature_card(
            "02",
            "PERSONALIZED PICKS",
            "Get recommendations based on user rating history."
        )

    with feature_columns[2]:
        feature_card(
            "03",
            "MODEL PERFORMANCE",
            "Compare baseline and model prediction performance."
        )

    with feature_columns[3]:
        feature_card(
            "04",
            "ACTIVITY MONITORING",
            "Review recommendation requests and generated movies."
        )


elif page == "Movies":

    section_header(
        "MOVIE COLLECTION",
        "DISCOVER YOUR NEXT FAVORITE",
        "Explore similar movies or search through the MovieLens catalog."
    )

    discovery_mode = st.radio(
        "DISCOVERY MODE",
        [
            "Similar Movies",
            "Browse Movies"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if discovery_mode == "Similar Movies":

        section_header(
            "CONTENT-BASED FILTERING",
            "FIND MOVIES LIKE YOUR FAVORITES",
            "Enter a movie title. The system compares its genre representation with other movies."
        )

        with st.form("similar_movie_form"):
            movie_title = st.text_input(
                "MOVIE TITLE",
                placeholder="Example: Toy Story"
            )

            submitted = st.form_submit_button(
                "FIND SIMILAR MOVIES",
                use_container_width=True
            )

        if submitted:

            if movie_title.strip():

                try:
                    matched_title, similar_results = similar_movies(
                        movies,
                        movie_title,
                        n=10
                    )

                    if (
                        matched_title
                        and similar_results is not None
                        and not similar_results.empty
                    ):

                        selected_movie = movies[
                            movies["title"] == matched_title
                        ]

                        section_header(
                            "YOUR SELECTED MOVIE",
                            matched_title,
                            "This is the movie used as the reference for similarity."
                        )

                        display_movie_cards(selected_movie)

                        section_header(
                            "RECOMMENDATION RESULTS",
                            "10 SIMILAR MOVIES",
                            "Ranked using cosine similarity of movie genre information."
                        )

                        display_movie_cards(similar_results)

                    else:
                        st.warning("No similar movies were found.")

                except SystemExit as error:
                    st.warning(str(error))

            else:
                st.warning("Please enter a movie title.")

    else:

        section_header(
            "MOVIE CATALOG",
            "BROWSE AND FILTER",
            "Narrow your search by genre, release year, and rating count."
        )

        genres = sorted({
            genre
            for genre_list in movies["genres"].dropna()
            for genre in genre_list.split("|")
            if genre != "(no genres listed)"
        })

        with st.form("movie_search_form"):

            col1, col2 = st.columns(2)

            with col1:
                selected_genre = st.selectbox(
                    "GENRE",
                    ["All Genres"] + genres
                )

            with col2:
                year_range = st.slider(
                    "RELEASE YEAR",
                    min_value=1900,
                    max_value=2026,
                    value=(2000, 2020)
                )

            min_ratings = st.number_input(
                "MINIMUM NUMBER OF RATINGS",
                min_value=0,
                max_value=1000,
                value=20
            )

            search_submitted = st.form_submit_button(
                "APPLY MOVIE FILTERS",
                use_container_width=True
            )

        if search_submitted:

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
                n=12,
                min_ratings=int(min_ratings)
            )

            if filtered is not None and not filtered.empty:

                section_header(
                    "SEARCH RESULTS",
                    f"{len(filtered)} MOVIES FOUND",
                    "Movies matching the selected search conditions."
                )

                display_movie_cards(filtered)

            else:
                st.warning("No movies matched your selected filters.")


elif page == "For You":

    section_header(
        "PERSONALIZED DISCOVERY",
        "MADE FOR YOUR TASTE",
        "Recommendations are generated from similar users' rating behavior."
    )

    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-number">YOUR PROFILE. YOUR PICKS.</div>
            <div class="feature-title">
                Personalized Movie Recommendations
            </div>
            <div class="feature-description">
                Select a MovieLens user ID. The collaborative filtering
                model will predict ratings for eligible movies the user
                has not previously rated.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    user_ids = sorted(final_train["userId"].unique().tolist())

    with st.form("personalized_recommendation_form"):

        col1, col2 = st.columns(2)

        with col1:
            selected_user = st.selectbox(
                "SELECT USER ID",
                user_ids
            )

        with col2:
            recommendation_count = st.slider(
                "NUMBER OF RECOMMENDATIONS",
                min_value=5,
                max_value=20,
                value=10
            )

        generate_submitted = st.form_submit_button(
            "GENERATE MY RECOMMENDATIONS",
            use_container_width=True
        )

    if generate_submitted:

        try:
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

                st.success(
                    f"{len(recommendations)} recommendations generated and activity recorded."
                )

                section_header(
                    "YOUR RESULTS",
                    "PICKS SELECTED FOR YOU",
                    f"Recommendations generated for MovieLens User {selected_user}."
                )

                display_movie_cards(recommendations)

            else:
                st.warning("No recommendations are available for this user.")

        except SystemExit as error:
            st.warning(str(error))


elif page == "Model Lab":

    section_header(
        "MACHINE LEARNING ANALYTICS",
        "MEASURE THE PERFORMANCE",
        "Review the model's rating prediction performance, tuning results, and errors."
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        metric_card(
            "Baseline RMSE",
            f"{results['baseline_rmse']:.3f}",
            "Global-average rating benchmark"
        )

        metric_card(
            "Baseline MAE",
            f"{results['baseline_mae']:.3f}",
            "Average baseline prediction error"
        )

    with col2:
        metric_card(
            "Model RMSE",
            f"{results['rmse']:.3f}",
            "Lower is better"
        )

        metric_card(
            "Model MAE",
            f"{results['mae']:.3f}",
            "Lower is better"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "MODEL OPTIMIZATION",
        "HYPERPARAMETER TUNING",
        "The model tests different K values using the validation dataset."
    )

    tuning_display = tuning_results.copy()
    tuning_display["selected"] = tuning_display["k"] == best_k

    st.dataframe(
        tuning_display,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "PERFORMANCE COMPARISON",
        "BASELINE VS. OUR MODEL",
        "The model is compared with a global-average rating prediction."
    )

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

    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "PREDICTION QUALITY",
        "ERROR ANALYSIS",
        "Analysis of the difference between actual ratings and predicted ratings."
    )

    error_col1, error_col2, error_col3 = st.columns(3)

    with error_col1:
        metric_card(
            "Average Absolute Error",
            f"{errors.mean():.3f}",
            "Average prediction difference"
        )

    with error_col2:
        metric_card(
            "Within 0.5",
            f"{(errors <= 0.5).mean() * 100:.2f}%",
            "Predictions with small errors"
        )

    with error_col3:
        metric_card(
            "Above 1.0 Error",
            f"{(errors > 1.0).mean() * 100:.2f}%",
            "Predictions with larger errors"
        )

    section_header(
        "ERROR INSPECTION",
        "10 MOST INACCURATE PREDICTIONS",
        "These examples have the largest absolute differences between actual and predicted ratings."
    )

    st.dataframe(
        results["error_examples"],
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "RMSE and MAE evaluate rating prediction accuracy. "
        "Lower values indicate smaller prediction errors."
    )


    st.markdown("<br>", unsafe_allow_html=True)

    section_header(
        "MODEL MONITORING",
        "DATA DRIFT MONITORING",
        "Compare the original training rating distribution with a separate test dataset."
    )

    try:
        drift = monitor_rating_drift()

        drift_col1, drift_col2, drift_col3 = st.columns(3)

        with drift_col1:
            metric_card("DRIFT STATUS", drift["status"].upper(), "Rating distribution comparison")

        with drift_col2:
            metric_card("PSI SCORE", f"{drift['psi']:.4f}", "Lower values indicate greater stability")

        with drift_col3:
            metric_card("COMPARISON RECORDS", f"{drift['current_count']:,}", "Test dataset ratings")

        st.markdown("<br>", unsafe_allow_html=True)

        section_header(
            "DISTRIBUTION ANALYSIS",
            "TRAINING VS. TEST RATINGS",
            "Compare the frequency of ratings in both datasets."
        )

        distribution = drift["distribution"].copy()
        distribution["Training %"] = distribution["Training"] / drift["reference_count"] * 100
        distribution["Test %"] = distribution["Comparison"] / drift["current_count"] * 100

        chart_data = distribution[["Rating", "Training %", "Test %"]].set_index("Rating")
        st.bar_chart(chart_data)

        st.dataframe(
            distribution[["Rating", "Training", "Comparison", "Training %", "Test %"]],
            use_container_width=True,
            hide_index=True
        )

        drift_col4, drift_col5 = st.columns(2)

        with drift_col4:
            metric_card("TRAINING AVG. RATING", f"{drift['reference_mean']:.3f}", "Original training dataset")

        with drift_col5:
            metric_card("TEST AVG. RATING", f"{drift['current_mean']:.3f}", "Comparison dataset")

        if drift["status"] == "Stable":
            st.success("The rating distribution is stable. No significant distribution shift was detected.")
        elif drift["status"] == "Moderate Drift":
            st.warning("Moderate rating distribution drift detected. Further investigation is recommended.")
        else:
            st.error("Significant rating distribution drift detected. Review the dataset before relying on the model.")

        st.caption("PSI: below 0.10 = Stable; 0.10 to below 0.20 = Moderate Drift; 0.20 or higher = Significant Drift.")
        st.caption("This is offline drift analysis using existing MovieLens training and test datasets, not real-time monitoring.")

    except Exception as e:
        st.error(f"Unable to perform drift monitoring: {e}")
elif page == "Activity":

    section_header(
        "RECOMMENDATION ANALYTICS",
        "ACTIVITY MONITORING",
        "Review the history of personalized recommendation requests."
    )

    logs = load_prediction_logs()

    if not logs.empty:

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            metric_card(
                "Total Requests",
                f"{len(logs):,}",
                "Recorded recommendation requests"
            )

        with metric2:
            metric_card(
                "Unique Users",
                f"{logs['user_id'].nunique():,}",
                "Users with recorded activity"
            )

        with metric3:
            metric_card(
                "Movies Recommended",
                f"{int(logs['generated_count'].sum()):,}",
                "Total generated recommendations"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        section_header(
            "ACTIVITY HISTORY",
            "RECENT RECOMMENDATIONS",
            "A record of recommendation requests made through the application."
        )

        display_logs = logs.sort_values(
            "timestamp",
            ascending=False
        )

        st.dataframe(
            display_logs,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No recommendation activity has been recorded yet. "
            "Generate personalized recommendations to create activity records."
        )


st.markdown(
    """
    <div class="page-footer">
        <span>MOVIE MODE / MACHINE LEARNING PROJECT</span>
        <span>POWERED BY MOVIELENS DATA</span>
    </div>
    """,
    unsafe_allow_html=True
)
