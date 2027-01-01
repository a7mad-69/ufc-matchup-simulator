<div align="center">

# 🥊 UFC Matchup Simulator

### A machine-learning powered tool for exploring hypothetical UFC matchups.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-e11d48?style=for-the-badge&logo=streamlit&logoColor=white)](https://ufc-matchup-simulator.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CatBoost](https://img.shields.io/badge/Model-CatBoost-gold?style=for-the-badge)](https://catboost.ai/)

**Choose two fighters. Explore the matchup. See the model's estimated probabilities.**

[Launch App](https://ufc-matchup-simulator.streamlit.app/) · [Repository](https://github.com/a7mad-69/ufc-matchup-simulator)

</div>

---

## Overview

UFC Matchup Simulator is an interactive **Streamlit** application that estimates the probabilities of three possible outcomes for a hypothetical matchup between two UFC fighters:

- **Fighter 1 Win**
- **Fighter 2 Win**
- **Draw**

The application uses fighter statistics and a trained **CatBoost** machine-learning model to compare the selected fighters. It is designed for exploring hypothetical matchups, rather than replaying or predicting the result of a specific historical bout.

## Prediction Preview

The screenshot below shows an example hypothetical matchup and the model’s estimated probabilities for Fighter 1, Fighter 2, and a draw.

<div align="center">
  <img src="docs/Screenshot%202027-01-01%20094333.png" alt="UFC Matchup Simulator prediction screen showing Khabib Nurmagomedov vs Conor McGregor" width="900">
</div>

---

## Features

- **Fighter selection:** choose two fighters from the available fighter database.
- **Three-outcome probabilities:** view estimated win probabilities for both fighters and the probability of a draw.
- **Matchup comparison:** see statistical advantages that help explain the model's assessment.
- **Weight comparison modes:** compare fighters at their current divisions or at the same weight.
- **Cross-weight matchups:** explore matchups across different weights, with an explicit size adjustment applied when needed.
- **Custom fighter entries:** the application includes support for custom fighter profiles.

## How It Works

At a high level, the application follows this workflow:

1. Load the trained model and fighter-statistics artifacts.
2. Retrieve the selected fighters' profile and performance statistics.
3. Build pairwise features that describe the differences and stylistic interactions between the two fighters.
4. Generate probabilities for the three outcome classes.
5. Present the probabilities and selected statistical advantages in the Streamlit interface.

### Feature groups

The matchup features include information from several areas:

| Feature group | Examples |
|---|---|
| Physical attributes | Weight, reach, height, age |
| Experience and activity | Fight experience, layoff, form |
| Striking | Significant strikes, accuracy, defense, knockdowns |
| Grappling | Takedowns, takedown accuracy and defense, submissions, control |
| Advanced performance | Elo-style ratings, opponent strength, adjusted performance statistics |
| Style interactions | Striking, takedown and submission matchup indicators |

The implementation also accounts for fighter order when constructing a matchup, so reversing the two fighters swaps the corresponding win classes while leaving the draw class unchanged.

## Model & Evaluation

- **Model family:** CatBoost.
- **Prediction task:** three-class classification (Fighter 1 Win, Fighter 2 Win, Draw).
- **Reported test accuracy:** approximately **63%**, as recorded in the project notes.

Accuracy is only one evaluation measure and does not describe the reliability of every individual prediction. The output probabilities are estimates from the model, not guarantees or betting recommendations.

### Important modelling note: cross-weight matchups

For matchups at different weights, the application applies a manually specified size adjustment. This adjustment is domain-informed and is **not learned directly from the training data**. Interpret cross-weight probabilities with that limitation in mind.

## Tech Stack

| Technology | Role |
|---|---|
| Python | Core application and model integration |
| Streamlit | Interactive web interface |
| CatBoost | Machine-learning model |
| pandas & NumPy | Data handling and feature construction |
| scikit-learn | Machine-learning utilities and probability calibration dependencies |
| joblib | Loading saved model artifacts |
| Requests & Beautiful Soup | Supporting fighter information and image retrieval |

## Repository Structure

```text
ufc-matchup-simulator/
├── .streamlit/             # Streamlit configuration
├── artifacts/              # Trained model and fighter data artifacts
├── custom_fighters/        # Custom fighter assets
├── docs/                   # Project documentation and static assets
├── search_box/             # Search component assets
├── app.py                  # Streamlit application
├── ufc_core.py             # Shared feature construction and prediction logic
├── build_cache.py          # Fighter image-cache utility
├── fighter_images_cache.json
├── ufc_fights.csv          # Fight dataset
├── requirements.txt        # Python dependencies
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/a7mad-69/ufc-matchup-simulator.git
cd ufc-matchup-simulator
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal (usually `http://localhost:8501`).

## Data & Attribution

The project data is sourced from [UFCStats](http://ufcstats.com/) through the [`Greco1899/scrape_ufc_stats`](https://github.com/Greco1899/scrape_ufc_stats) project, as recorded in the repository's project notes. Fighter information and image availability may vary by source and cache coverage.

## Limitations & Disclaimer

- Model estimates depend on the quality, coverage and historical scope of the available fighter data.
- Probability estimates should not be interpreted as certainty.
- Cross-weight predictions include a manual size adjustment that is not learned from the training data.
- The project is an independent educational and analytical project. It is **not affiliated with, endorsed by, or associated with the UFC**.
- **Not betting advice.** Do not use the estimates as a basis for gambling decisions.

## Author

**Ahmed Mostafa**  
GitHub: [@a7mad-69](https://github.com/a7mad-69)

---

<div align="center">

If you find the project interesting, consider giving the repository a ⭐.

</div>
