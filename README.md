# 📈 AI Equity Portfolio Optimisation

An interactive, AI-powered research dashboard for analysing US and Indian equities, forecasting market behaviour, and comparing quantitative portfolio optimisation strategies.

<p align="center">
  <a href="https://ai-equity-portfolio-optimisation.streamlit.app/">
    <strong>🚀 Live Interactive Dashboard</strong>
  </a>
</p>

## 🌍 Project Overview

AI Equity Portfolio Optimisation combines international equity data, machine learning, time-series forecasting and quantitative finance to investigate portfolio construction and risk management.

The project analyses **8 equities across the United States and India**, using USD as the common base currency.

## ✨ Key Features

- **International Equity Analysis:** Combined US and Indian equity markets.
- **Portfolio Optimisation:** Compare multiple quantitative allocation strategies.
- **Risk Analytics:** Analyse volatility, drawdowns, VaR and CVaR.
- **Time-Series Forecasting:** Explore ARIMA, GARCH, LSTM and GRU models.
- **Supervised Learning:** Linear Regression, Random Forest, SVR and XGBoost.
- **Unsupervised Learning:** K-Means, Hierarchical Clustering, GMM and PCA.
- **Interactive Dashboard:** Explore allocations, forecasts, stock analysis and model comparisons.

## 🧠 Portfolio Optimisation Algorithms

| Algorithm | Objective |
|---|---|
| Minimum Variance | Minimise portfolio volatility |
| Maximum Sharpe | Optimise risk-adjusted returns |
| Hierarchical Risk Parity | Allocate using hierarchical correlations |
| Genetic Algorithm | Search for optimised allocations |
| Particle Swarm Optimisation | Search for optimised allocations |

Additional experiments investigate diversified GA and PSO strategies.

## 🤖 Machine Learning Models

**Time-Series Forecasting**
- ARIMA
- GARCH
- LSTM
- GRU

**Supervised Learning**
- Linear Regression
- Random Forest
- Support Vector Regression
- XGBoost

**Unsupervised Learning**
- K-Means Clustering
- Hierarchical Clustering
- Gaussian Mixture Models
- Principal Component Analysis

## 🛠️ Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- XGBoost
- Statsmodels
- SciPy
- Plotly
- Streamlit
- Jupyter Notebook
- Git and GitHub

## 🏗️ Project Structure

```text
AI-Equity-Portfolio-Optimisation/
│
├── dashboard/
│   ├── app.py
│   ├── pages/
│   ├── components/
│   └── assets/
│
├── datasets/
│   ├── macro_data/
│   ├── processed/
│   └── stock_prices/
│
├── models/
├── notebooks/
├── results/
├── src/
├── requirements.txt
└── .gitignore
```

## 🚀 Run Locally

Clone the repository:

```bash
git clone https://github.com/yagnadeep3132005-hash/AI-Equity-Portfolio-Optimisation.git
cd AI-Equity-Portfolio-Optimisation
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## 🌐 Live Demo

Explore the deployed dashboard:

https://ai-equity-portfolio-optimisation.streamlit.app/

## 🎯 Project Objective

The objective is to explore how machine learning, quantitative finance and portfolio optimisation techniques can be integrated into an interactive research platform for international equity analysis.

**Disclaimer:** This project is intended for educational and research purposes. It does not provide investment advice or guarantee future returns.

---

Developed as an AI/ML and quantitative finance project.
