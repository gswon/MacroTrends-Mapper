# 🌍 MacroTrends Mapper (Global Economies Clustering App)

A Streamlit web application that clusters global economies based on World Bank data using **K-Means** or **Gaussian Mixture Models (GMM)**. It features dynamic configuration options, global map visualization, centroid exploration, and an interactive historical time-series view.

## ✨ Features
- **Algorithm Selection:** Choose between K-Means and GMM (with configurable covariance types: full, tied, diag, spherical).
- **Target Year Selection:** Cluster data from a specific year (1990-2023, default: 2021).
- **Feature Selection:** Select from key World Bank indicators:
  - GDP per capita (current US$)
  - Life expectancy at birth, total (years)
  - Population, total
  - CO2 emissions (metric tons per capita)
  - Access to electricity (% of population)
  - Urban population (% of total population)
  - Primary completion rate, total (% of relevant age group)
  - Unemployment, total (% of total labor force)
- **Global Map:** View the clustering results interactively on a world map.
- **Centroid Explorer:** Compare normalized feature distributions across different clusters to interpret their meanings.
- **Time-Series Country Explorer:** Explore historical trends (1990-2023) for specific countries across your chosen features directly using the World Bank API.
- **Raw Data Viewer:** Inspect the preprocessed and raw clustering dataset in the app.

## 🚀 Setup Instructions

### Prerequisites
Make sure you have [uv](https://github.com/astral-sh/uv) installed (the fast Python package installer and resolver) or standard `pip`. Python 3.8+ is recommended.

### Installation & Execution
1. Clone or download this repository, then navigate to the project directory:
   ```bash
   git clone <repository-url>
   cd MacroTrends-Mapper
   ```

2. Setup virtual environment and install dependencies:
   ```bash
   # Using uv (Recommended for speed)
   uv venv
   source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`
   uv pip install streamlit pandas scikit-learn requests plotly

   # OR Using standard pip
   python -m venv .venv
   source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`
   pip install streamlit pandas scikit-learn requests plotly
   ```

3. Launch the Application:
   ```bash
   # If using uv
   uv run streamlit run app.py
   
   # If using standard pip
   streamlit run app.py
   ```

The application should automatically open in your default web browser. If it doesn't, you can manually navigate to: [http://localhost:8501](http://localhost:8501)

## 🛠 Built With
- **[Streamlit](https://streamlit.io/)** - Web framework
- **[Pandas](https://pandas.pydata.org/)** - Data manipulation
- **[Scikit-Learn](https://scikit-learn.org/)** - Machine learning (Clustering & Scaling)
- **[Plotly Express](https://plotly.com/python/plotly-express/)** - Interactive visualizations
- **[World Bank API](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api-documentation)** - Live global economic and development data
