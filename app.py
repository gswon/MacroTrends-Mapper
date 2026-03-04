import streamlit as st
import pandas as pd
import requests
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Constants and definitions
API_BASE_URL = "https://api.worldbank.org/v2/country/all/indicator"
COUNTRY_API_URL = "https://api.worldbank.org/v2/country"

# Common indicators to choose from
INDICATORS = {
    "GDP per capita (current US$)": "NY.GDP.PCAP.CD",
    "Life expectancy at birth, total (years)": "SP.DYN.LE00.IN",
    "Population, total": "SP.POP.TOTL",
    "CO2 emissions (metric tons per capita)": "EN.ATM.CO2E.PC",
    "Access to electricity (% of population)": "EG.ELC.ACCS.ZS",
    "Urban population (% of total population)": "SP.URB.TOTL.IN.ZS",
    "Primary completion rate, total (% of relevant age group)": "SE.PRM.CMPT.ZS",
    "Unemployment, total (% of total labor force)": "SL.UEM.TOTL.ZS"
}

@st.cache_data(show_spinner="Fetching clustering data...")
def fetch_indicator_data(indicator_code, year):
    """Fetch the value for an indicator for all countries for a specific year."""
    url = f"{API_BASE_URL}/{indicator_code}?format=json&per_page=10000&date={year}"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        st.warning(f"Failed to fetch data for {indicator_code}: {e}")
        return pd.DataFrame()
    
    if len(data) < 2 or not data[1]:
        return pd.DataFrame()
    
    records = []
    for item in data[1]:
        # Filter out aggregates (World, Regions, etc.)
        if item.get("country") and item.get("value") is not None:
            records.append({
                "Country Code": item["countryiso3code"],
                "Country Name": item["country"]["value"],
                indicator_code: item["value"]
            })
    
    return pd.DataFrame(records)

@st.cache_data(show_spinner="Fetching time-series data...")
def fetch_time_series_data(indicator_code, country_code, start_year, end_year):
    """Fetch time series data for a specific indicator and country."""
    url = f"{COUNTRY_API_URL}/{country_code}/indicator/{indicator_code}?format=json&per_page=1000&date={start_year}:{end_year}"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception:
        return pd.DataFrame()
    
    if len(data) < 2 or not data[1]:
        return pd.DataFrame()
        
    records = []
    for item in data[1]:
        if item.get("value") is not None:
            records.append({
                "Year": int(item["date"]),
                indicator_code: item["value"]
            })
    return pd.DataFrame(records).sort_values("Year")

@st.cache_data(show_spinner="Preparing dataset...")
def prepare_dataset(selected_indicator_codes, year):
    """Combine multiple indicators into a single dataframe."""
    if not selected_indicator_codes:
        return pd.DataFrame()
        
    dfs = []
    for code in selected_indicator_codes:
        df = fetch_indicator_data(code, year)
        if not df.empty and code in df.columns:
            # Drop empty Country Code which are usually large regions/aggregates
            df = df[df["Country Code"] != ""]
            dfs.append(df)
            
    if not dfs:
        return pd.DataFrame()
        
    # Merge all dataframes on Country Code and Country Name
    result_df = dfs[0]
    for df in dfs[1:]:
        result_df = pd.merge(result_df, df, on=["Country Code", "Country Name"], how="outer")
        
    return result_df

# Page config
st.set_page_config(page_title="World Bank Economy Clusters", layout="wide", page_icon="🌍")

st.title("🌍 Global Economies Clustering")
st.markdown("Cluster global economies based on data from the **World Bank** using `K-Means` or `GMM`.")

# Sidebar - Configuration
st.sidebar.header("Configuration Options")

st.sidebar.subheader("1. Select Target Year")
# Most recent years often have less complete data, so we default to 2021
selected_year = st.sidebar.slider("Year:", min_value=1990, max_value=2023, value=2021)

st.sidebar.subheader("2. Select Features")
selected_feature_names = st.sidebar.multiselect(
    "Choose indicators for clustering:",
    options=list(INDICATORS.keys()),
    default=["GDP per capita (current US$)", "Life expectancy at birth, total (years)"]
)
selected_feature_codes = [INDICATORS[name] for name in selected_feature_names]

st.sidebar.subheader("3. Clustering Algorithm")
algorithm = st.sidebar.selectbox("Choose algorithm:", ["K-Means", "GMM"])

if algorithm == "GMM":
    covariance_type = st.sidebar.selectbox(
        "GMM Covariance Type:",
        ["full", "tied", "diag", "spherical"],
        help="full: each component has its own general covariance matrix.\ntied: all components share the same general covariance matrix.\ndiag: each component has its own diagonal covariance matrix.\nspherical: each component has its own single variance."
    )

st.sidebar.subheader("4. Cluster Settings")
n_clusters = st.sidebar.slider("Number of clusters (k):", min_value=2, max_value=10, value=4)

if not selected_feature_names:
    st.warning("Please select at least one feature from the sidebar to begin.")
    st.stop()

# Data Fetching & Preprocessing
df = prepare_dataset(selected_feature_codes, selected_year)

if df.empty:
    st.error(f"Could not fetch enough data for the selected indicators in {selected_year}. Please try a different year.")
    st.stop()

# Filter out features that completely failed to fetch
available_feature_codes = [code for code in selected_feature_codes if code in df.columns]
available_feature_names = [name for name, code in zip(selected_feature_names, selected_feature_codes) if code in available_feature_codes]

if not available_feature_codes:
    st.error(f"No data is available for the selected indicators in {selected_year}. Please select different indicators or try a different year.")
    st.stop()

if len(available_feature_codes) < len(selected_feature_codes):
    missing_names = set(selected_feature_names) - set(available_feature_names)
    st.warning(f"Data for **{', '.join(missing_names)}** was not available for the year {selected_year} and was excluded from the clustering.")

# Use only available features for the rest of the application
selected_feature_codes = available_feature_codes
selected_feature_names = available_feature_names

# Preprocessing: Fill NaNs and Scale
# Drop rows where all selected features are NaN
df = df.dropna(subset=selected_feature_codes, how='all').reset_index(drop=True)

# For remaining NaNs, impute with mean. 
# If a column is entirely NaN, it will still be NaN.
valid_features = []
valid_names = []
for col, name in zip(selected_feature_codes, selected_feature_names):
    if df[col].isna().all():
        st.warning(f"Feature '{name}' has entirely missing data for the remaining countries and was excluded.")
    else:
        df[col] = df[col].fillna(df[col].mean())
        valid_features.append(col)
        valid_names.append(name)

selected_feature_codes = valid_features
selected_feature_names = valid_names

if not selected_feature_codes:
    st.error("No valid features remaining after cleaning missing data. Please select different features or year.")
    st.stop()
    
if len(df) < n_clusters:
    st.error(f"Not enough valid country data ({len(df)} countries) to form {n_clusters} clusters. Reduce the number of clusters (k) or change features.")
    st.stop()

X = df[selected_feature_codes].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Clustering
if algorithm == "K-Means":
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    df["Cluster"] = model.fit_predict(X_scaled)
    centroids_scaled = model.cluster_centers_
elif algorithm == "GMM":
    # GMM naturally uses uniform prior for components weights uninitialized
    model = GaussianMixture(n_components=n_clusters, covariance_type=covariance_type, random_state=42, init_params='kmeans')
    df["Cluster"] = model.fit_predict(X_scaled)
    centroids_scaled = model.means_

df["Cluster"] = df["Cluster"].astype(str)

# Inverse transform centroids to actual feature scales for better interpretation
centroids = scaler.inverse_transform(centroids_scaled)
centroids_df = pd.DataFrame(centroids, columns=selected_feature_names)
centroids_df.index = [f"Cluster {i}" for i in range(n_clusters)]

# Main View - Row 1
col1, col2 = st.columns([3, 2])
color_discrete_sequence = px.colors.qualitative.Pastel

with col1:
    st.subheader(f"Global Cluster Distribution ({selected_year})")
    fig_map = px.choropleth(
        df,
        locations="Country Code",
        color="Cluster",
        hover_name="Country Name",
        hover_data=selected_feature_codes,
        color_discrete_sequence=color_discrete_sequence,
        projection="natural earth",
        title="Map of Clusters"
    )
    fig_map.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
    st.plotly_chart(fig_map, use_container_width=True)

with col2:
    st.subheader("Centroid Explorer")
    st.markdown("Displays the average values of features for each cluster.")
    centroids_norm = (centroids_df - centroids_df.min()) / (centroids_df.max() - centroids_df.min() + 1e-9)
    centroids_melted = centroids_norm.reset_index().melt(id_vars="index", var_name="Feature", value_name="Normalized Value")
    centroids_melted.rename(columns={"index": "Cluster"}, inplace=True)
    
    # Clean up long feature names for cleaner x-axis labels
    import re
    centroids_melted["Feature"] = centroids_melted["Feature"].apply(lambda x: re.sub(r'\s*\(.*?\)', '', x))
    
    fig_bar = px.bar(
        centroids_melted, 
        x="Feature", 
        y="Normalized Value", 
        color="Cluster", 
        barmode="group",
        color_discrete_sequence=color_discrete_sequence,
        title="Normalized Feature Centroids per Cluster"
    )
    fig_bar.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# Main View - Row 2: Time Series Explorer
st.subheader("📈 Time-Series Country Explorer")
st.markdown("Investigate how the selected clustering features changed over time for a specific country.")

# Set sensible defaults
default_country = "USA" if "USA" in df["Country Code"].values else df["Country Code"].iloc[0]
country_code = st.selectbox("Select Country:", df["Country Code"].unique(), index=list(df["Country Code"].unique()).index(default_country))

country_name = df[df["Country Code"] == country_code]["Country Name"].iloc[0]
st.write(f"Historical trends (1990 - 2023) for **{country_name}**:")

if country_code:
    ts_dfs = []
    for code, name in zip(selected_feature_codes, selected_feature_names):
        ts_df = fetch_time_series_data(code, country_code, 1990, 2023)
        if not ts_df.empty:
            ts_df = ts_df.rename(columns={code: name})
            ts_dfs.append(ts_df)
    
    if ts_dfs:
        # Merge all time-series dataframes for the country
        combined_ts_df = ts_dfs[0]
        for tf in ts_dfs[1:]:
            combined_ts_df = pd.merge(combined_ts_df, tf, on="Year", how="outer")
        
        combined_ts_df = combined_ts_df.sort_values("Year")
        
        # Melt the dataframe for plotly
        melted_ts = combined_ts_df.melt(id_vars=["Year"], var_name="Indicator", value_name="Value")
        
        # We use a subplot or standard line plot. Normalizing values might be better, but plotting multiple scales is complex.
        # We'll plot each feature on its own line chart using facet_row or let plotly handle it. 
        # Using facet_row to handle varying y-axis scales.
        fig_ts = px.line(
            melted_ts, 
            x="Year", 
            y="Value", 
            color="Indicator", 
            facet_row="Indicator",
            title=f"Time Series Analysis for {country_name} (1990-2023)",
            height=300 * len(selected_feature_names) # Dynamic height based on number of features
        )
        # Update y-axes to not match each other since scales are very different (e.g., GDP vs Life Expectancy)
        fig_ts.update_yaxes(matches=None)
        st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.info("No historical data available for the selected features and country.")

with st.expander("View Raw Clustering Data"):
    st.dataframe(df)

