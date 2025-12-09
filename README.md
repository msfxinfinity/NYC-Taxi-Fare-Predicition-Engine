# 🚕 NYC Taxi Fare Prediction Engine

## 🚀 Project Overview

This project implements an end-to-end Machine Learning pipeline to predict taxi fares in New York City using historical trip data. It showcases advanced data cleaning, geospatial feature engineering, and robust regression modeling, culminating in a highly accurate predictive engine.

The core objective was to build a model capable of estimating the final fare (`fare_amount`) based on trip parameters (distance, duration, and pickup location), providing insights into the key drivers of taxi revenue and efficiency.

-----

## ✨ Key Results & Performance

The final **Random Forest Regressor** model achieved exceptional predictive accuracy on the test set:

## ✨ Key Results & Performance

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **R-squared (R2)** | 0.9767 | The model explains 97.67% of the variance in the final fare, indicating highly reliable predictions. |
| **Root Mean Squared Error (RMSE)** | $1.41 | On average, the model's prediction is off by only $1.41, which is excellent for a pricing model. |



-----

## 🛠️ Technical Implementation & Methodology

### 1\. Data Cleaning & Integrity

  * **Geospatial Filtering:** Applied strict geographical boundaries for New York City to remove non-NYC trips.
  * **Outlier Removal:** Filtered trips based on logical constraints (e.g., duration 1-180 mins; speed 5-60 mph; fare \> $0).
  * **Data Validation:** Implemented a **Detour Ratio** feature ($\frac{\text{Meter Distance}}{\text{Haversine Distance}}$) to identify and remove extreme data corruption, successfully eliminating trips with impossible ratios (up to $24,000,000$).

### 2\. Advanced Feature Engineering

  * **Distance Metrics:** Calculated **Haversine Distance** (straight-line distance) in miles for comparison and use as an independent feature.
  * **Temporal Features:** Extracted `pickup_hour` and `pickup_dayofweek` to capture commuter peaks and weekend demand fluctuations.
  * **Geospatial Clustering:** Used the **MiniBatchKMeans** algorithm to cluster raw latitude/longitude coordinates into **150 discrete `pickup_zone` IDs**. This transformation converted noisy spatial data into a high-value categorical feature for the model.

### 3\. Feature Importance Analysis

Analysis of the trained model revealed that the fare prediction is primarily driven by distance and location:

1.  **Trip Distance (Metered):** (Likely $\sim 50\%$ of total predictive power).
2.  **Haversine Distance:** (Likely $\sim 15\%$ of predictive power).
3.  **Geospatial Zones (Clustered):** (Likely $\sim 12\%$ of predictive power).

-----

## ⚙️ Technologies Used

  * **Language:** Python
  * **Data Manipulation:** Pandas, NumPy
  * **Modeling:** Scikit-learn (RandomForestRegressor, MiniBatchKMeans, OneHotEncoder, StandardScaler)
  * **Visualization:** Matplotlib
