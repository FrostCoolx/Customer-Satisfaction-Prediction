# Customer Satisfaction Prediction Pipeline

## Project Overview
This project involves building an automated machine learning pipeline to predict customer satisfaction based on historical tech support ticket data. The pipeline encompasses data preprocessing, exploratory data analysis (EDA), feature engineering, and predictive modeling to extract actionable business insights.

## Author
**Ashutosh Ranjan** M.Tech in Data Science, Jawaharlal Nehru University (JNU), New Delhi

## Technical Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Algorithm:** Random Forest Classifier

## Methodology & Feature Engineering
To improve predictive capabilities beyond standard categorical data, time-series feature engineering was applied. Raw timestamps for `First Response Time` and `Time to Resolution` were transformed to calculate `Resolution_Hours`, capturing the exact duration taken to solve a customer's issue. Missing values were handled via median imputation to prevent data leakage.

## Key Business Insights
The Random Forest algorithm identified the following top 3 features as the highest drivers of Customer Satisfaction:
1. **Resolution Hours:** 24.8% impact
2. **Customer Age:** 20.7% impact
3. **Product Purchased:** 20.6% impact