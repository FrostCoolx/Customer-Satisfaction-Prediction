import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

def train_model(df):
    print("\n--- Starting Machine Learning Stage (V2: Engineered) ---")
    df_ml = df.copy()
    
    # 1. Feature Engineering: Calculate Resolution Time in Hours
    print("Extracting time features to boost accuracy...")
    if 'First Response Time' in df_ml.columns and 'Time to Resolution' in df_ml.columns:
        df_ml['First Response Time'] = pd.to_datetime(df_ml['First Response Time'], errors='coerce')
        df_ml['Time to Resolution'] = pd.to_datetime(df_ml['Time to Resolution'], errors='coerce')
        
        # Calculate time difference in hours
        df_ml['Resolution_Hours'] = (df_ml['Time to Resolution'] - df_ml['First Response Time']).dt.total_seconds() / 3600.0
        
        # Fill any missing times with the median
        df_ml['Resolution_Hours'] = df_ml['Resolution_Hours'].fillna(df_ml['Resolution_Hours'].median())
        
        # Drop the original datetime strings so they don't confuse the model
        df_ml = df_ml.drop(['First Response Time', 'Time to Resolution', 'Date of Purchase'], axis=1, errors='ignore')

    # 2. Convert remaining text columns to numbers
    print("Converting text columns to numeric codes...")
    text_cols = df_ml.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    for col in text_cols:
        df_ml[col] = df_ml[col].astype(str)
        df_ml[col] = le.fit_transform(df_ml[col])
        
    # 3. Define Features (X) and Target (y)
    X = df_ml.drop('Customer Satisfaction Rating', axis=1)
    y = df_ml['Customer Satisfaction Rating'].astype(int) 
    
    # 4. Split and Train with a tuned model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training the tuned Random Forest model...")
    # Added max_depth to prevent the model from memorizing noise
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✅ New Model Accuracy: {accuracy * 100:.2f}%")
    print("\nDetailed Performance Report:")
    print(classification_report(y_test, y_pred, zero_division=0)) 
    
    # 5. Extract Business Insights
    print("\n--- 💡 FINAL BUSINESS INSIGHTS ---")
    print("Top 3 Most Important Features Driving Customer Satisfaction:")
    importances = model.feature_importances_
    feature_names = X.columns
    feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values('Importance', ascending=False)
    
    for idx, row in feature_imp_df.head(3).iterrows():
        print(f"- {row['Feature']}: {row['Importance']*100:.1f}% impact")

    return model