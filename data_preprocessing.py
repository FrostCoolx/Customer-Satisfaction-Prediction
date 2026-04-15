import pandas as pd
import numpy as np

def load_and_clean_data(filepath):
    print("Loading dataset...")
    # Load the data
    df = pd.read_csv(filepath)
    
    print(f"Original Data Shape: {df.shape}")
    
    # 1. Drop the target variable's missing values
    # If we don't know the satisfaction rating, we can't train the model on it!
    df = df.dropna(subset=['Customer Satisfaction Rating'])
    
    # 2. Drop columns that don't help predict satisfaction (Identifiers/Text for now)
    columns_to_drop = ['Ticket ID', 'Customer Name', 'Customer Email', 
                       'Ticket Subject', 'Ticket Description', 'Resolution']
    df = df.drop(columns=columns_to_drop, errors='ignore')
    
    # 3. Handle missing values in remaining columns
    # Fill missing Age with the median age
    if 'Customer Age' in df.columns:
        df['Customer Age'] = df['Customer Age'].fillna(df['Customer Age'].median())
    
    # Fill missing categorical features with the mode (most frequent value)
    categorical_cols = ['Customer Gender', 'Product Purchased', 'Ticket Type', 
                        'Ticket Status', 'Ticket Priority', 'Ticket Channel']
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    print(f"Cleaned Data Shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Test the function directly if this file is run
    clean_df = load_and_clean_data('customer_support_tickets.csv')
    print("Data cleaning module is working perfectly!")