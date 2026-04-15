from data_preprocessing import load_and_clean_data
from eda import perform_eda
from ml_model import train_model

def main():
    print("--- Starting Customer Satisfaction Prediction Pipeline ---")
    
    # Stage 1: Data Cleaning
    dataset_path = 'customer_support_tickets.csv'
    df_clean = load_and_clean_data(dataset_path)
    
    # Stage 2: EDA (Commented out so it doesn't regenerate the graphs every single time)
    # perform_eda(df_clean)
    
    # Stage 3: Machine Learning
    trained_model = train_model(df_clean)
    
    print("\n--- Pipeline execution paused for review ---")

if __name__ == "__main__":
    main()