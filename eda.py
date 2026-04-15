import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df):
    print("\n--- Starting Exploratory Data Analysis (EDA) ---")
    
    # Create a folder to save our charts
    folder_name = 'eda_plots'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        
    print(f"Generating charts and saving them to the '{folder_name}' folder...")

    # 1. Plot the Distribution of Customer Satisfaction Ratings
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Customer Satisfaction Rating', palette='viridis')
    plt.title('Distribution of Customer Satisfaction Ratings')
    plt.savefig(f'{folder_name}/1_satisfaction_distribution.png')
    plt.close()

    # 2. Plot Ticket Priority vs. Satisfaction
    if 'Ticket Priority' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x='Ticket Priority', y='Customer Satisfaction Rating', palette='Set2')
        plt.title('Ticket Priority vs Customer Satisfaction')
        plt.savefig(f'{folder_name}/2_priority_vs_satisfaction.png')
        plt.close()
        
    # 3. Plot Customer Age Distribution
    if 'Customer Age' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x='Customer Age', bins=20, kde=True, color='blue')
        plt.title('Customer Age Distribution')
        plt.savefig(f'{folder_name}/3_age_distribution.png')
        plt.close()

    print(f"EDA Complete! Open the '{folder_name}' folder in VS Code to see your charts.")