import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

# App title
st.title("🧑‍🤝‍🧑 Customer Clustering App")

# Load KMeans model and scaler
with open("kmeans_model.pkl", "rb") as file:
    kmeans_model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Load location encoding
location_data = pd.read_csv("location_avg_transaction.txt", sep="\t", header=0)

# Sidebar Inputs
st.sidebar.header("Enter Customer Data")
customer_id = st.sidebar.text_input("Customer ID", value="ID_" + str(np.random.randint(1000, 9999)))
cust_account_balance = st.sidebar.number_input("Customer Account Balance (INR)", min_value=0, max_value=1000000)
transaction_amount = st.sidebar.number_input("Transaction Amount (INR)", min_value=0, max_value=1000000)
dob = st.sidebar.date_input("Customer Date of Birth", min_value=datetime(1900, 1, 1), max_value=datetime.today())
cust_gender = st.sidebar.selectbox("Customer Gender", ['Male', 'Female'])
transaction_date = st.sidebar.date_input("Transaction Date", datetime.today())
time_bucket = st.sidebar.selectbox("Transaction Time Bucket", ['Morning', 'Afternoon', 'Evening', 'Night'])

location_options = location_data['City'].tolist()
cust_location = st.sidebar.selectbox("Customer Location", location_options)

# Feature Engineering
age = (datetime.today() - pd.to_datetime(dob)).days // 365
weekday = 1 if pd.to_datetime(transaction_date).weekday() < 5 else 0
weekend = 1 if pd.to_datetime(transaction_date).weekday() >= 5 else 0
cust_gender_f = 1 if cust_gender == 'Female' else 0
cust_gender_m = 1 if cust_gender == 'Male' else 0
trans_morning = 1 if time_bucket == 'Morning' else 0
trans_afternoon = 1 if time_bucket == 'Afternoon' else 0
trans_evening = 1 if time_bucket == 'Evening' else 0
trans_night = 1 if time_bucket == 'Night' else 0

location_encoded = location_data.loc[location_data['City'] == cust_location, 'Average Transaction Amount (INR)'].values[0]

# Prepare input
input_data = {
    'CustAccountBalance': [cust_account_balance],
    'TransactionAmount (INR)': [transaction_amount],
    'Age': [age],
    'CustGender_F': [cust_gender_f],
    'CustGender_M': [cust_gender_m],
    'Weekday': [weekday],
    'Weekend': [weekend],
    'CustLocationEncoded': [location_encoded],
    'Trans_Morning': [trans_morning],
    'Trans_Afternoon': [trans_afternoon],
    'Trans_Evening': [trans_evening],
    'Trans_Night': [trans_night]
}

input_df = pd.DataFrame(input_data)

# Scale relevant columns
cols_to_scale = ['CustAccountBalance', 'TransactionAmount (INR)', 'Age', 'CustLocationEncoded']
scaled_input = input_df.copy()
scaled_input[cols_to_scale] = scaler.transform(input_df[cols_to_scale])

# Ensure correct column order
feature_names = ['CustAccountBalance', 'TransactionAmount (INR)', 'Age', 'CustGender_F',
                 'CustGender_M', 'Weekday', 'Weekend', 'CustLocationEncoded',
                 'Trans_Afternoon', 'Trans_Evening', 'Trans_Morning', 'Trans_Night']
input_df_scaled = scaled_input[feature_names]

# Define cluster to spender type mapping (based on your summary)
cluster_spend_summary = {
    2: "High Spenders",
    1: "Average Spenders",
    0: "Low Spenders"
}

# Predict and display
if st.sidebar.button("Predict Cluster"):
    cluster_prediction = kmeans_model.predict(input_df_scaled)
    cluster_number = cluster_prediction[0]
    spender_type = cluster_spend_summary.get(cluster_number, "Unknown")

    st.subheader("🎯 Prediction Result")
    st.write(f"The customer belongs to **Cluster {cluster_number}**.")
    st.write(f"🧾 Identified as a **{spender_type}**.")

# (Removed the scaled/unscaled data display as requested)
