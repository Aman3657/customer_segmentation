import streamlit as st
import pandas as pd
import pickle

with open('kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)

with open('scaler_pkl', 'rb') as f:
    scaler = pickle.load(f)
st.title("Customer Segmentation")
st.write("Enter Customer Details to predict the segment")
age=st.number_input("Enter Age",min_value=18,max_value=100,value=35)
income=st.number_input("Enter Income",min_value=0,value=50000)
total_spending=st.number_input("Enter Total Spending",min_value=0,value=1000)
num_web_purchases=st.number_input("Enter Number of Web Purchases",min_value=0,value=5)
num_catalog_purchases=st.number_input("Enter Number of Catalog Purchases",min_value=0,value=3)
num_store_purchases=st.number_input("Enter Number of Store Purchases",min_value=0,value=2)
num_web_visits_month=st.number_input("Enter Number of Web Visits per Month",min_value=0,value=3)
recency=st.number_input("Enter Recency (Days since last purchase)",min_value=0,value=90)
input_data=pd.DataFrame({
    "Income":[income],
    "Age":[age],
    "Recency":[recency],
    "Total_Spending":[total_spending],
    "NumWebPurchases":[num_web_purchases],
    "NumCatalogPurchases":[num_catalog_purchases],
    "NumStorePurchases":[num_store_purchases],
    "NumWebVisitsMonth":[num_web_visits_month]
})

if st.button("Predict Segment"):
  input_scaled = scaler.transform(input_data)
  cluster=kmeans.predict(input_scaled)[0]
  st.success(f"Predicted Segment : Cluster {cluster}")

