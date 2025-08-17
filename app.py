import streamlit as st
import lightgbm as lgb
import numpy as np
import pandas as pd

@st.cache_resource
def load_model():
    model = lgb.Booster(model_file="optimized_restaurant_rating_model.txt")  
    return model

model = load_model()

st.title("🍽️ Restaurant Rating Prediction")
st.markdown("#### Enter restaurant details below to predict its rating!")

# Unique values from your dataset
listed_in_type_options = ['Buffet', 'Cafes', 'Delivery', 'Drinks & nightlife', 'Desserts', 'Dine-out', 'Pubs and bars']
listed_in_city_options = ['Banashankari', 'Bannerghatta Road', 'Basavanagudi', 'Bellandur',
                          'Brigade Road', 'Brookefield', 'BTM', 'Church Street', 'Electronic City',
                          'Frazer Town', 'HSR', 'Indiranagar', 'Jayanagar', 'JP Nagar',
                          'Kalyan Nagar', 'Kammanahalli', 'Koramangala 4th Block',
                          'Koramangala 5th Block', 'Koramangala 6th Block', 'Lavelle Road',
                          'Malleshwaram', 'MG Road', '3.5 BEL Road', 'Old Airport Road', 'Rajajinagar',
                          'Residency Road', 'Sarjapur Road', 'Whitefield']

# User inputs
approx_cost = st.number_input("💰 Approx Cost for Two (₹)", min_value=100, max_value=5000, step=50)
votes = st.number_input("👍 Total Votes", min_value=0, max_value=10000, step=1)
listed_in_type = st.selectbox("🏷️ Listed In (Type)", listed_in_type_options)
listed_in_city = st.selectbox("📍 Listed In (City)", listed_in_city_options)
online_order = st.radio("📦 Online Order Available?", ['Yes', 'No'])
book_table = st.radio("📅 Table Booking Available?", ['Yes', 'No'])

# Function to preprocess inputs
def preprocess_inputs(approx_cost, votes, listed_in_type, listed_in_city, online_order, book_table):
    # Create a dataframe to match training data format
    input_df = pd.DataFrame(columns=['approx_cost', 'votes', 'online_order', 'book_table'] + 
                            [f'listed_in_type_{t}' for t in listed_in_type_options] + 
                            [f'listed_in_city_{c}' for c in listed_in_city_options])
    
    # Fill with zeros (default for one-hot encoding)
    input_df.loc[0] = 0  
    
    # Assign values to numeric features
    input_df.at[0, 'approx_cost'] = approx_cost
    input_df.at[0, 'votes'] = votes
    input_df.at[0, 'online_order'] = 1 if online_order == "Yes" else 0
    input_df.at[0, 'book_table'] = 1 if book_table == "Yes" else 0
    
    # One-hot encoding categorical features
    input_df.at[0, f'listed_in_type_{listed_in_type}'] = 1
    input_df.at[0, f'listed_in_city_{listed_in_city}'] = 1
    
    return input_df

if st.button("🔍 Predict Rating"):
    # Process input data
    input_features = preprocess_inputs(approx_cost, votes, listed_in_type, listed_in_city, online_order, book_table)
    
    # Predict restaurant rating
    predicted_rating = model.predict(input_features)[0]  

    # Display result
    st.subheader(f"⭐ Predicted Restaurant Rating: **{predicted_rating:.1f} / 5.0**")

    # Interpretation
    if predicted_rating >= 4.5:
        st.success("🎉 This restaurant is highly rated!")
    elif predicted_rating >= 3.5:
        st.info("🙂 This restaurant has decent ratings.")
    else:
        st.warning("⚠️ This restaurant might need improvement.")
