import streamlit as st

import pandas as pd
import numpy as np

import pickle

import matplotlib.pyplot as plt
import seaborn as sns

#Load ML Model
model = pickle.load(
    open(
        "models/churn_model.pkl",
        "rb"
    )
)


scaler = pickle.load(
    open(
        "models/scaler.pkl",
        "rb"
    )
)

#Add Streamlit Page Settings
st.set_page_config(

    page_title="Customer Churn Prediction",

    layout="wide"

)

#Create Sidebar Menu
menu = st.sidebar.radio(

    "Navigation",

    [
        "Home",
        "Prediction",
        "Dashboard"
    ]

)

#Create Home Page
if menu=="Home":

    st.title(
        "Customer Churn Prediction System"
    )


    st.write(
    """

    This Machine Learning application predicts
    whether a customer is likely to discontinue
    a telecom service.

    The system helps companies identify
    high risk customers and improve
    customer retention strategies.

    """
    )


    st.subheader(
        "Technologies Used"
    )


    st.write(
    """

    - Python
    - Pandas
    - NumPy
    - Scikit Learn
    - Streamlit
    - Machine Learning

    """
    )

#Create Prediction Page
elif menu=="Prediction":

    st.title(
        "Customer Churn Prediction"
    )


    gender = st.selectbox(
        "Gender",
        ["Female","Male"]
    )


    senior = st.selectbox(
        "Senior Citizen",
        [0,1]
    )


    partner = st.selectbox(
        "Partner",
        ["No","Yes"]
    )


    dependents = st.selectbox(
        "Dependents",
        ["No","Yes"]
    )


    tenure = st.slider(
        "Tenure",
        0,
        72
    )


    phone = st.selectbox(
        "Phone Service",
        ["No","Yes"]
    )


    internet = st.selectbox(
        "Internet Service",
        [
        "DSL",
        "Fiber optic",
        "No"
        ]
    )


    contract = st.selectbox(
        "Contract",
        [
        "Month-to-month",
        "One year",
        "Two year"
        ]
    )


    monthly = st.number_input(
        "Monthly Charges"
    )


    total = st.number_input(
        "Total Charges"
    )

    data = pd.DataFrame(
    {

    "gender":[
        1 if gender=="Male" else 0
    ],

    "SeniorCitizen":[senior],

    "Partner":[
        1 if partner=="Yes" else 0
    ],

    "Dependents":[
        1 if dependents=="Yes" else 0
    ],

    "tenure":[tenure],

    "PhoneService":[
        1 if phone=="Yes" else 0
    ],

    "MultipleLines":[0],

    "InternetService":[
        1 if internet=="Fiber optic" else 0
    ],

    "OnlineSecurity":[0],

    "OnlineBackup":[0],

    "DeviceProtection":[0],

    "TechSupport":[0],

    "StreamingTV":[0],

    "StreamingMovies":[0],

    "Contract":[
        0 if contract=="Month-to-month"
        else 1
    ],

    "PaperlessBilling":[1],

    "PaymentMethod":[0],

    "MonthlyCharges":[monthly],

    "TotalCharges":[total]

    }
    )
    if st.button(
        "Predict Churn"
    ):


        scaled_data = scaler.transform(
            data
        )


        prediction = model.predict(
            scaled_data
        )


        probability = model.predict_proba(
            scaled_data
        )[0][1]*100



        st.subheader(
            "Prediction Result"
        )



        if prediction[0]==1:

            st.error(
            "Customer Status: Likely to Churn"
            )


        else:

            st.success(
            "Customer Status: Active Customer"
            )



        if probability<=40:

            risk="LOW RISK"


        elif probability<=70:

            risk="MEDIUM RISK"


        else:

            risk="HIGH RISK"



        st.write(
            "Risk Level:",
            risk
        )


        st.write(
            "Churn Probability:",
            round(probability,2),
            "%"
        )
    
    #Create Dashboard Page

    elif menu=="Dashboard":


        st.title(
        "Customer Analytics Dashboard"
    )


    df=pd.read_csv(
        "dataset/customer_churn.csv"
    )


    st.metric(
        "Total Customers",
        len(df)
    )


    churn_rate = (
    df["Churn"].value_counts()["Yes"]
    /
    len(df)
    )*100



    st.metric(
        "Churn Percentage",
        round(churn_rate,2)
    )



    fig,ax=plt.subplots()


    df["Churn"].value_counts().plot(

        kind="pie",

        autopct="%1.1f%%",

        ax=ax

    )


    st.pyplot(fig)
