import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


st.set_page_config(
    page_title="IBM HR Analytics - Attrition Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .prediction-high {
        background-color: #ffcccc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #ff4444;
    }
    .prediction-low {
        background-color: #ccffcc;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #44ff44;
    }
</style>
""", unsafe_allow_html=True)


st.markdown('<h1 class="main-header">IBM HR Analytics - Employee Attrition Prediction</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox(
    "Choose section",
    ["Home", "Prediction", "Training", "Performance", "About"]
)

# Fonction pour charger/générer les données
@st.cache_data
def load_data():
    np.random.seed(42)
    n_samples = 1500
    
    data = {
        'Age': np.random.randint(18, 65, n_samples),
        'DistanceFromHome': np.random.randint(1, 30, n_samples),
        'JobInvolvement': np.random.randint(1, 5, n_samples),
        'MonthlyIncome': np.random.randint(2000, 20000, n_samples),
        'NumCompaniesWorked': np.random.randint(0, 10, n_samples),
        'StockOptionLevel': np.random.randint(0, 4, n_samples),
        'TotalWorkingYears': np.random.randint(0, 40, n_samples),
        'YearsAtCompany': np.random.randint(0, 20, n_samples),
        'YearsWithCurrManager': np.random.randint(0, 15, n_samples),
        'OverallSatisfaction': np.random.randint(1, 11, n_samples),
        'WorkStressScore': np.random.randint(1, 11, n_samples),
        'IncomeAdequacy': np.random.randint(1, 11, n_samples),
        'CompanyLoyaltyRatio': np.random.uniform(0, 1, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    attrition_prob = (
        (df['MonthlyIncome'] < 5000) * 0.3 +
        (df['OverallSatisfaction'] < 4) * 0.3 +
        (df['WorkStressScore'] > 8) * 0.2 +
        (df['CompanyLoyaltyRatio'] < 0.3) * 0.2
    )
    df['Attrition'] = (attrition_prob > 0.5).astype(int)
    
    return df

# Fonction pour entraîner le modèle
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        criterion='entropy',
        max_depth=None,
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    return accuracy, cm, report, y_pred

# Page d'accueil
if app_mode == "Home":
    st.markdown("""
    ## Welcome to the Employee Attrition Prediction Application
    
    This application uses machine learning to predict the probability that an employee will leave the company based on various characteristics.
    
    ### Main Features:
    
    - **Prediction** : Estimate attrition risk for an employee  
    - **Training** : Train a custom model on your data  
    - **Performance** : Analyze model performance  
    - **Data** : Explore the dataset and feature importance  
    
    ### Methodology:
    
    The model uses a Random Forest with optimized parameters:
    - `criterion='entropy'`
    - `n_estimators=200`
    - `class_weight='balanced'`
    - `max_depth=None`
    """)
    
    st.subheader("Dataset Overview")
    df = pd.read_csv("./data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# Page de prédiction
elif app_mode == "Prediction":
    st.header("Attrition Prediction")
    
    df = load_data()
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = train_model(X_train, y_train)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demography & Situation")
        age = st.slider("Age", 18, 65, 35)
        distance_from_home = st.slider("Distance from home (km)", 1, 30, 10)
        monthly_income = st.slider("Monthly income ($)", 1000, 20000, 5000)
    
    with col2:
        st.subheader("Professional Experience")
        num_companies_worked = st.slider("Number of companies worked", 0, 10, 2)
        total_working_years = st.slider("Total working years", 0, 40, 10)
        years_at_company = st.slider("Years at company", 0, 30, 5)
        years_with_curr_manager = st.slider("Years with current manager", 0, 20, 3)
    
    with col3:
        st.subheader("Satisfaction & Engagement")
        job_involvement = st.slider("Job involvement (1-4)", 1, 4, 3)
        stock_option_level = st.slider("Stock option level (0-3)", 0, 3, 1)
        overall_satisfaction = st.slider("Overall satisfaction (1-10)", 1, 10, 7)
        work_stress_score = st.slider("Work stress score (1-10)", 1, 10, 5)
        income_adequacy = st.slider("Income adequacy (1-10)", 1, 10, 5)
        company_loyalty_ratio = st.slider("Company loyalty ratio (0-1)", 0.0, 1.0, 0.7)
    
    if st.button("Run Prediction", type="primary", use_container_width=True):
        input_data = pd.DataFrame({
            'Age': [age],
            'DistanceFromHome': [distance_from_home],
            'JobInvolvement': [job_involvement],
            'MonthlyIncome': [monthly_income],
            'NumCompaniesWorked': [num_companies_worked],
            'StockOptionLevel': [stock_option_level],
            'TotalWorkingYears': [total_working_years],
            'YearsAtCompany': [years_at_company],
            'YearsWithCurrManager': [years_with_curr_manager],
            'OverallSatisfaction': [overall_satisfaction],
            'WorkStressScore': [work_stress_score],
            'IncomeAdequacy': [income_adequacy],
            'CompanyLoyaltyRatio': [company_loyalty_ratio]
        })
        
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col_metric1, col_metric2, col_metric3 = st.columns(3)
        
        with col_metric1:
            prob_attrition = prediction_proba[1] * 100
            st.metric("Attrition Probability", f"{prob_attrition:.1f}%")
        
        with col_metric2:
            prob_no_attrition = prediction_proba[0] * 100
            st.metric("Retention Probability", f"{prob_no_attrition:.1f}%")
        
        with col_metric3:
            risk_level = "High" if prediction == 1 else "Low"
            st.metric("Risk Level", risk_level)
        
        if prediction == 1:
            st.markdown('<div class="prediction-high">', unsafe_allow_html=True)
            st.error("**HIGH ATTRITION RISK**")
            st.markdown("""
            **Recommendations:**
            - Schedule a retention interview  
            - Evaluate development opportunities  
            - Review compensation and benefits  
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="prediction-low">', unsafe_allow_html=True)
            st.success("**LOW ATTRITION RISK**")
            st.markdown("""
            **Positive points:**
            - Engaged and satisfied employee  
            - Good work-life balance  
            - Stable professional situation  
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.subheader("Risk Level")
        st.progress(int(prob_attrition))
        st.caption(f"Attrition Probability: {prob_attrition:.1f}%")

# Page Training
elif app_mode == "Training":
    st.header("Model Training")
    st.subheader("Data Upload")
    uploaded_file = st.file_uploader("Upload your CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f" Data loaded successfully! {df.shape[0]} rows, {df.shape[1]} columns")
            
            if 'Attrition' not in df.columns:
                st.error(" Attrition column is required in the dataset")
            else:
                st.subheader("Data Preview")
                st.dataframe(df.head(), use_container_width=True)
                
                st.subheader("Training Configuration")
                available_features = [col for col in df.columns if col != 'Attrition']
                selected_features = st.multiselect(
                    "Select features to use",
                    available_features,
                    default=available_features
                )
                
                if selected_features:
                    X = df[selected_features]
                    y = df['Attrition']
                    
                    col_train1, col_train2 = st.columns(2)
                    with col_train1:
                        test_size = st.slider("Test size (%)", 10, 40, 20) / 100
                    with col_train2:
                        random_state = st.number_input("Random State", 0, 100, 42)
                    
                    if st.button("Start Training", type="primary"):
                        with st.spinner("Training model..."):
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=test_size, random_state=random_state, stratify=y
                            )
                            
                            model = train_model(X_train, y_train)
                            accuracy, cm, report, y_pred = evaluate_model(model, X_test, y_test)
                            
                            with open('trained_model.pkl', 'wb') as f:
                                pickle.dump(model, f)
                            
                            st.success("✅ Model trained and saved successfully!")
                            
                            st.subheader("Training Results")
                            
                            col_res1, col_res2 = st.columns(2)
                            with col_res1:
                                st.metric("Accuracy", f"{accuracy:.3f}")
                            with col_res2:
                                st.metric("Training set size", len(X_train))
                            
                            st.subheader("Feature Importance")
                            importances = model.feature_importances_
                            feature_imp_df = pd.DataFrame({
                                'Feature': selected_features,
                                'Importance': importances
                            }).sort_values('Importance', ascending=False)
                            
                            fig, ax = plt.subplots(figsize=(10, 6))
                            sns.barplot(data=feature_imp_df, y='Feature', x='Importance', ax=ax)
                            ax.set_title("Feature Importance - Random Forest")
                            st.pyplot(fig)
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")

# Page Performance
elif app_mode == "Performance":
    st.header("Model Performance")
    
    df = pd.read_csv("./data/cleanData.csv")
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = train_model(X_train, y_train)
    accuracy, cm, report, y_pred = evaluate_model(model, X_test, y_test)
    
    st.subheader("Performance Metrics")
    
    col_perf1, col_perf2, col_perf3, col_perf4 = st.columns(4)
    with col_perf1:
        st.metric("Accuracy", f"{accuracy:.3f}")
    with col_perf2:
        st.metric("Precision (Class 1)", f"{report['1']['precision']:.3f}")
    with col_perf3:
        st.metric("Recall (Class 1)", f"{report['1']['recall']:.3f}")
    with col_perf4:
        st.metric("F1-Score (Class 1)", f"{report['1']['f1-score']:.3f}")
    
    st.subheader("Confusion Matrix")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Attrition', 'Attrition'],
                yticklabels=['No Attrition', 'Attrition'])
    ax.set_xlabel('Prediction')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    st.pyplot(fig)
    
    st.subheader("Detailed Classification Report")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df, use_container_width=True)
    
    st.subheader("Feature Importance")
    importances = model.feature_importances_
    feature_imp_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    st.dataframe(feature_imp_df, use_container_width=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(data=feature_imp_df, y='Feature', x='Importance', ax=ax)
    ax.set_title("Feature Importance - Random Forest", fontsize=16)
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    st.pyplot(fig)

# Page About
elif app_mode == "About":
    st.header("About the Application")
    
    st.markdown("""
    ## IBM HR Analytics - Attrition Prediction
    
    ### Description
    This application uses machine learning to predict employee attrition risk based on various demographic and professional characteristics.
    
    ### Technologies Used
    - **Streamlit** : User interface  
    - **Scikit-learn** : Machine Learning  
    - **Pandas** : Data manipulation  
    - **Matplotlib/Seaborn** : Visualizations  
    - **Random Forest** : Prediction algorithm  
    
    ### Model Parameters
    ```python
    RandomForestClassifier(
        criterion='entropy',
        max_depth=None,
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    )
    ```
    ### Features Used
    """)
    
    features_info = {
        'Feature': ['MonthlyIncome', 'IncomeAdequacy', 'Age', 'OverallSatisfaction', 
                   'CompanyLoyaltyRatio', 'DistanceFromHome', 'TotalWorkingYears',
                   'YearsAtCompany', 'NumCompaniesWorked', 'YearsWithCurrManager',
                   'WorkStressScore', 'StockOptionLevel', 'JobInvolvement'],
        'Description': [
            'Employee monthly income',
            'Perception of income adequacy',
            'Employee age',
            'Overall satisfaction level',
            'Time in company vs career ratio',
            'Distance between home and work',
            'Total years of experience',
            'Seniority in the company',
            'Number of previous employers',
            'Duration with current manager',
            'Perceived stress level',
            'Stock option level',
            'Degree of work involvement'
        ]
    }
    
    features_df = pd.DataFrame(features_info)
    st.dataframe(features_df, use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>IBM HR Analytics Attrition Prediction • Developed with Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
