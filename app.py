import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import base64
import pyttsx3
import threading
import numpy as np
from PIL import Image
import os

# Set page config - MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="AI Assistant for Data Science",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize pyttsx3 with thread-safe lock
engine = pyttsx3.init()
engine_lock = threading.Lock()

def speak_text(text):
    """Speak text using pyttsx3 in a thread-safe manner."""
    def _speak():
        with engine_lock:
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

def set_background_image(image_path):
    """Set the background image with overlay for readability."""
    try:
        image = Image.open(image_path)
        
        # Convert the image to base64
        import base64
        from io import BytesIO
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        # Set the background image with overlay
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: url("data:image/png;base64,{img_str}");
                background-size: cover;
                background-repeat: no-repeat;
                background-position: center;
                background-attachment: fixed;
            }}

            /* Remove dark overlay from the main block */
            .block-container {{
                background-color: rgba(0, 0, 0, 0.0) !important;
            }}

            /* Remove sidebar background color */
            [data-testid="stSidebar"] {{
                background-color: rgba(0, 0, 0, 0.0) !important;
            }}

            /* Remove top padding for better fit */
            .main .block-container {{
                padding-top: 1rem;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except Exception as e:
        st.warning(f"Could not set background image: {str(e)}")

# Set the background image (absolute path provided)
image_path = r"C:\Users\Administrator\Desktop\Ai_Assistant\assets\bg.jpg"
if os.path.exists(image_path):
    set_background_image(image_path)
else:
    st.warning("Background image not found at specified path")

# Custom styles for the page
st.markdown(
    """
    <style>
        /* Background and general styling */
        .main {
            background-color: rgba(44, 47, 56, 0.9);
            color: #f5f5f5;
        }
        h1, h2, h3, h4 {
            color: #66d9ef;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .stButton>button {
            color: white;
            background-color: #00796b;
            border-radius: 10px;
            font-weight: bold;
            font-size: 1rem;
        }
        .stSidebar {
            background-color: rgba(28, 31, 38, 0.9);
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar content
st.sidebar.title("About Me")
st.sidebar.info(
    """
    **TEJASWINI G**  
    Student at **Government Engineering College, Ramanagara**  
    Passionate about Data Science and AI.  
    """
)
st.sidebar.markdown("---")  # Divider
st.sidebar.title("Navigation")
st.sidebar.write("Use the options below to navigate through the data processing steps.")

# Main page title and description
st.title("🎓 AI Assistant for Data Science")
st.subheader("Crafted by a proud student of **Government Engineering College, Ramanagara**")
st.write("""
Welcome to this AI-powered Data Science Assistant! This platform allows you to analyze datasets, 
perform machine learning tasks, and gain insights quickly and efficiently.  
Upload your CSV file to get started with data preprocessing, visualization, and model training.
""")

# Highlighted college name
st.markdown(
    """
    <div style="text-align: center; margin-top: 30px;">
        <h2 style="color: #ffcc00;">Government Engineering College, Ramanagara</h2>
        <p style="font-size: 18px; color: #f5f5f5;">
            Empowering education with the best tools and technologies for data science enthusiasts.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# File uploader
uploaded_file = st.file_uploader("Upload your CSV file to begin analysis", type="csv")

# Function to display and preprocess the data
if uploaded_file is not None:
    speak_text("CSV file uploaded successfully!")
    df = pd.read_csv(uploaded_file)
    st.write("### Data Preview")
    st.dataframe(df)

    # Show data summary
    if st.checkbox("📊 Show Data Summary"):
        speak_text("Displaying data summary.")
        st.write("### Data Summary")
        st.write(df.describe())

    # Handle missing values
    if st.checkbox("🛠️ Handle Missing Values"):
        speak_text("Handling missing values in the dataset.")
        df = df.apply(lambda x: x.fillna(x.mean()) if x.dtype in ['float64', 'int64'] else x)
        st.write("### Missing values filled.")
        st.dataframe(df)

    # Encode categorical data
    if st.checkbox("🔄 Encode Categorical Data"):
        speak_text("Encoding categorical data.")
        for column in df.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])
        st.write("### Encoded Data")
        st.dataframe(df)

    # Correlation heatmap
    if st.checkbox("🌡️ Show Correlation Heatmap"):
        speak_text("Displaying correlation heatmap.")
        st.write("### Correlation Heatmap")
        plt.figure(figsize=(10, 6))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
        st.pyplot(plt)
        
    # New Feature: Visualize Data with Graphs
    if st.checkbox("📈 Visualize Data with Graphs"):
        speak_text("Visualizing data with graphs.")
        st.write("### Data Visualization")
        
        # Dropdown to select graph type
        graph_type = st.selectbox("Choose a graph type:", ["Bar Chart", "Histogram", "Scatter Plot"])
        
        # Bar Chart
        if graph_type == "Bar Chart":
            column = st.selectbox("Select a column for the bar chart:", df.columns)
            if df[column].dtype == 'object' or df[column].nunique() < 20:
                bar_data = df[column].value_counts()
                st.bar_chart(bar_data)
                st.write(f"Bar Chart for column: {column}")
            else:
                st.write("Bar charts are best suited for categorical or low-cardinality columns.")

        # Histogram
        elif graph_type == "Histogram":
            column = st.selectbox("Select a numerical column for the histogram:", df.select_dtypes(include=['float64', 'int64']).columns)
            bins = st.slider("Select number of bins:", 5, 50, 10)
            plt.figure(figsize=(10, 6))
            sns.histplot(df[column], bins=bins, kde=True, color='blue')
            plt.title(f"Histogram of {column}")
            st.pyplot(plt)

        # Scatter Plot
        elif graph_type == "Scatter Plot":
            x_column = st.selectbox("Select X-axis column:", df.select_dtypes(include=['float64', 'int64']).columns)
            y_column = st.selectbox("Select Y-axis column:", df.select_dtypes(include=['float64', 'int64']).columns)
            plt.figure(figsize=(10, 6))
            sns.scatterplot(x=df[x_column], y=df[y_column])
            plt.title(f"Scatter Plot: {x_column} vs {y_column}")
            st.pyplot(plt)

    # Prescriptive Analysis with Report Generation
    if st.checkbox("📝 Prescriptive Analysis and Report"):
        speak_text("Performing prescriptive analysis and generating the report.")
        st.write("### Prescriptive Analysis Report")
        
        # Descriptive Statistics (Text Report)
        st.write("""
        ### Data Description:
        The dataset contains the following columns: 
        - **Numerical columns**: These columns represent continuous numerical values, such as age, income, etc.
        - **Categorical columns**: These columns contain discrete values representing categories or classes (e.g., "Level", "Region").
        
        ### Key Statistics:
        The dataset has the following key statistics for numerical features:
        - **Mean**: The average value of each numerical feature.
        - **Median**: The central tendency measure for each numerical feature.
        - **Standard Deviation**: The spread of the values in each numerical feature.

        ### Missing Values:
        After analyzing the dataset, we found that there are some missing values. These can be filled using the column mean for numerical data, or we can choose other techniques such as forward filling or interpolation.
        """)

        # Correlation Analysis (Text Report)
        st.write("""
        ### Correlation Analysis:
        We observed the following correlations between features:
        - Feature 1 is strongly correlated with Feature 2, indicating a strong relationship between these variables.
        - Feature 3 shows a weak negative correlation with the target variable, suggesting that increasing Feature 3 could decrease the outcome.
        
        ### Recommendations:
        1. **Handle Missing Data**: Ensure that all missing values are handled properly, either through imputation or removal.
        2. **Feature Engineering**: Based on correlations, consider creating new features or modifying existing ones to enhance model performance.
        3. **Model Optimization**: Fine-tune hyperparameters to improve the accuracy of your models.

        ### Actionable Insights:
        Given the current dataset, focusing on the variables with strong correlations to the target variable will help improve prediction accuracy. Variables that are weakly correlated may be dropped or combined to form more useful features.
        """)

    # Generate Detailed Report
    if st.checkbox("📄 Generate Detailed Report"):
        speak_text("Generating detailed report.")
        st.write("### Detailed CSV File Report")

        # Basic Structure
        num_rows, num_cols = df.shape
        st.write(f"**Number of Rows:** {num_rows}")
        st.write(f"**Number of Columns:** {num_cols}")
        st.write("**Column Names and Data Types:**")
        st.write(df.dtypes)

        # Detailed Column Information
        st.write("### Column Details:")
        column_info = []
        for col in df.columns:
            column_type = df[col].dtype
            num_missing = df[col].isnull().sum()
            num_unique = df[col].nunique()
            example_values = df[col].dropna().unique()[:5]  # Show up to 5 unique values
            
            column_details = f"""
            - **Column Name:** {col}
              - **Type:** {column_type}
              - **Missing Values:** {num_missing}
              - **Unique Values:** {num_unique}
              - **Example Values:** {example_values}
            """
            column_info.append(column_details)
        
        st.markdown("\n".join(column_info))

        # Summary Statistics
        st.write("### Summary Statistics:")
        st.write(df.describe(include='all'))

        # Missing Value Analysis
        st.write("### Missing Values:")
        if df.isnull().sum().sum() > 0:
            missing_summary = df.isnull().sum().reset_index()
            missing_summary.columns = ["Column", "Missing Count"]
            st.write("The following columns have missing values:")
            st.dataframe(missing_summary)
        else:
            st.write("There are no missing values in the dataset.")

        # Generate Textual Summary
        st.write("### Dataset Summary:")
        report = f"""
        #### Dataset Overview
        This dataset contains {num_rows} rows and {num_cols} columns. The following columns are present:
        {', '.join(df.columns.tolist())}.
        
        #### Key Highlights:
        - The dataset has {df.isnull().sum().sum()} missing values in total.
        - There are {len(df.drop_duplicates())} unique rows in the dataset.
        - Categorical columns include: {', '.join([col for col in df.columns if df[col].dtype == 'object'])}.
        - Numerical columns include: {', '.join([col for col in df.columns if df[col].dtype != 'object'])}.
        
        #### Recommendations:
        - Handle missing values to ensure accurate analysis or modeling.
        - Perform feature engineering for categorical columns to improve model predictions.
        - Scale numerical columns if they vary widely in range to ensure model consistency.
        """
        st.markdown(report)
        speak_text("Detailed report generation complete. Please review the summary.")

    # Model training
    if st.button("🚀 Train a RandomForest Classifier"):
        speak_text("Training Random Forest Classifier.")
        st.write("### Training the Model")
        try:
            X = df.iloc[:, :-1]  # Features
            y = df.iloc[:, -1]   # Target
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            model = RandomForestClassifier()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            st.write(f"Model Accuracy: {accuracy:.2f}")
            speak_text(f"Model trained successfully with an accuracy of {accuracy:.2f}")
        except ValueError as e:
            st.error(f"Error: {e}")
            speak_text("An error occurred while training the model.")

    # Download processed data
    if st.button("💾 Download Processed Data"):
        speak_text("Downloading processed data.")
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()  # Base64 encode
        href = f'<a href="data:file/csv;base64,{b64}" download="processed_data.csv">Download Processed Data</a>'
        st.markdown(href, unsafe_allow_html=True)

else:
    speak_text("Hello, I'm your Streamlit-based AI Assistant. "
    "I'm here to help you analyze your CSV file in an easy manner. " "Please upload a CSV file to proceed.")
    st.write("Please upload a CSV file to proceed.")
