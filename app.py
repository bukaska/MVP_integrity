# app.py
#
# Installation Instructions:
# 1. Ensure you have Python 3.7+ installed.
# 2. Open your terminal or command prompt.
# 3. Install the required libraries by running the following command:
#    pip install pandas numpy scikit-learn streamlit plotly
#
# How to Run the Application:
# 1. Save this code as a Python file named `app.py`.
# 2. Open your terminal or command prompt.
# 3. Navigate to the directory where you saved `app.py`.
# 4. Run the following command:
#    streamlit run app.py
# 5. Your web browser will open with the "Culture of Care" dashboard.

import streamlit as st
import pandas as pd
import numpy as np
import hashlib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.express as px
import plotly.graph_objects as go

# PART 1: Data Preprocessing & Security
def hash_student_id(student_id):
    """
    Generates a SHA-256 hash for a given student ID string for anonymization.
    """
    return hashlib.sha256(str(student_id).encode()).hexdigest()

# PART 2: Synthetic Data Generation (N=50 Students)
def generate_synthetic_data(n_students=100):
    """
    Generates a realistic pandas DataFrame for a specified number of students
    simulating behavioral data over a critical academic month.
    """
    np.random.seed(42)
    # Define student profile counts
    n_baseline = int(n_students * 0.4)
    n_burnout = int(n_students * 0.3)
    n_isolation = n_students - n_baseline - n_burnout

    # --- Profile 1: Baseline (Healthy) ---
    # High attendance, moderate logins, on-time assignments, low late-night hours.
    baseline_data = {
        'hashed_student_id': [hash_student_id(f"student_{i}") for i in range(n_baseline)],
        'attendance_rate_pct': np.clip(np.random.normal(loc=95, scale=5, size=n_baseline), 80, 100).round(1),
        'moodle_logins_per_week': np.clip(np.random.normal(loc=12, scale=5, size=n_baseline), 0, None).astype(int),
        'avg_assignment_delay_days': np.clip(np.random.normal(loc=-1, scale=1, size=n_baseline), -5, 5).round(2),
        'wifi_library_late_night_hours': np.clip(np.random.normal(loc=2, scale=3, size=n_baseline), 0, None).astype(int),
        'wifi_dorm_continuous_hours': np.clip(np.random.normal(loc=8, scale=4, size=n_baseline), 0, None).astype(int),
        'integrity_flag': np.random.choice([0, 1], size=n_baseline, p=[0.95, 0.05])
    }
    df_baseline = pd.DataFrame(baseline_data)

    # --- Profile 2: Elevated Stress / Burnout ---
    # Good but slightly lower attendance, very high logins, some delays, very high late-night library hours.
    burnout_data = {
        'hashed_student_id': [hash_student_id(f"student_{i+n_baseline}") for i in range(n_burnout)],
        'attendance_rate_pct': np.clip(np.random.normal(loc=88, scale=8, size=n_burnout), 60, 100).round(1),
        'moodle_logins_per_week': np.clip(np.random.normal(loc=35, scale=10, size=n_burnout), 0, None).astype(int),
        'avg_assignment_delay_days': np.clip(np.random.normal(loc=2, scale=2, size=n_burnout), -2, 10).round(2),
        'wifi_library_late_night_hours': np.clip(np.random.normal(loc=20, scale=8, size=n_burnout), 0, None).astype(int),
        'wifi_dorm_continuous_hours': np.clip(np.random.normal(loc=5, scale=3, size=n_burnout), 0, None).astype(int),
        'integrity_flag': np.random.choice([0, 1], size=n_burnout, p=[0.7, 0.3])
    }
    df_burnout = pd.DataFrame(burnout_data)

    # --- Profile 3: High Risk / Isolation ---
    # Very low attendance, very few logins, significant delays, minimal library time, very high dorm time.
    isolation_data = {
        'hashed_student_id': [hash_student_id(f"student_{i+n_baseline+n_burnout}") for i in range(n_isolation)],
        'attendance_rate_pct': np.clip(np.random.normal(loc=65, scale=15, size=n_isolation), 0, 90).round(1),
        'moodle_logins_per_week': np.clip(np.random.normal(loc=4, scale=4, size=n_isolation), 0, None).astype(int),
        'avg_assignment_delay_days': np.clip(np.random.normal(loc=8, scale=4, size=n_isolation), 0, 20).round(2),
        'wifi_library_late_night_hours': np.clip(np.random.normal(loc=1, scale=2, size=n_isolation), 0, None).astype(int),
        'wifi_dorm_continuous_hours': np.clip(np.random.normal(loc=30, scale=10, size=n_isolation), 0, None).astype(int),
        'integrity_flag': np.random.choice([0, 1], size=n_isolation, p=[0.6, 0.4])
    }
    df_isolation = pd.DataFrame(isolation_data)

    df = pd.concat([df_baseline, df_burnout, df_isolation], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)

# PART 3: Unsupervised Machine Learning (K-Means) with Elbow Method
def find_optimal_k(X_scaled):
    """
    Calculates inertia for a range of k values to find the optimal k using the elbow method.
    Returns the optimal k and the inertia values.
    """
    inertias = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Programmatically find the elbow point
    # This is a simple approach: find the point with the maximum distance
    # to a line drawn between the first and last points.
    p1 = np.array([k_range.start, inertias[0]])
    p2 = np.array([k_range.stop - 1, inertias[-1]])
    
    distances = []
    for i in range(len(k_range)):
        p3 = np.array([k_range[i], inertias[i]])
        distance = np.abs(np.cross(p2-p1, p1-p3)) / np.linalg.norm(p2-p1)
        distances.append(distance)
        
    optimal_k = k_range[np.argmax(distances)]
    
    return optimal_k, inertias, k_range

def plot_elbow_method(inertias, k_range, optimal_k):
    """
    Generates a Plotly figure for the elbow method visualization.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(k_range), y=inertias, mode='lines+markers', name='Inertia'))
    fig.add_vline(x=optimal_k, line_width=2, line_dash="dash", line_color="red",
                  annotation_text=f"Optimal k = {optimal_k}", 
                  annotation_position="top left")
    fig.update_layout(
        title="Elbow Method for Optimal k",
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Inertia (Within-cluster sum of squares)",
    )
    return fig

def run_kmeans_and_label(df, optimal_k):
    """
    Applies K-Means clustering with the optimal k and dynamically labels clusters.
    """
    features = [
        'attendance_rate_pct', 'moodle_logins_per_week',
        'avg_assignment_delay_days', 'wifi_library_late_night_hours',
        'wifi_dorm_continuous_hours', 'integrity_flag'
    ]
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)

    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    df_centroids = pd.DataFrame(centroids, columns=features)
    
    # Dynamic Cluster Labeling based on predefined characteristics of risk
    # This logic is robust and will assign labels even if k is not 3.
    
    # 'High Risk' cluster has the lowest attendance.
    high_risk_cluster_id = df_centroids['attendance_rate_pct'].idxmin()
    
    # 'Elevated Stress' cluster has the highest late-night library hours.
    # We exclude the already identified high-risk cluster from this search.
    remaining_centroids = df_centroids.drop(high_risk_cluster_id)
    elevated_stress_cluster_id = remaining_centroids['wifi_library_late_night_hours'].idxmax()

    # Create a mapping for labels
    cluster_map = {
        high_risk_cluster_id: "High Risk (Intervention Needed)",
        elevated_stress_cluster_id: "Elevated Stress (Monitoring)"
    }
    
    # Label all other clusters as 'Baseline'.
    for i in range(optimal_k):
        if i not in cluster_map:
            cluster_map[i] = "Baseline (Healthy)"

    df['Risk Cluster'] = df['cluster'].map(cluster_map)
    return df


# Main function to run the Streamlit application
def main():
    # PART 4: Streamlit UI Implementation
    st.set_page_config(page_title="SRU Early Warning Dashboard", page_icon="🛡️", layout="wide")
    st.title("Culture of Care: SRU Early Warning Dashboard 🛡️")

    # --- Data Generation and Processing ---
    student_df = generate_synthetic_data()
    
    # --- Model Training with Elbow Method ---
    features = ['attendance_rate_pct', 'moodle_logins_per_week', 'avg_assignment_delay_days', 'wifi_library_late_night_hours', 'wifi_dorm_continuous_hours', 'integrity_flag']
    X_scaled = StandardScaler().fit_transform(student_df[features])
    
    optimal_k, inertias, k_range = find_optimal_k(X_scaled)
    clustered_df = run_kmeans_and_label(student_df.copy(), optimal_k)

    # --- Sidebar Filters ---
    st.sidebar.title("Dashboard Controls")
    st.sidebar.markdown("---")
    risk_levels = clustered_df['Risk Cluster'].unique()
    selected_levels = st.sidebar.multiselect('Filter by Risk Level:', options=risk_levels, default=risk_levels)
    
    filtered_df = clustered_df[clustered_df['Risk Cluster'].isin(selected_levels)]

    # --- KPI Metrics ---
    st.markdown("### Key Performance Indicators")
    col1, col2, col3 = st.columns(3)
    total_students = filtered_df.shape[0]
    high_risk_students = filtered_df[filtered_df['Risk Cluster'] == 'High Risk (Intervention Needed)'].shape[0]
    high_risk_df = filtered_df[filtered_df['Risk Cluster'] == 'High Risk (Intervention Needed)']
    avg_attendance_risk_group = high_risk_df['attendance_rate_pct'].mean() if not high_risk_df.empty else 0
    col1.metric("Total Students Analyzed", f"{total_students}")
    col2.metric("High Risk Students Detected", f"{high_risk_students}")
    col3.metric("Avg. Attendance (Risk Group)", f"{avg_attendance_risk_group:.1f}%")
    st.markdown("---")

    # --- Tracked Variables Explained ---
    with st.expander("Tracked Variables Explained"):
        st.markdown("""
        The model uses the following behavioral variables to identify students who may need support:

        - **Attendance Rate (%)**: The student's overall attendance percentage. A sharp decline can be a leading indicator of disengagement.
        - **Moodle Logins per Week**: How often the student accesses the learning management system. Unusually high or low numbers can signal issues.
        - **Avg. Assignment Delay (days)**: The average number of days assignments are submitted late. Negative values mean early submissions. An increasing delay is a sign of struggle.
        - **Late Night Library Hours (2-6 AM)**: Hours spent connected to library WiFi during late hours. A surrogate for high-stress 'grind culture' or cramming.
        - **Continuous Dorm WiFi Hours**: Long, uninterrupted WiFi sessions in a dorm, which can be an indicator of social isolation.
        - **Integrity Flag**: Indicates a past academic integrity incident. While not a direct behavioral metric, it's a significant contextual factor.
        """)

    # --- Model Diagnostics and Visualization ---
    with st.expander("Show Model Diagnostics (Elbow Method)"):
        st.markdown("To ensure data science rigor, the K-Means algorithm was not given a fixed number of clusters. Instead, we used the 'Elbow Method' to find the optimal number of clusters ('k') from the data itself.")
        elbow_fig = plot_elbow_method(inertias, k_range, optimal_k)
        st.plotly_chart(elbow_fig, use_container_width=True)

    # --- Behavioral Cluster Visualization ---
    st.markdown("### Behavioral Cluster Analysis")
    fig = px.scatter(
        filtered_df, x='attendance_rate_pct', y='wifi_library_late_night_hours', color='Risk Cluster',
        hover_data=['hashed_student_id', 'avg_assignment_delay_days'],
        color_discrete_map={"Baseline (Healthy)": "#1f77b4", "Elevated Stress (Monitoring)": "#ff7f0e", "High Risk (Intervention Needed)": "#d62728"},
        title='Grind Culture vs. Attendance',
        labels={'attendance_rate_pct': 'Attendance Rate (%)', 'wifi_library_late_night_hours': 'Late Night Library Hours (2-6 AM)'}
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Actionable Data Table ---
    st.markdown("### Actionable Student Data")
    st.dataframe(
        filtered_df[['hashed_student_id', 'Risk Cluster', 'attendance_rate_pct', 'avg_assignment_delay_days', 'wifi_library_late_night_hours', 'wifi_dorm_continuous_hours']],
        use_container_width=True
    )
    
    # --- Future Work Section ---
    st.markdown("---")
    st.markdown("""
        #### **Future Work (V2)**
        Provided that strict ethical and privacy checks are passed, a future version could integrate
        data from **housing matching algorithms**. This may reveal social network effects and enhance the accuracy of 
        detecting social isolation, further strengthening our Culture of Care.
    """)

if __name__ == "__main__":
    main()
