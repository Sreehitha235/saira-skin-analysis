"""
SAIRA — Streamlit UI
====================
The premium frontend for the SAIRA system. Communicates with the FastAPI 
backend to process uploaded selfies and displays the resulting skin profile
and personalized routines in a beautiful, dynamic layout.

Part of the SAIRA system (Phase 9).
"""

import streamlit as st
import requests
import json
from io import BytesIO
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="SAIRA | AI Skincare Agent",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium UI ---
st.markdown("""
<style>
    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #1E293B;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Headers */
    h1 {
        font-weight: 800 !important;
        background: -webkit-linear-gradient(45deg, #7C3AED, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    h2, h3 {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    
    /* Product Cards */
    .product-card {
        background: linear-gradient(145deg, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .product-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2), 0 4px 6px -2px rgba(0, 0, 0, 0.1);
        border-color: #7C3AED;
    }
    .brand-name {
        font-size: 0.9rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }
    .product-name {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 12px;
    }
    .explanation {
        font-size: 0.95rem;
        color: #CBD5E1;
        line-height: 1.5;
        border-left: 3px solid #7C3AED;
        padding-left: 12px;
    }
    
    /* Routine Badges */
    .routine-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .am-badge {
        background-color: rgba(245, 158, 11, 0.1);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.2);
    }
    .pm-badge {
        background-color: rgba(124, 58, 237, 0.1);
        color: #C4B5FD;
        border: 1px solid rgba(124, 58, 237, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- API Configuration ---
# In a real setup, this would be loaded from env vars
API_URL = "http://localhost:8000/analyze"

def display_product(product: dict, is_am: bool, step: int):
    """Renders a single product card."""
    badge_class = "am-badge" if is_am else "pm-badge"
    badge_text = f"Step {step} • AM" if is_am else f"Step {step} • PM"
    
    st.markdown(f"""
    <div class="product-card">
        <div class="routine-badge {badge_class}">{badge_text}</div>
        <div class="brand-name">{product.get('brand_name', 'Unknown Brand')}</div>
        <div class="product-name">{product.get('product_name', 'Skincare Product')}</div>
        <div class="explanation">{product.get('explanation', 'Recommended for your routine.')}</div>
    </div>
    """, unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.title("✨ SAIRA")
    st.markdown("### Skin Analysis & Intelligent Recommendation Agent")
    st.markdown("---")
    
    st.markdown("### Your Profile")
    skin_type = st.selectbox(
        "Self-Reported Skin Type",
        options=["Normal", "Dry", "Oily", "Combination", "Sensitive"],
        index=0,
        help="Our model predicts severities, but we rely on you for your baseline skin type."
    )
    
    st.markdown("---")
    st.markdown("### Upload Selfie")
    uploaded_file = st.file_uploader(
        "Take a clear, well-lit photo of your face without makeup.",
        type=["jpg", "jpeg", "png"]
    )
    
    analyze_btn = st.button("Analyze My Skin", type="primary", use_container_width=True)

# --- Main Content ---
if not uploaded_file:
    # Landing View
    st.markdown("<h1 style='text-align: center; margin-top: 10vh; font-size: 4rem;'>Meet SAIRA.</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #94A3B8 !important; margin-bottom: 50px;'>Research-Grade AI Skincare Recommendations</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📸 1. Upload")
        st.write("Upload a makeup-free selfie. Our EfficientNet-B3 model analyzes millions of pixels to detect your specific skin concerns.")
    with col2:
        st.markdown("### 🧠 2. Analyze")
        st.write("SAIRA cross-references your concerns against a 150+ ingredient knowledge base to find exactly what your skin needs.")
    with col3:
        st.markdown("### ✨ 3. Routine")
        st.write("Our Agentic AI builds a safe, conflict-free AM/PM routine using real products from Sephora's inventory.")

elif uploaded_file and not analyze_btn:
    st.image(uploaded_file, caption="Ready for analysis", use_column_width=True)
    st.info("Click 'Analyze My Skin' in the sidebar to begin.")

elif analyze_btn and uploaded_file:
    # Create two columns: left for image, right for analysis
    img_col, results_col = st.columns([1, 2])
    
    with img_col:
        st.image(uploaded_file, caption="Analyzing...", use_column_width=True)
        
    with results_col:
        # Show loading state
        with st.status("Initializing SAIRA Agentic Pipeline...", expanded=True) as status:
            st.write("📤 Uploading image to API...")
            time.sleep(0.5) # Artificial delay for UI feel
            
            try:
                # Prepare payload
                files = {"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {"skin_type": skin_type}
                
                st.write("🧠 Running EfficientNet-B3 Multi-Task inference...")
                response = requests.post(API_URL, files=files, data=data)
                
                if response.status_code == 200:
                    st.write("🔍 Searching Sephora product inventory...")
                    st.write("🛡️ Vetting ingredients for conflicts and safety...")
                    st.write("📝 Orchestrating AM/PM routine steps...")
                    result = response.json()
                    status.update(label="Analysis Complete!", state="complete", expanded=False)
                else:
                    err_msg = response.json().get("detail", "Unknown API Error")
                    status.update(label=f"Analysis Failed: {err_msg}", state="error", expanded=True)
                    st.stop()
                    
            except requests.exceptions.ConnectionError:
                status.update(label="API Connection Error", state="error", expanded=True)
                st.error("Could not connect to the FastAPI backend. Ensure it is running on port 8000.")
                st.stop()

        # Display Results
        if result.get("status") == "success":
            profile = result["profile"]
            recs = result["recommendations"]
            
            # --- 1. Skin Profile Metrics ---
            st.markdown("### Detected Skin Profile")
            m1, m2, m3, m4 = st.columns(4)
            
            # Helper to pick color based on level
            def get_color(level):
                return "🔴" if level == "High" else "🟡" if level == "Moderate" else "🟢"
            
            m1.metric("Acne", f"{get_color(profile['acne']['level'])} {profile['acne']['level']}", f"{profile['acne']['score']} confidence")
            m2.metric("Pigmentation", f"{get_color(profile['pigmentation']['level'])} {profile['pigmentation']['level']}", f"{profile['pigmentation']['score']} conf")
            m3.metric("Redness", f"{get_color(profile['redness']['level'])} {profile['redness']['level']}", f"{profile['redness']['score']} conf")
            m4.metric("Wrinkles", f"{get_color(profile['wrinkles']['level'])} {profile['wrinkles']['level']}", f"{profile['wrinkles']['score']} conf")
            
            st.markdown("---")
            
            # --- 2. Summary & Warnings ---
            st.markdown(f"**Overall Strategy:** {result['summary']}")
            
            if recs.get("warnings"):
                for w in recs["warnings"]:
                    st.warning(w)
                    
            st.markdown("---")
            
            # --- 3. Routines ---
            am_col, pm_col = st.columns(2)
            
            with am_col:
                st.markdown("### ☀️ Morning Routine")
                if not recs["am_routine"]:
                    st.info("No AM routine recommended based on your profile.")
                else:
                    for i, prod in enumerate(recs["am_routine"], 1):
                        display_product(prod, is_am=True, step=i)
                        
            with pm_col:
                st.markdown("### 🌙 Evening Routine")
                if not recs["pm_routine"]:
                    st.info("No PM routine recommended based on your profile.")
                else:
                    for i, prod in enumerate(recs["pm_routine"], 1):
                        display_product(prod, is_am=False, step=i)
