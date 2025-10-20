import streamlit as st
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import plotly.express as px
from careers_data import (
    career_skills,
    career_universities,
    career_institutes,
    career_companies,
    career_jobs,
    explanations
)

# -------------------------------------
# 1. Dataset of careers
# -------------------------------------
career_dataset = {
    "Software Engineer": "Designs and builds software, solves technical problems, and works with programming languages like Python, Java, or C++.",
    "Data Scientist": "Analyzes data, builds machine learning models, and uncovers insights using Python, statistics, and visualization tools.",
    "AI Engineer": "Creates artificial intelligence systems using deep learning, neural networks, and machine learning algorithms.",
    "UI/UX Designer": "Designs user interfaces and experiences, focusing on usability, wireframes, and prototyping using tools like Figma.",
    "Graphic Designer": "Creates visual content using tools like Photoshop and Illustrator for branding, logos, and digital design.",
    "Product Designer": "Combines creativity and user research to design functional, appealing products and prototypes.",
    "Fashion Designer": "Designs clothing, styles, and accessories using creativity and trend analysis.",
    "Model": "Works in fashion, photoshoots, and brand representation, showcasing garments and style.",
    "Digital Marketer": "Promotes brands through social media, SEO, ads, and content marketing strategies.",
    "Business Analyst": "Analyzes processes, data, and market trends to help organizations make data-driven business decisions.",
    "Teacher": "Educates and guides students, prepares lessons, and supports learning and curiosity.",
    "Doctor": "Diagnoses and treats patients, provides healthcare advice, and promotes well-being.",
    "Writer": "Creates written content for books, blogs, or media — skilled in storytelling and creativity.",
    "Psychologist": "Studies behavior and emotions, helps people through counseling and therapy.",
    "Entrepreneur": "Builds and manages startups, innovates new ideas, and leads teams toward success."
}

# -------------------------------------
# 2. Enrichment
# -------------------------------------
def enrich_input(user_input):
    text = user_input.lower()
    extra = ""
    mapping = {
        ("teach", "student", "learn", "mentor", "guide"): "education teaching school mentoring tutoring classroom learning",
        ("help", "support", "care", "therapy", "listen"): "counseling empathy mental health social work psychologist",
        ("fashion", "style", "clothes", "model", "design"): "fashion creativity garments textile modeling",
        ("code", "programming", "software", "python", "java"): "technology development backend frontend app engineering",
        ("data", "numbers", "analyze", "machine learning", "ai"): "data science analytics visualization statistics",
        ("business", "startup", "manage", "plan", "strategy"): "entrepreneur management leadership finance marketing",
        ("health", "medicine", "doctor", "nurse", "patient"): "healthcare surgery hospital therapy wellbeing",
        ("art", "draw", "paint", "creative", "design"): "graphic designer artist creativity photoshop illustration"
    }
    for keys, value in mapping.items():
        if any(word in text for word in keys):
            extra += " " + value
    return user_input + " " + extra

# -------------------------------------
# 3. Load model
# -------------------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
career_names = list(career_dataset.keys())
career_texts = list(career_dataset.values())
career_embeddings = model.encode(career_texts, convert_to_tensor=True)

# -------------------------------------
# 4. Recommendation function
# -------------------------------------
def smart_recommendation(user_input, top_n=3):
    user_input = enrich_input(user_input)
    user_embedding = model.encode(user_input, convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(user_embedding, career_embeddings)
    top_indices = similarity[0].argsort(descending=True)[:top_n]
    return [(career_names[i], round(float(similarity[0][i]) * 100, 2)) for i in top_indices]

# -------------------------------------
# 5. Career mapping for missing details
# -------------------------------------
career_mapping = {
    "Software Engineer": "Engineer",
    "Data Scientist": "Engineer",
    "AI Engineer": "Engineer",
    "UI/UX Designer": "Engineer",
    "Graphic Designer": "Engineer",
    "Product Designer": "Engineer",
    "Fashion Designer": "Entrepreneur",
    "Model": "Entrepreneur",
    "Digital Marketer": "Entrepreneur",
    "Business Analyst": "Entrepreneur",
    "Writer": "Psychologist"
}

# -------------------------------------
# 6. Streamlit interface
# -------------------------------------
st.set_page_config(page_title="AI Career Path Recommender", layout="wide")
st.title("AI Career Path Recommender")
st.write("Describe your interests or strengths, and receive intelligent career recommendations!")

user_input = st.text_area("Your Interests:", placeholder="e.g., I enjoy helping people and solving problems")

if st.button("Recommend Career"):
    if not user_input.strip():
        st.warning("Please enter something about your interests.")
    else:
        results = smart_recommendation(user_input)
        cols = st.columns(len(results))  # Display recommendations in columns

        for i, (career, score) in enumerate(results):
            with cols[i]:
                st.subheader(f"{career}")
                st.progress(min(int(score), 100), text=f"Confidence: {score}%")
                
                with st.expander("View Details"):
                    has_content = False  # Track if any content is displayed

                    # Map to existing career if needed
                    mapped_career = career_mapping.get(career, career)

                    # Explanation
                    if mapped_career in explanations:
                        st.info(explanations[mapped_career])
                        has_content = True

                    # Skills
                    # Skills
                    if mapped_career in career_skills:
                       st.write("**Skills:**")
                       df_skills = pd.DataFrame({"Skill": career_skills[mapped_career], "Importance": [1]*len(career_skills[mapped_career])})
                       fig = px.bar(df_skills, x="Skill", y="Importance", text="Skill")
                       fig.update_layout(yaxis_visible=False, showlegend=False)
                       st.plotly_chart(fig, use_container_width=True, key=f"skills_{career}_{i}")  # <- added unique key
                    has_content = True


                    # Universities
                    if mapped_career in career_universities:
                        st.write("**Universities:**", ", ".join(career_universities[mapped_career]))
                        has_content = True

                    # Courses / Institutes
                    if mapped_career in career_institutes:
                        st.write("**Courses:**", ", ".join(career_institutes[mapped_career]))
                        has_content = True

                    # Companies
                    if mapped_career in career_companies:
                        st.write("**Companies:**", ", ".join(career_companies[mapped_career]))
                        has_content = True

                    # Job Titles
                    if mapped_career in career_jobs:
                        st.write("**Job Titles:**", ", ".join(career_jobs[mapped_career]))
                        has_content = True

                    # Fallback
                    if not has_content:
                        st.write("No additional details available for this career yet.")
