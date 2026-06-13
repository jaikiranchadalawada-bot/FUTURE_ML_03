import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Job Description
job_description = """
Python Machine Learning Pandas Scikit-learn SQL
"""

# Load resumes
data = pd.read_csv("resumes.csv")

# TF-IDF
vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(
    [job_description] + data["Resume"].tolist()
)

# Similarity scores
scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

data["Score"] = scores * 100

# Rank candidates
ranked = data.sort_values(by="Score", ascending=False)

print("\nCandidate Ranking:\n")
print(ranked[["Name", "Score"]])

# Skill Gap
required_skills = ["Python","Machine","Learning","SQL"]

for index,row in ranked.iterrows():
    resume_text = row["Resume"].lower()

    missing = [
        skill for skill in required_skills
        if skill.lower() not in resume_text
    ]

    print("\nCandidate:", row["Name"])
    print("Missing Skills:", missing)