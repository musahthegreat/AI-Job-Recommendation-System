from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

jobs = pd.read_csv('datasets/jobs.csv')

def recommend_jobs(user_skills, top_n=5):
    corpus = jobs['skills'].tolist() + [user_skills]
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(vectors[-1], vectors[:-1]).flatten()
    jobs_copy = jobs.copy()
    jobs_copy['match_score'] = similarities * 100
    return jobs_copy.sort_values('match_score', ascending=False).head(top_n)

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = None
    if request.method == 'POST':
        skills = request.form['skills']
        recommendations = recommend_jobs(skills).to_dict('records')
    return render_template('index.html', recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)
