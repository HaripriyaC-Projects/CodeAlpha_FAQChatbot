import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

print("Chatbot program started")

faq_path = Path(__file__).with_name("faqs.json")
with faq_path.open("r", encoding="utf-8") as file:

    faqs = json.load(file)


print("Loaded", len(faqs), "FAQs")

user_question = input("Ask a question about Stranger Things: ")

faq_questions = []
for faq in faqs:
    faq_questions.append(faq["question"])

vectorizer = TfidfVectorizer(stop_words="english")

all_questions = faq_questions + [user_question]
vectors = vectorizer.fit_transform(all_questions)

similarities = cosine_similarity(vectors[-1], vectors[:-1])[0]
best_index = similarities.argmax()
best_score = similarities[best_index]

if best_score >= 0.2:
    print("Bot:", faqs[best_index]["answer"])
else:
    print("Sorry, I couldn't find a close FAQ match.")
    

    
