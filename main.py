import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns
import gensim
from gensim import corpora

# Download necessary NLTK data (only needs to be done once)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('vader_lexicon/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Sample News Articles (Synthetic Data)
news_data = {
    'title': [
        "Tech Giant Unveils New AI Product",
        "Stock Market Soars to Record High",
        "Local Hospital Faces Funding Crisis",
        "New Study Links Diet to Heart Disease",
        "Political Debate Heats Up Over Healthcare",
        "Company Profits Surge Despite Economic Downturn",
        "AI Ethics Debate Intensifies",
        "Interest Rates Remain Unchanged",
        "Community Rallies to Support Hospital",
        "Experts Disagree on Diet Recommendations"
    ],
    'content': [
        "A major tech company has announced the release of its latest AI-powered product, promising to revolutionize the industry.",
        "The stock market reached an all-time high today, driven by strong earnings reports and investor confidence.",
        "A local hospital is struggling to stay afloat due to budget cuts and increasing patient demand.",
        "A new study suggests a strong correlation between diet and the risk of developing heart disease.",
        "The political debate over healthcare reform has intensified, with both sides presenting conflicting proposals.",
        "Despite the ongoing economic downturn, a leading company reported record profits, sparking debate about wealth inequality.",
        "The ethical implications of artificial intelligence are being debated by experts and policymakers.",
        "The central bank has decided to keep interest rates unchanged, citing concerns about inflation.",
        "The local community has launched a fundraising campaign to support the struggling hospital.",
        "Experts are divided on the optimal diet for preventing heart disease, leading to confusion among consumers."
    ],
    'source': [
        "TechNews",
        "FinanceDaily",
        "LocalNews",
        "HealthJournal",
        "PoliticsToday",
        "BusinessInsider",
        "TechReview",
        "EconomyWatch",
        "CommunityPost",
        "ScienceAlert"
    ]
}

df = pd.DataFrame(news_data)

# 1. Topic Modeling using LDA
def perform_topic_modeling(df, num_topics=3):
    # Tokenize and preprocess the text
    stop_words = nltk.corpus.stopwords.words('english')
    def preprocess(text):
        result = []
        for token in gensim.utils.simple_preprocess(text):
            if token not in stop_words and len(token) > 3:
                result.append(token)
        return result

    df['processed_content'] = df['content'].map(preprocess)

    # Create a dictionary and corpus
    dictionary = corpora.Dictionary(df['processed_content'])
    corpus = [dictionary.doc2bow(text) for text in df['processed_content']]

    # Train the LDA model
    lda_model = gensim.models.LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=15)
    return lda_model, corpus, dictionary

lda_model, corpus, dictionary = perform_topic_modeling(df)

# Assign topics to articles
def assign_topic(ldamodel, corpus):
    topic_results = []
    for i, row in enumerate(corpus):
        topic_distribution = ldamodel[row]
        topic_id = sorted(topic_distribution, key=lambda x: (x[1]), reverse=True)[0][0]
        topic_results.append(topic_id)
    return topic_results

df['topic'] = assign_topic(lda_model, corpus)

# 2. Sentiment Analysis
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    scores = analyzer.polarity_scores(text)
    return scores['compound']

df['sentiment_score'] = df['content'].apply(get_sentiment)

# 3. Analyze Sentiment Trends within Topics
topic_sentiment = df.groupby('topic')['sentiment_score'].mean()

# Print Results
print("Topic Sentiment Analysis:")
print(topic_sentiment)

# Visualize the results
plt.figure(figsize=(8, 6))
sns.barplot(x=topic_sentiment.index, y=topic_sentiment.values)
plt.title('Average Sentiment Score per Topic')
plt.xlabel('Topic')
plt.ylabel('Average Sentiment Score')
plt.show()