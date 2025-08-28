import pandas as pd  # For handling data in tables (DataFrames)
from sklearn.model_selection import train_test_split  # To split data into training/testing sets
from sklearn.feature_extraction.text import CountVectorizer  # To convert text messages into numeric word counts
from sklearn.naive_bayes import MultinomialNB  # Naive Bayes classifier for text classification
from sklearn.metrics import accuracy_score  # To measure how accurate the model is

# Example dataset - replace with url if you have one
data = {
    'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'ham', 'spam', 'spam',
              'ham', 'spam', 'ham', 'ham', 'spam', 'spam', 'ham', 'ham', 'spam', 'ham'],
    'message': [
        "Hey, are we still on for tonight?",
        "WINNER!! You have won a $1000 Walmart gift card. Go to http://bit.ly/12345",
        "Can you call me later?",
        "Free entry in 2 a weekly competition to win FA Cup final tickets. Text WIN to 80086",
        "Don't forget to bring the documents.",
        "You have been selected for a chance to get a free iPhone. Reply YES to claim.",
        "How's your day going?",
        "Let's catch up over coffee tomorrow.",
        "URGENT! Your account has been compromised. Visit http://scam.com now!",
        "Congratulations! You've won a free cruise to Bahamas! Reply CLAIM to claim now.",
        "Are you coming to the party?",
        "Get cheap meds online now! Visit medstore.com",
        "I'll be late to the meeting.",
        "Happy birthday! Hope you have a great day!",
        "You have won $5000 cash. Text CLAIM to 12345",
        "Call this number now to claim your prize: 1800123456",
        "Can you send me the report?",
        "Meeting rescheduled to 3 PM.",
        "Earn $1000 per day from home! Visit easycash.com",
        "See you at the gym later."
    ]
}

# Create a DataFrame from the data dictionary
df = pd.DataFrame(data)

# Separate input features (X) and labels (y)
X = df['message']  # The SMS message texts
y = df['label']    # The labels indicating 'spam' or 'ham'

# Split data into training and testing sets
# Training set (80%) used to teach the model
# Testing set (20%) used to check how well the model learned
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% test data
    random_state=42       # Fixed seed for reproducibility
)

# Vectorize the text
vectorizer = CountVectorizer()  # Create the vectorizer object
X_train_vec = vectorizer.fit_transform(X_train)  # Learn vocabulary from training data and transform it into vectors
X_test_vec = vectorizer.transform(X_test)        # Transform test data into vectors using the same vocabulary

# Initialize the Naive Bayes classifier
model = MultinomialNB()
# Train the model using the vectorized training data and corresponding labels
model.fit(X_train_vec, y_train)

# Predict labels on the training data (to check how well it learned)
y_train_pred = model.predict(X_train_vec)
print(f"Training accuracy: {accuracy_score(y_train, y_train_pred) * 100:.2f}%")

# Predict labels on the unseen test data
y_pred = model.predict(X_test_vec)
print(f"Test accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Show one example test message with its predicted and actual label
print("Test message:", X_test.values[0])
print("Predicted label:", y_pred[0])
print("Actual label:", y_test.values[0])


