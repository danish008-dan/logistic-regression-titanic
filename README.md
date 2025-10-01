Titanic Survival Prediction – Logistic Regression

This project applies Logistic Regression to the classic Titanic dataset
 to predict passenger survival based on features such as age, class, gender, and embarkation port.

It demonstrates data cleaning, feature engineering, model training, and evaluation using Python, Pandas, Matplotlib, Seaborn, and Scikit-learn.

📂 Project Structure
├── titanic_train (1) (3).csv     # Dataset (training data)
├── logistic_regression_titanic.py # Main Python script
└── README.md                     # Project documentation

⚙️ Requirements

Make sure you have the following Python libraries installed:

pip install numpy pandas matplotlib seaborn scikit-learn

📝 Steps in the Project

Load the dataset

Titanic training dataset (titanic_train (1) (3).csv) is read into Pandas.

Exploratory Data Analysis (EDA)

Inspected missing values.

Visualized null values using a heatmap.

Data Cleaning & Preprocessing

Missing Age values imputed based on Pclass.

Dropped Cabin (too many missing values) and Ticket, Name, PassengerId.

Handled categorical variables (Sex, Embarked) using dummy encoding.

Feature Engineering

Final dataset prepared with numerical features only.

Model Training

Split into train (70%) and test (30%) sets.

Trained a Logistic Regression model (sklearn.linear_model.LogisticRegression).

Evaluation

Accuracy Score

Confusion Matrix (with heatmap visualization)

Classification Report (Precision, Recall, F1-score)

Example Prediction

Predicted survival probability for a sample passenger.

📊 Results

Accuracy: ~79–80% (depending on random split)

Confusion Matrix & Classification Report show balanced performance across classes.

The model successfully learns that survival was strongly influenced by:

Gender (female passengers had higher survival chances)

Class (1st class passengers survived more often)

▶️ How to Run

Clone the repository:

git clone https://github.com/your-username/titanic-logistic-regression.git
cd titanic-logistic-regression


Run the script:

python logistic_regression_titanic.py


View outputs in the terminal and confusion matrix plots.

📌 Future Improvements

Hyperparameter tuning (e.g., regularization, solvers).

Try other models (Random Forest, XGBoost).

Deploy as a simple web app using Flask/Streamlit.
