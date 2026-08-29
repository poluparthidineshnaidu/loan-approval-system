About the Project

CreditWise is a machine learning project that tries to answer a simple
but useful question:

"Based on an applicant's financial and personal information, is the
loan likely to be approved?"

The project uses a loan approval dataset with 1,000 applicant records.
Each record contains information such as income, age, credit score,
existing loans, savings, collateral value, loan amount, loan term,
education, employment, property area, and loan purpose.

The target column is Loan_Approved, where the notebook works with
0 for not approved and 1 for approved.

The main idea of this project is not just to train a model, but to go
through the complete machine learning workflow --- understanding the
data, cleaning it, exploring it, converting categorical information into
numbers, preparing the features, training models, and finally comparing
their performance.
Target

The prediction target is:

Loan_Approved

0 → Loan not approved

1 → Loan approved
1. Data Loading

1.The dataset is loaded into a Pandas DataFrame and basic information is
checked using:

->head()

->info()

->isnull().sum()

->describe()
2. Handling Missing Values

The notebook separates numerical and categorical columns.

For numerical columns, missing values are replaced using the mean:

SimpleImputer(strategy="mean")

For categorical columns, missing values are replaced using the most
frequent value:

SimpleImputer(strategy="most_frequent")

After this step, the notebook confirms that there are no remaining
missing values.
3. Exploratory Data Analysis

The project includes exploratory analysis to understand the data before
training the models.

One of the important checks is the distribution of the target variable.
A pie chart is used to see how many loans were approved and rejected
4. Converting Categorical Data

Machine learning models generally need numerical input, so categorical
columns are converted into numerical features.

The notebook uses One-Hot Encoding for:

Employment_Status

Marital_Status

Loan_Purpose

Property_Area

Gender

Employer_Category

The encoder uses:

OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
5. Feature Transformation

The notebook creates additional features from existing variables.

Two transformed features are created:

DTI_Ratio_sq = DTI_Ratio ** 2
Credit_Score_sq = Credit_Score ** 2

An applicant-income logarithmic transformation is also shown in the
notebook as an optional transformation:

np.log1p(Applicant_Income)

The final modelling section removes the original Credit_Score and
DTI_Ratio columns and keeps their squared versions.
6. Train-Test Split

The data is divided into training and testing sets using an 80/20 split:

train_test_split(X, y, test_size=0.2, random_state=42)

This means approximately:

80% of the data is used for training

20% is used for testing
7. Feature Scaling

The notebook uses StandardScaler before training the models:

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

Scaling is particularly useful for models such as Logistic Regression
and KNN because the input features have very different numerical ranges.
