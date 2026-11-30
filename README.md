# EDS-PROJECT

# Advanced Customer Sentiment Analysis Using Machine Learning and Transformer-Based Models

## 1. Project Overview

Customer reviews are an important source of information for understanding customer satisfaction, opinions and product experiences. Analysing a large number of reviews manually is time-consuming and difficult.

This project focuses on developing an automated Customer Sentiment Analysis system using Machine Learning and Transformer-Based Deep Learning models.

The system analyses Amazon customer reviews and classifies them into two sentiment categories:

- Positive
- Negative

Four different models are implemented and evaluated:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Optimized Support Vector Machine (SVM)
4. DistilBERT

The main objective is to compare traditional machine learning techniques with a transformer-based deep learning approach using a common dataset and evaluation metrics.

## 2. Problem Statement

Customer reviews contain valuable information about customer satisfaction and dissatisfaction. However, manually analysing a large volume of reviews requires significant time and effort.

This project addresses this problem by applying Natural Language Processing (NLP), Machine Learning and Deep Learning techniques to automatically identify the sentiment expressed in customer reviews.

It also compares different classification algorithms to understand their performance, advantages and limitations in sentiment classification.

## 3. Project Objectives

- Collect and analyse a labelled customer-review dataset.
- Perform text preprocessing and Exploratory Data Analysis (EDA).
- Convert textual reviews into numerical representations using TF-IDF.
- Develop a baseline sentiment classification model using Naive Bayes.
- Implement Logistic Regression and Support Vector Machine models.
- Optimize SVM using hyperparameter tuning.
- Implement a transformer-based sentiment classifier using DistilBERT.
- Evaluate all models using common classification metrics.
- Compare traditional machine learning models with transformer-based approaches.
- Analyse incorrectly classified reviews to understand model limitations.

## 4. Dataset Description

### 4.1 Dataset Source

The project uses the Cleanlab Amazon Reviews dataset, obtained from Hugging Face.

**Original Dataset Source:**  
https://huggingface.co/datasets/Cleanlab/amazon-reviews

### 4.2 Dataset Collection and Modification

The original Amazon Reviews dataset was downloaded from Hugging Face.

After downloading the dataset, we inspected and modified the data using Microsoft Excel to prepare it for our project.

The modified datasets were saved in CSV (Comma-Separated Values) format and used for further analysis and model development.

The project uses two CSV files:

- `train.csv` – Training dataset containing 5,000 customer reviews.
- `test.csv` – Testing dataset containing 1,000 customer reviews.

**Dataset file format:** CSV (`.csv`)

### 4.3 Dataset Details

| Dataset Property | Training Dataset | Testing Dataset |
|---|---:|---:|
| Total Reviews | 5,000 | 1,000 |
| Positive Reviews | 3,092 | 553 |
| Negative Reviews | 1,908 | 447 |
| Number of Columns | 2 | 2 |

### 4.4 Dataset Columns

Both CSV files contain the following columns:

- `review_text`: Contains the actual customer review.
- `label`: Indicates the sentiment category, either positive or negative.

### 4.5 Dataset Distribution

The training dataset contains approximately 61.8% positive reviews and 38.2% negative reviews.

The testing dataset contains approximately 55.3% positive reviews and 44.7% negative reviews.

Since the dataset contains more positive reviews than negative reviews, we consider negative-class recall and macro F1-score along with accuracy during model evaluation.

## 5. Data Collection and Loading

The training and testing datasets are obtained from the Cleanlab Amazon Reviews dataset hosted on Hugging Face.

The following steps are performed:

1. Download the original dataset from Hugging Face.
2. Inspect and modify the dataset using Microsoft Excel.
3. Save the modified training and testing datasets as CSV files.
4. Load both CSV files using the Pandas library.
5. Inspect dataset dimensions and column names.
6. Display sample customer reviews.

The CSV files are used throughout the project for data analysis and model development.

## 6. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the structure, distribution and quality of the dataset.

### 6.1 Dataset Inspection

- Loading training and testing datasets.
- Checking dataset dimensions.
- Inspecting column names.
- Displaying sample customer reviews.

### 6.2 Sentiment Distribution Analysis

The number of positive and negative reviews is calculated using sentiment labels.

A bar chart is generated to visualize the sentiment distribution in the training dataset.

### 6.3 Missing Value Analysis

Missing values are checked in both training and testing datasets.

**Result:** No missing values were found.

### 6.4 Duplicate Review Analysis

Duplicate reviews are checked within the training dataset, within the testing dataset and between the two datasets.

**Result:** No duplicate reviews or overlap between the training and testing datasets were found.

### 6.5 Review Length Analysis

The length of customer reviews is calculated in terms of characters.

- Total reviews analysed: 5,000
- Average review length: Approximately 92.52 characters
- Minimum review length: 9 characters
- Maximum review length: 179 characters

A histogram is generated to understand the distribution of review lengths.

### 6.6 Sample Review Analysis

Sample positive and negative reviews are displayed to understand the difference between the two sentiment categories.

## 7. Methodology

The project follows a common experimental setup to ensure a fair comparison between the four classification models.

### 7.1 Text Preprocessing

The customer reviews undergo text preprocessing to prepare the text for machine learning.

The processed review text is used as input for the traditional machine learning models.

### 7.2 TF-IDF Feature Extraction

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It converts textual reviews into numerical feature representations.

The project uses the following configuration:

- Vectorizer: `TfidfVectorizer`
- Maximum features: 5,000
- N-gram range: (1, 2)

Unigrams represent individual words, while bigrams represent two-word combinations.

For example:

- "good"
- "not good"
- "waste money"

The vectorizer is fitted using the training data and then applied to the testing data to avoid test-data leakage.

### 7.3 Common Experimental Setup

Naive Bayes, Logistic Regression and SVM use the same preprocessed text and shared TF-IDF features.

DistilBERT uses its own pretrained tokenizer and contextual text representations.

All four models are evaluated using the same testing dataset containing 1,000 reviews.

## 8. Machine Learning Models

### 8.1 Multinomial Naive Bayes

Multinomial Naive Bayes is used as the baseline classification model.

It is based on Bayes' theorem and estimates the probability of a review belonging to a particular sentiment category.

The model uses the common TF-IDF feature representation.

**Configuration:**
- Algorithm: Multinomial Naive Bayes
- Smoothing parameter: alpha = 1

**Performance:**
- Accuracy: 89.60%
- Weighted Precision: 91.17%
- Weighted Recall: 89.60%
- Weighted F1-score: 89.37%
- Macro F1-score: 89.13%
- Negative Recall: 76.96%
- ROC-AUC: 99.45%

### 8.2 Logistic Regression

Logistic Regression is implemented as a traditional machine learning classification model.

It learns feature weights from the TF-IDF representation and predicts whether a customer review is positive or negative.

**Performance:**
- Accuracy: 91.00%
- Weighted Precision: 92.20%
- Weighted Recall: 91.00%
- Weighted F1-score: 90.84%
- Macro F1-score: 90.65%
- Negative Recall: 80.09%
- ROC-AUC: 99.42%

### 8.3 Support Vector Machine (SVM)

Support Vector Machine is implemented to classify customer reviews by identifying a decision boundary between positive and negative sentiment classes.

Different kernels are evaluated, including:

- Linear
- RBF
- Polynomial
- Sigmoid

Hyperparameter tuning is performed using GridSearchCV and cross-validation.

The optimized SVM is evaluated using the common testing dataset.

**Performance:**
- Accuracy: 96.00%
- Weighted Precision: 96.07%
- Weighted Recall: 96.00%
- Weighted F1-score: 95.99%
- Macro F1-score: 95.93%
- Negative Recall: 93.06%
- ROC-AUC: 99.41%

### 8.4 DistilBERT

DistilBERT is a transformer-based language model used for deep learning-based sentiment classification.

Unlike traditional machine learning models that use TF-IDF features, DistilBERT uses a pretrained tokenizer and contextual text representations.

The model is fine-tuned using the Amazon Reviews training dataset and evaluated using the same testing dataset.

**Performance:**
- Accuracy: 97.20%
- Precision: 97.22%
- Recall: 97.20%
- Weighted F1-score: 97.20%
- Macro F1-score: 97.16%
- Negative Recall: 95.53%
- ROC-AUC: 99.65%
- Training Time: 172.36 seconds

## 9. Model Evaluation Metrics

All four models are evaluated using common performance metrics.

### Accuracy
Measures the percentage of correctly classified reviews.

### Precision
Measures how many reviews predicted as a particular class actually belong to that class.

### Recall
Measures how many actual reviews belonging to a class are correctly identified.

### F1-score
Balances precision and recall.

### Weighted F1-score
Calculates the average F1-score while considering the number of samples in each class.

### Macro F1-score
Calculates the average F1-score by giving equal importance to both sentiment classes.

### Negative Recall
Measures how effectively the model identifies negative customer reviews.

### ROC-AUC
Measures how well the model distinguishes between positive and negative reviews across different classification thresholds.

## 10. Model Performance Comparison

All four models are evaluated using the same test dataset containing 1,000 customer reviews.

| Model | Accuracy | Precision | Weighted F1 | Macro F1 | Negative Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 89.60% | 91.17% | 89.37% | 89.13% | 76.96% | 99.45% |
| Logistic Regression | 91.00% | 92.20% | 90.84% | 90.65% | 80.09% | 99.42% |
| Optimized SVM | 96.00% | 96.07% | 95.99% | 95.93% | 93.06% | 99.41% |
| DistilBERT | 97.20% | 97.22% | 97.20% | 97.16% | 95.53% | 99.65% |

### Results Discussion

- Naive Bayes provides the baseline performance.
- Logistic Regression improves on the baseline accuracy.
- Optimized SVM demonstrates strong classification performance and improved negative recall.
- DistilBERT achieves the highest accuracy, weighted F1-score, macro F1-score and ROC-AUC.

Overall, DistilBERT achieves the best performance among the four evaluated models.

## 11. Error Analysis

Misclassified reviews are examined to understand the limitations of sentiment classification.

The analysis includes:

- Reviews predicted with the wrong sentiment.
- Ambiguous expressions.
- Negation and contrast in sentences.
- Mixed customer opinions.
- Potentially noisy or incorrect dataset labels.

This analysis helps identify cases where sentiment classification is difficult.

## 12. Technologies and Tools Used

### Programming Language
- Python

### Development Environment
- Google Colab
- Jupyter Notebook

### Data Handling and Analysis
- Pandas
- NumPy
- Requests
- Microsoft Excel

### Visualization
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn

### Deep Learning and NLP
- PyTorch
- Hugging Face Transformers

### Version Control
- Git
- GitHub

## 13. Project Execution Instructions

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/advanced-customer-sentiment-analysis.git
```

### Step 2: Open the Project Folder

```bash
cd advanced-customer-sentiment-analysis
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn requests torch transformers
```

### Step 4: Open the Notebook

Open the Jupyter Notebook or upload the notebook to Google Colab.

### Step 5: Download or Load the Dataset

Use the dataset download and loading cells in the notebook to obtain or load `train.csv` and `test.csv`.

### Step 6: Execute the Notebook

Run the notebook cells in sequence to perform data analysis, preprocessing, feature extraction, model training and evaluation.

**Note:** DistilBERT fine-tuning may require additional computational resources. A Google Colab GPU runtime is recommended for this stage.

## 14. Project Repository Structure

```text
advanced-customer-sentiment-analysis/
│
├── README.md
│
├── notebooks/
│   └── EDS_Customer_Sentiment_Analysis.ipynb
│
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   └── dataset_source.md
│
├── report/
│   └── Final_Project_Report.pdf
│
├── results/
│   └── graphs_and_results/
│
├── demo/
│   └── project_demo_link.txt
│
└── requirements.txt
```

## 15. Limitations

- The current dataset contains only positive and negative sentiment labels.
- Neutral sentiment classification is not implemented in the current dataset.
- Traditional TF-IDF-based models do not fully capture word order and contextual relationships.
- Some dataset labels may be noisy or incorrect.
- Ambiguous, sarcastic and mixed-opinion reviews may be difficult to classify accurately.

## 16. Future Enhancements

- Extend the dataset to include neutral sentiment.
- Explore aspect-based sentiment analysis.
- Evaluate additional transformer-based models.
- Improve handling of sarcasm, negation and mixed opinions.
- Test the system on larger and more diverse customer-review datasets.
- Develop a user-friendly interface for entering reviews and displaying sentiment predictions.

## 17. Project Demonstration Video

The project demonstration video explains the problem statement, dataset, methodology, model implementation, evaluation results and overall findings.

**Demo Video:** Add the YouTube or Google Drive video link here after uploading the final group demonstration.

## 18. Project Notebook

The complete implementation is available in Google Colab:

[Open Customer Sentiment Analysis Notebook](https://colab.research.google.com/drive/1-eQZISRUPHuVZoH7MxW-Cb4Ypf1cJyY2)

## 19. Team Members and Contributions

| Member | Contribution |
|---|---|
| Member 1 | Research, dataset collection, exploratory data analysis and Naive Bayes |
| Member 2 | Text preprocessing, TF-IDF, Logistic Regression and visualizations |
| Member 3 | Support Vector Machine, hyperparameter tuning and error analysis |
| Member 4 | Deep learning, DistilBERT and final integration |

All team members contribute to project discussions, testing, documentation and the final presentation.

## 20. Conclusion

This project demonstrates the application of traditional machine learning and transformer-based deep learning techniques for automated customer sentiment classification.

Four models were developed and evaluated using a common dataset and testing setup.

The results show that DistilBERT achieved the highest accuracy of 97.20%, while the optimized SVM also demonstrated strong performance with 96.00% accuracy.

The project highlights the strengths and limitations of different sentiment classification approaches and demonstrates how automated sentiment analysis can help interpret customer feedback.

---

**Project Title:** Advanced Customer Sentiment Analysis Using Machine Learning and Transformer-Based Models

**Dataset:** Cleanlab Amazon Reviews

**Dataset Source:** Hugging Face

**Dataset Format:** CSV

**Development Platform:** Google Colab

**Repository Platform:** GitHub
