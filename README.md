Multi-Class-Classification-IBM-AI-Engineer

#  Multi-Class Classification: Obesity Risk Prediction

[[Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[[Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0-orange.svg)](https://scikit-learn.org/)
[[IBM AI Engineer](https://img.shields.io/badge/Course-IBM%20AI%20Engineer%20Certificate-green.svg)]
(https://www.coursera.org/professional-certificates/ibm-ai-engineer)

Project Overview
This project implements Multi-Class Classification to predict an individual's obesity level based on their eating habits and physical condition. While standard Logistic Regression is inherently a binary classifier, this project demonstrates how to extend it to handle multiple classes using One-vs-All (OvA) and One-vs-One (OvO) strategies. 

Additionally, the project features a fully automated Machine Learning Pipeline function, demonstrating best practices in reproducible and modular code design.

Dataset
The analysis utilizes the Obesity Risk Prediction Dataset from the UCI Machine Learning Repository.
Samples: 2,111 records
Features: 17 attributes (including Gender, Age, Height, Weight, family history, and dietary habits).
Target Variable: `NObeyesdad` (Categorical, 7 classes ranging from Insufficient Weight to Obesity Type III).

Methodology
The project follows a rigorous, end-to-end machine learning workflow:

1. Exploratory Data Analysis (EDA): Analyzed the distribution of the target variable to ensure class balance.
2. Data Preprocessing: 
   Applied `StandardScaler` to normalize continuous variables (Age, Height, Weight, etc.).
   Applied `OneHotEncoder` to convert categorical variables (Gender, MTRANS, CAEC, etc.) into numerical dummy variables.
   Label-encoded the target variable into integer classes (0-6).
3. Multi-Class Modeling: 
   Implemented One-vs-All (OvA) using `OneVsRestClassifier`.
   Implemented One-vs-One (OvO) using `OneVsOneClassifier`.
4. Pipeline Automation: Developed a custom Python function (`obesity_risk_pipeline`) to encapsulate the entire preprocessing, training, and   evaluation workflow into a single, reusable block of code.

Results & Evaluation

The models were evaluated based on Accuracy on a held-out test set (20% of the data).

| Strategy | Number of Models Trained | Accuracy Score |
| One-vs-All (OvA) | 7 | 76.12% |
| One-vs-One (OvO) | 21 | 76.59% |

Key Insights
OvO vs OvA Trade-off: The One-vs-One (OvO) strategy yielded a slightly higher accuracy (76.59% vs 76.12%). Because OvO forces each binary classifier to focus strictly on the subtle differences between just two specific obesity levels, it can capture finer nuances. However, this comes at the computational cost of training 21 models instead of 7.
The Power of Pipelines: By wrapping the workflow in the `obesity_risk_pipeline` function, the model can be rapidly retrained and evaluated with different test sizes (e.g., 10% vs 30% test splits) with a single line of code, drastically speeding up the experimentation phase.

Technologies Used
Python 3.14.5
Pandas & NumPy: Data manipulation, array reshaping, and statistical analysis.
Scikit-Learn: 
Preprocessing (`StandardScaler`, `OneHotEncoder`)
Multi-class wrappers (`OneVsRestClassifier`, `OneVsOneClassifier`)
Model evaluation (`accuracy_score`)
Matplotlib & Seaborn: Data visualization and distribution plotting.

Further Explanation: Explanation of the Exercise: Multi-Class Obesity Prediction
The Goal: 
Standard Logistic Regression only knows how to answer "Yes" or "No" (Binary Classification). But in the real world, we often have more than two categories. In this exercise, the goal was to predict a person's Obesity Level (NObeyesdad), which has 7 distinct categories (ranging from "Insufficient Weight" to "Obesity Type III").

The Challenge:
Since the base Logistic Regression algorithm is strictly binary, we had to use "wrapper" strategies to trick it into handling 7 classes. I tested two different strategies:

1. One-vs-All (OvA) / One-vs-Rest: 
        How it works: The algorithm trains 7 separate models.
             Model 1 asks: "Is this Obesity Type 1, or NOT?"
             Model 2 asks: "Is this Obesity  Type 2, or NOT?" and so on. 
        The Result: 76.12% Accuracy. It's efficient because it only trains N models (where N is the number of classes).
   
2. One-vs-One (OvO):
        How it works: The algorithm trains a model for every possible pair of classes.
            Model 1 compares Type 1 vs Type 2.
            Model 2 compares Type 1 vs Type 3, etc.
   For 7 classes, it trains 21 separate models (7×(7-1)/2 = 21).
   The final prediction is decided by a "majority vote" among all the models.
   The Result: 76.59% Accuracy. It was slightly more accurate than the first strategy because each model only had to focus on distinguishing between two specific classes, but it required training 3 times as many models!

The Pipeline Automation:
At the end of my notebook, I wrote a custom function (obesity_risk_pipeline). Instead of writing messy, repetitive code, I encapsulated encapsulated the entire workflow (loading data → scaling → encoding → splitting → training → evaluating) into a single, reusable function.


Course Participant/Code Executor: Obinna Nwosu C, Author: Jeff Grossman, Other Contributor(s): Abhishek Gagneja, © IBM Corporation. All rights reserved.
