# Car Purchase Amount Predictions Using ANNs

## Project Overview

This project develops an **Artificial Neural Network (ANN)** model to predict the total dollar amount that customers are willing to pay for a car based on their personal and financial attributes. It's designed for car salespeople to estimate customer purchase capacity.

## Problem Statement

Given customer attributes, predict the car purchase amount a customer is willing to spend. The model learns patterns from historical customer data to make predictions on new customers.

## Input Features

The model accepts the following customer attributes as input:
- **Gender** (encoded)
- **Age**
- **Annual Salary**
- **Credit Card Debt**
- **Net Worth**

## Output

- **Car Purchase Amount** (predicted in dollars)

## Dataset

- **File**: `Car_Purchasing_Data.csv`
- **Encoding**: ISO-8859-1
- **Features**: Customer demographics and financial information
- **Target**: Car purchase amount

## Project Workflow

### Step 0: Libraries Import
- pandas, numpy, matplotlib, seaborn for data manipulation and visualization
- scikit-learn for preprocessing and model evaluation
- TensorFlow/Keras for building the neural network

### Step 1: Import Dataset
Loads customer data from CSV file for analysis and modeling.

### Step 2: Visualize Dataset
Creates pair plots to visualize relationships between features and identify patterns.

### Step 3: Data Preparation & Cleaning
- Removes non-predictive columns (Customer Name, Email, Country)
- Separates features (X) and target variable (y)
- Normalizes data using MinMaxScaler for optimal neural network performance

### Step 4: Model Training
Builds and trains a Sequential neural network with:
- **Architecture**: 
  - Input layer: 5 features
  - Hidden layer 1: 25 neurons (ReLU activation)
  - Hidden layer 2: 25 neurons (ReLU activation)
  - Output layer: 1 neuron (Linear activation)
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error (MSE)
- **Epochs**: 20
- **Batch Size**: 25
- **Validation Split**: 20% of training data

### Step 5: Model Evaluation
- Plots training and validation loss curves to monitor model performance
- Makes predictions on test data
- Example: Predicts car purchase amount for a sample customer

## Key Technologies

- **Python 3.9.6**
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical operations
- **scikit-learn**: Data preprocessing and utilities
- **TensorFlow/Keras**: Deep learning framework
- **matplotlib, seaborn**: Data visualization

## How to Run

1. Ensure you have the required libraries installed (see requirements section)
2. Open `Project 1 - Car Purchase Amount Predictions Using ANNs.ipynb` in Jupyter Notebook
3. Run all cells sequentially to:
   - Load and explore the data
   - Train the ANN model
   - Evaluate model performance
   - Make predictions

## Making Predictions

To predict a car purchase amount for a new customer, provide:
```python
# Format: [Gender, Age, Annual Salary, Credit Card Debt, Net Worth]
X_Testing = np.array([[1, 50, 50000, 10985, 629312]])
y_predict = model.predict(X_Testing)
print('Expected Purchase Amount=', y_predict[:,0])
```

## Model Performance

The model learns to minimize prediction error through:
- Training loss tracking across epochs
- Validation loss monitoring to detect overfitting
- Loss curves visualization for performance assessment

## Future Improvements

- Hyperparameter tuning for better performance
- Cross-validation for robust evaluation
- Feature engineering to extract more meaningful patterns
- Ensemble methods combining multiple models
- Deployment as a web service for real-time predictions

## Author

Machine Learning Project - Artificial Intelligence Course

## License

Educational Project
