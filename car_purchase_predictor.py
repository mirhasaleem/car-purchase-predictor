"""
Car Purchase Amount Predictor using Artificial Neural Networks
Predicts how much customers will spend on cars based on demographics and financial data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def load_and_prepare_data(filepath='Car_Purchasing_Data.csv'):
    """Load and prepare the car purchase dataset"""
    print("Loading dataset...")
    car_df = pd.read_csv(filepath, encoding='ISO-8859-1')
    print(f"Dataset shape: {car_df.shape}")
    return car_df

def visualize_data(car_df):
    """Create visualizations of the dataset"""
    print("Creating pairplot...")
    sns.pairplot(car_df)
    plt.suptitle('Pairplot of Car Purchase Dataset', y=1.02)
    plt.show()
    
def prepare_features(car_df):
    """Prepare features and target variable"""
    print("Preparing features...")
    
    # Features (drop non-predictive columns)
    X = car_df.drop(['Customer Name', 'Customer e-mail', 'Country', 'Car Purchase Amount'], axis=1)
    
    # Target
    y = car_df['Car Purchase Amount'].values.reshape(-1, 1)
    
    # Scale the data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)
    
    return X_scaled, y_scaled, scaler_X, scaler_y

def build_model(input_dim):
    """Build and compile the neural network model"""
    print("Building neural network model...")
    
    model = Sequential([
        Dense(25, input_dim=input_dim, activation='relu'),
        Dense(25, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()
    
    return model

def train_model(model, X_train, y_train, epochs=20, batch_size=25):
    """Train the model"""
    print("Training model...")
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        validation_split=0.2
    )
    
    return history

def evaluate_model(history):
    """Evaluate model performance"""
    print("Evaluating model...")
    
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss Progression During Training')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.show()

def predict_car_purchase(model, scaler_X, scaler_y, features):
    """Make a prediction for a new customer"""
    print("Making prediction...")
    
    # Scale the input features
    features_scaled = scaler_X.transform(features)
    
    # Make prediction
    prediction_scaled = model.predict(features_scaled)
    
    # Inverse transform to get actual dollar amount
    prediction = scaler_y.inverse_transform(prediction_scaled)
    
    return prediction[0][0]

def main():
    """Main function to run the entire pipeline"""
    print("=" * 60)
    print("CAR PURCHASE PREDICTOR - ANN MODEL")
    print("=" * 60)
    
    # Step 1: Load data
    car_df = load_and_prepare_data()
    
    # Step 2: Visualize (optional - comment out if no display)
    # visualize_data(car_df)
    
    # Step 3: Prepare features
    X_scaled, y_scaled, scaler_X, scaler_y = prepare_features(car_df)
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.25, random_state=42
    )
    
    # Step 5: Build and train model
    model = build_model(input_dim=5)
    history = train_model(model, X_train, y_train)
    
    # Step 6: Evaluate
    evaluate_model(history)
    
    # Step 7: Example prediction
    # Format: [Gender, Age, Annual Salary, Credit Card Debt, Net Worth]
    # Gender: 1=Male, 0=Female
    example_customer = np.array([[1, 50, 50000, 10985, 629312]])
    
    predicted_amount = predict_car_purchase(model, scaler_X, scaler_y, example_customer)
    
    print("\n" + "=" * 60)
    print(f"PREDICTION RESULT")
    print("=" * 60)
    print(f"Customer features: {example_customer[0]}")
    print(f"Predicted car purchase amount: ${predicted_amount:,.2f}")
    print("=" * 60)
    
    # Step 8: Save the model (optional)
    # model.save('car_purchase_model.h5')
    # print("Model saved as 'car_purchase_model.h5'")
    
    return model, scaler_X, scaler_y

if __name__ == "__main__":
    # Run the main pipeline
    model, scaler_X, scaler_y = main()
    
    # Additional example predictions
    print("\nAdditional example predictions:")
    
    examples = [
        ("Young professional", [1, 30, 80000, 15000, 400000]),
        ("Mid-career female", [0, 45, 120000, 25000, 850000]),
        ("Retiree", [1, 65, 60000, 5000, 1200000])
    ]
    
    for description, features in examples:
        features_array = np.array([features])
        prediction = predict_car_purchase(model, scaler_X, scaler_y, features_array)
        print(f"{description}: ${prediction:,.2f}")
        