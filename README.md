# House Price Prediction using Linear Regression

This project predicts house prices based on multiple features such as **property type**, **location**, **city**, **area**, **bedrooms**, and **baths**. It demonstrates how to prepare categorical and numerical data for machine learning, train a **Linear Regression** model, and make predictions for user-provided inputs.


## 📊 Dataset
The dataset used: `Cleaned_data_for_model.csv`
Key Columns:
- `property_type` — Type of property (House, Flat, Upper Portion, etc.)
- `location` — Exact housing area or society
- `purpose` — For Sale / For Rent
- `city` — City name (Lahore, Karachi, Islamabad, etc.)
- `baths` — Number of bathrooms
- `bedrooms` — Number of bedrooms
- `Area_in_Marla` — Area size in Marla
- `price` — Actual property price (target variable)

## Model Workflow

1. **Load the dataset** using pandas.
2. **Encode categorical features** using `LabelEncoder`.
3. **Split** the data into training and testing sets (80/20 ratio).
4. **Scale numerical features** using `StandardScaler` to normalize feature ranges.
5. **Train** a `LinearRegression` model from scikit-learn.
6. **Take live user input** for property details.
7. **Predict price** of the property using the trained model.
modal.fit(X_train_scaled, Y_train)
predicted_price = modal.predict(User_prediction)
