import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
data_frame=pd.read_csv("Cleaned_data_for_model.csv")
print(data_frame.head())

# print(data_frame["property_type"].value_counts())
property_encoder=LabelEncoder()
location_encoder=LabelEncoder()
purpose_encoder=LabelEncoder()
city_encoder=LabelEncoder()
data_frame["property_type"]=property_encoder.fit_transform(data_frame["property_type"])
data_frame["location"]=location_encoder.fit_transform(data_frame["location"])
data_frame["purpose"]=purpose_encoder.fit_transform(data_frame["purpose"])
data_frame["city"]=city_encoder.fit_transform(data_frame["city"])

features=["property_type", "location", "purpose", "city", "baths", "bedrooms", "Area_in_Marla"]
X=data_frame[features]
Y=data_frame["price"]

X_train, X_test, Y_train, Y_test=train_test_split(X,Y, test_size=0.2, random_state=42)

standard_scaler=StandardScaler()
X_train_scaled=standard_scaler.fit_transform(X_train)
X_test_scaled=standard_scaler.transform(X_test)

modal=LinearRegression()
modal.fit(X_train_scaled,Y_train)
modal.predict(X_test_scaled)

User_propertyType=input("Enter the property type (i.e House or Flat or Lower Portion)").strip()
User_location=input("Enter location (D-12 or DHA Defence, Bahria Town or Gulshan-e-Iqbal) ").strip()
User_purpose="For Sale"
User_city=input("Enter city (i.e Islamabad, Lahore, Rawalpindi or Karachi)").strip()
User_baths=int(input("Enter the number of baths (i.e 2) "))
User_bedrooms=int(input("Enter the number of bedrooms (i.e 5)"))
User_Area=int(input("Enter Area In Marla (i.e 7, 8) "))




if User_propertyType not in property_encoder.classes_:
    print(f"\n '{User_propertyType}' not found in training data property types.")
    print(f"Available options: {list(property_encoder.classes_)}")
    exit()

if User_location not in location_encoder.classes_:
    print(f"\n '{User_location}' not found in training data locations.")
    print(f"Available options: {list(location_encoder.classes_)}")
    exit()

if User_city not in city_encoder.classes_:
    print(f"\n '{User_city}' not found in training data cities.")
    print(f"Available options: {list(city_encoder.classes_)}")
    exit()


User_propertyType_Encoded = property_encoder.transform([User_propertyType])[0]
User_location_encoded = location_encoder.transform([User_location])[0]
User_city_encoded = city_encoder.transform([User_city])[0]
User_purpose_encoded = purpose_encoder.transform([User_purpose])[0]




User_predict = [[
    User_propertyType_Encoded,
    User_location_encoded,
    User_purpose_encoded,
    User_city_encoded,
    User_baths,
    User_bedrooms,
    User_Area
]]

User_prediction=standard_scaler.transform(User_predict)


predicted_price=modal.predict(User_prediction)
print("The price of your house is : ", predicted_price )

Y_pred=modal.predict(X_test_scaled)
mae=mean_absolute_error(Y_test, Y_pred)
mse=mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("\nModel Performance:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

