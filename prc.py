import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("residential_energy_usage.csv", parse_dates=["Date"])

# Extract numerical value from date (e.g., number of days since the first date)
df["Date_Ordinal"] = df["Date"].map(pd.Timestamp.toordinal)

# Features and target
x = df[["Date_Ordinal"]]
y = df["Appliance_Usage_kWh"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

ml = LinearRegression()
ml.fit(x_train, y_train)

# Predict for new dates (you can change these dates)
future_dates = pd.date_range(start="2025-08-01", periods=8, freq="D")
future_ordinal = future_dates.map(pd.Timestamp.toordinal)

datess = pd.DataFrame({"Date_Ordinal": future_ordinal})


prd = ml.predict(datess)

result = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Usage_kWh": prd
})
print(result)

"""
plt.figure(figsize=(14,5))
plt.bar(df["Days"],df["Appliance_Usage_kWh"],color="purple")
plt.show()

#print(df.head())



new_date=pd.to_datetime("2025-08-01")
new_usage=15.9

new_row=pd.DataFrame(
    {"Date":[new_date],"Appliance_Usage_kWh":[new_usage]})
df_upd=pd.concat([df,new_row],ignore_index=True)

df_upd.to_csv("residential_energy_usage.csv",index=False)







df["7Days_Avg"]=df["Appliance_Usage_kWh"].rolling(window=7).mean()
#df["Day_name"]=df["Date"].dt.day_name()
df["dates"]=df["Date"].dt.dayofyear
x=df[["dates"]]
y=df["Appliance_Usage_kWh"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

ml=LinearRegression()
ml.fit(x_train,y_train)

prd=ml.predict(x_test)
plt.figure(figsize=(14,5))
plt.scatter(x_test,y_test,label="Actual")
plt.scatter(x_test,prd,label="Predicted")
plt.legend()
plt.show()
print(prd)
#print(df[df["Appliance_Usage_kWh"]>19.0])
#print(df.head(10))
#print(df.tail())
#print(df.head())
plt.figure(figsize=(14,5))
plt.plot(df["Date"],df["Appliance_Usage_kWh"],label="Daily usage",color="blue")
plt.plot(df["Date"],df["7Days_Avg"],label="Weekly Average",color="red")
plt.title("Energy Consumption Trend")
plt.xlabel("Date")
plt.ylabel("Energy Usage")
plt.grid(True)
plt.legend()
plt.show() """