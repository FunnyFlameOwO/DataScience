import pandas as pd
import numpy as np

df = pd.read_csv('https://github.com/FunnyFlameOwO/DataScience/blob/main/GaN2020.csv?raw=true')

df.head()

#Importing the ground data for 2020

north_limit = 41.0
east_limit = -102.0
south_limit = 37.0
west_limit = -109.0

colorado_data = df[(df['Latitude'] >= south_limit) & (df['Latitude'] <= north_limit) & (df['Longitude'] >= west_limit) & (df['Longitude'] <= east_limit)]

#Limiting data to the lat's/long's similar to the colorado border

colorado_data = colorado_data.loc[(colorado_data['LimitingMag'] >= 0) & (colorado_data['LimitingMag'] <= 7.5) & (colorado_data['SQMReading'].notna()) & (colorado_data['SQMReading'] >= 16.0) & (colorado_data['SQMReading'] <= 23.0)]

#Cleaning the data to get rid of impossible Limiting Magnitude and SQM Reading values.

colorado_data['luminance_cd_m2'] = 10.8 * (10**4) * (10 ** (-0.4 * colorado_data['SQMReading']))

colorado_data['luminance_mcd_m2'] = colorado_data['luminance_cd_m2'] * 1000

#Turning the readings into MCD/M^2 luminance values for a linear unit

print(colorado_data[['SQMReading', 'luminance_mcd_m2']].head())

filtered_data = colorado_data

colorado_data.shape
#Looking at the new column to see if it matches with the readings

colorado_data.to_csv('GaN2020Colorado.csv')