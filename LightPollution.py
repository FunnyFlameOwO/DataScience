import pandas as pd
import numpy as np
import folium
import folium.plugins
import matplotlib.pyplot as plt
import branca.colormap as cm
import rasterio
import webbrowser
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

df_GaN = pd.read_csv('https://github.com/FunnyFlameOwO/DataScience/blob/main/GaN2020Colorado.csv?raw=true')

#VIIRS data
file_path = r'https://github.com/FunnyFlameOwO/DataScience/raw/main/colorado_viirs_2020.tif'

with rasterio.open(file_path) as src:
    #Read the first band of data (the light values)
    viirs_data = src.read(1)

    #Get the row and column indices for every pixel in the image
    rows, cols = np.indices(viirs_data.shape)

    #Translate those rows/columns into actual Longitude and Latitude coordinates
    #src.xy calculates the coordinate for the center of each pixel
    xs, ys = rasterio.transform.xy(src.transform, rows, cols)

    #Flatten the 2D grids into 1D lists so they fit into a spreadsheet
    lons = np.array(xs).flatten()
    lats = np.array(ys).flatten()
    radiance_values = viirs_data.flatten()

#Createing the Pandas dataframe
df_viirs = pd.DataFrame({
    'longitude': lons,
    'latitude': lats,
    'viirs_radiance': radiance_values
})

#Cleaning the data
df_viirs = df_viirs[df_viirs['viirs_radiance'] > 0]

#Then finally the data
print(df_viirs.head())
print(df_viirs.shape)

#VIIRS data map
print("Generating Map 1: VIIRS Data...")

#Re-open the file briefly just to get the geographic bounding box
#(Ensures the X and Y axes show real Lat/Lon instead of raw pixel numbers)
with rasterio.open(file_path) as src:
    left, bottom, right, top = src.bounds

plt.figure(figsize=(10, 8))

#Use imshow to plot the 2D array.
#We use extent to align it with real GPS coordinates.
#vmin and vmax cap the brightness so Denver doesn't completely blind the rest of the map!
viirs_map = plt.imshow(viirs_data, cmap='inferno', vmin=0, vmax=30, extent=[left, right, bottom, top])

#Add the color bar
cbar_viirs = plt.colorbar(viirs_map)
cbar_viirs.set_label('VIIRS Radiance (nW/cm²/sr)')

#Add labels
plt.title('Map 1: Raw VIIRS Nighttime Lights (Colorado 2020)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, linestyle='--', alpha=0.5)

#Show the map
plt.show()

#Map for ground data
plt.figure(figsize=(10, 8))

scatter = plt.scatter(df_GaN['Longitude'], df_GaN['Latitude'], c=df_GaN['luminance_mcd_m2'], cmap='viridis', alpha=0.8, s=20)

cbar = plt.colorbar(scatter)
cbar.set_label('Luminance (mcd/m²)')

plt.title('Ground Data (SQM converted to mcd/m²) in Colorado')
plt.xlabel('Longitude')
plt.ylabel('Latitude')

plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

#Creating a heatmap scatterplot to visualize the data on

#I wanted to have the values in colors so it visualized better, while looking for ways I found branca

map_center = [df_GaN['Latitude'].mean(), df_GaN['Longitude'].mean()]

m = folium.Map(location=map_center, zoom_start=7, tiles='CartoDB positron')

min_lum = df_GaN['luminance_mcd_m2'].min()
max_lum = df_GaN['luminance_mcd_m2'].max()
colormap = cm.LinearColormap(colors=['darkblue', 'blue', 'cyan', 'yellow', 'red'],
                             vmin=min_lum, vmax=max_lum)
colormap.caption = 'Luminance (mcd/m²)'
m.add_child(colormap)

for index, row in df_GaN.iterrows():
    folium.CircleMarker(
        location=[row['Latitude'], row['Longitude']],
        radius=5,
        color=colormap(row['luminance_mcd_m2']),
        fill=True,
        fill_color=colormap(row['luminance_mcd_m2']),
        fill_opacity=0.7,
        tooltip=f"Luminance: {row['luminance_mcd_m2']:.4f} mcd/m²"
    ).add_to(m)

print("map loading")

#Combined folium and branca to create a geographic map a color map for the data
m.save("colorado_ground_map.html")
webbrowser.open("colorado_ground_map.html")

#df_GaN (Contains: latitude, longitude, altitude, SQM, luminance_mcd_m2)
#df_viirs (Contains: latitude, longitude, viirs_radiance)

print("Building spatial tree.")

#Create a tree out of the VIIRS coordinates
#Uses (Latitude, Longitude) order
viirs_coords = np.column_stack((df_viirs['latitude'], df_viirs['longitude']))
tree = cKDTree(viirs_coords)

#Get ground coordinates
ground_coords = np.column_stack((df_GaN['Latitude'], df_GaN['Longitude']))

#Query the tree to find the nearest VIIRS point for each ground point
#'distances' tells how far away the match is
#'indices' tells the row number of the match in df_viirs
distances, indices = tree.query(ground_coords)

#Extract the matching radiance values and add them to your ground data
matched_radiance = df_viirs.iloc[indices]['viirs_radiance'].values
df_GaN['viirs_radiance'] = matched_radiance

#Calculate Correction Factor
#Correction factor = (Converted SQM value) / (VIIRS radiance value)
df_GaN['correction_factor'] = df_GaN['luminance_mcd_m2'] / df_GaN['viirs_radiance']

print(df_GaN[['Latitude', 'Longitude', 'Elevation(m)', 'luminance_mcd_m2', 'viirs_radiance', 'correction_factor']].head())

print("complete")

m

print("Machine Learnin Time")

#X = Predictor variables (what the model uses to guess)
#y = Target variable (what the model is trying to predict)
X = df_GaN[['viirs_radiance', 'Elevation(m)']]
y = df_GaN['correction_factor']

#Keeps 80% of the data to train the model, and holds back 20% to test it.
#random_state=42 ensures it gets the same exact split every time you run the script.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Build and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

#Actual equation the model came up with
print("\n--- The Model's Equation ---")
print(f"Correction Factor = ({model.coef_[0]:.4f} * VIIRS Radiance) + ({model.coef_[1]:.4f} * Altitude) + {model.intercept_:.4f}")

#Verify Accuracy (The Testing Phase)
print("\n--- Verifying Accuracy ---")
#Force the model to predict the values for the 20% of data it has never seen
y_pred = model.predict(X_test)

#R-squared: How well do the inputs explain the output? (1.0 is perfect, 0.0 is terrible)
r2 = r2_score(y_test, y_pred)

#RMSE (Root Mean Squared Error): On average, how far off is the model's guess?
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R-squared Score: {r2:.4f}")
print(f"RMSE (Average Error): {rmse:.4f}")

#Show a side-by-side comparison of a few test points
print("\nReal vs Predicted (First 5 test points):")
comparison_df = pd.DataFrame({'Actual Factor': y_test, 'Predicted Factor': y_pred})
print(comparison_df.head())

print("Machine Learning Time (Upgraded to Random Forest)")

#Build and Train the Model
#n_estimators=100 means we are building 100 decision trees to vote on the answer
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

#Verify Accuracy
print("\n--- Verifying Accuracy ---")
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R-squared Score: {r2:.4f}")
print(f"RMSE (Average Error): {rmse:.4f}")

#Show a side-by-side comparison
print("\nReal vs Predicted (First 5 test points):")
comparison_df = pd.DataFrame({'Actual Factor': y_test, 'Predicted Factor': y_pred})
print(comparison_df.head())

print("Machine Learning Time (Grid Search Optimization)")

#Define the "Slight Changes" grid for the computer to test
param_grid = {
    'n_estimators': [50, 100, 200, 300], # How many trees in the forest?
    'max_depth': [None, 5, 10, 20],      # How complex can the rules be?
    'min_samples_split': [2, 4, 6]       # How aggressive should it group data?
}

print("Testing a multitude of model generations, this might take a few seconds...")

#Run the Grid Search
#cv=5 means it internally cross-validates the data 5 times to ensure it's not just getting lucky
grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1 #Uses all the computer's CPU cores to do this faster
)
grid_search.fit(X_train, y_train)

#Extract the best model it found
best_model = grid_search.best_estimator_

print("\n--- Optimization Complete! ---")
print(f"Best settings found: {grid_search.best_params_}")

#Verify Accuracy of the best model
print("\n--- Verifying Model Accuracy ---")
y_pred = best_model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Optimized R-squared Score: {r2:.4f}")
print(f"Optimized RMSE (Average Error): {rmse:.4f}")

print("\nReal vs Predicted (Champion Model):")
comparison_df = pd.DataFrame({'Actual Factor': y_test, 'Predicted Factor': y_pred})
print(comparison_df.head())

print("Machine Learning Time (Gradient Boosting)")

X_gen = df_GaN[['viirs_radiance']]
y_gen = df_GaN['correction_factor']

#Train/Test Split
X_train_gen, X_test_gen, y_train_gen, y_test_gen = train_test_split(X_gen, y_gen, test_size=0.2, random_state=42)

#Train the Generations Model (generations of learning (n_estimators))
gen_model = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, random_state=42)
gen_model.fit(X_train_gen, y_train_gen)

#Verify Accuracy
y_pred_gen = gen_model.predict(X_test_gen)

r2_gen = r2_score(y_test_gen, y_pred_gen)
rmse_gen = np.sqrt(mean_squared_error(y_test_gen, y_pred_gen))

print(f"Optimized R-squared Score: {r2_gen:.4f}")
print(f"Optimized RMSE (Average Error): {rmse_gen:.4f}")

print("\nReal vs Predicted (Generations Model):")
comparison_df_gen = pd.DataFrame({'Actual Factor': y_test_gen, 'Predicted Factor': y_pred_gen})
print(comparison_df_gen.head())

#Prepare the 1.5 million VIIRS pixels
#Take the 2D satellite image (viirs_data) and flatten it into a single column
flattened_viirs = viirs_data.flatten().reshape(-1, 1)

#Predict the Correction Factor for every single pixel in the state
predicted_factors = gen_model.predict(flattened_viirs)

#Reshape that long list back into the original 2D image shape
predicted_factors_2d = predicted_factors.reshape(viirs_data.shape)

#Calculate Map 3 (True Skyglow)
#True Skyglow = Raw VIIRS Radiance * The Predicted Correction Factor
true_skyglow_map = viirs_data * predicted_factors_2d

#Turning the data from mcd/m^2 to nW/cm^2/sr
true_skyglow_map_nW = true_skyglow_map * 3

#Correct bounds
with rasterio.open(file_path) as src:
    left, bottom, right, top = src.bounds

#Visualize Map 3!
plt.figure(figsize=(12, 8))

#Using magma gradient to give it a slightly different look from the raw VIIRS map
final_map = plt.imshow(true_skyglow_map_nW, cmap='magma', vmin=0, vmax=30)

#Automatic color scaling based on the new data
cbar_final = plt.colorbar(final_map)
cbar_final.set_label('Estimated True Skyglow (nW/cm²/sr)')

plt.title('Map 3: Estimated True Skyglow of Colorado (Generations Model)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, linestyle='--', alpha=0.5)

plt.show()

print("Exporting Map 3 to .tif")

#Open the original cropped VIIRS file just to copy its spatial metadata
with rasterio.open(file_path) as src:
    out_meta = src.meta.copy()

#Update the metadata for our new file
out_meta.update({
    "driver": "GTiff",
    "height": true_skyglow_map_nW.shape[0],
    "width": true_skyglow_map_nW.shape[1],
    "dtype": 'float32', #Must use float32 because the correction factor math created decimals
    "compress": None    #Making sure there is no compression
})

output_tif_name = 'colorado_true_skyglow_nW_map3.tif'

#Save the new array as a physical file
with rasterio.open(output_tif_name, "w", **out_meta) as dest:
    #Force the array into float32 to perfectly match the metadata we just set
    dest.write(true_skyglow_map_nW.astype('float32'), 1)

print(f"Success! Your final map has been exported as '{output_tif_name}' in your folder.")