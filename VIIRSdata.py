import rasterio
from rasterio.windows import from_bounds

#Finding filepath
input_tif = r'c:\Users\Latitude1685\Downloads\VNL_v21_npp_2020_global_vcmslcfg_c202205302300.average_masked.dat.tif' 
output_tif = 'colorado_viirs_2020.tif'

#Bounding box
min_lon, min_lat = -109.0, 37.0
max_lon, max_lat = -102.0, 41.0

#Opening the file
with rasterio.open(input_tif) as src:
    window = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)

    #Read only the data in the window
    colorado_data = src.read(1, window=window)
    
    new_transform = src.window_transform(window)
    
    #Copy the metadata
    out_meta = src.meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "height": colorado_data.shape[0],
        "width": colorado_data.shape[1],
        "transform": new_transform,
    })

    #Export the file
    with rasterio.open(output_tif, "w", **out_meta) as dest:
        dest.write(colorado_data, 1)

print("Success")