import pandas as pd

def load_raw_data():
    df = pd.read_csv('data/raw/trains_stations.csv')
    df['DATAOTP'] = pd.to_datetime(df['DATAOTP'])

    df.sort_values(['DATAOTP', 'PZD', 'STANOTP', 'STANNAZN'], inplace=True)

    df_sample = df.tail(500).copy()
    
    stations = pd.read_csv('data/external/stations.csv')
    coords_df = pd.read_csv('data/external/stations_coordinates_2.csv')
    return df_sample, stations, coords_df