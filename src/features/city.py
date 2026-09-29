import pandas as pd

def add_city_and_aviation_features(df: pd.DataFrame, station_from_col: str = 'STANOTP_NAME', station_to_col: str = 'STANNAZN_NAME') -> pd.DataFrame:
    """
    Добавляет фичи населения и аэропортов.
    """
    df = df.copy()
    
    city_dict = {
        'АЛМАТЫ': (2292333, 1), 'АЛМАТЫ 1': (2292333, 1), 'АЛМАТЫ 2': (2292333, 1),
        'АСТАНА': (1528887, 1), 'АСТАНА-1': (1528887, 1), 'НУРЛЫ-ЖОЛ': (1528887, 1),
        'ШЫМКЕНТ': (1256263, 1), 'АКТОБЕ': (560000, 1), 'АКТОБЕ-1': (560000, 1),
        'ТАРАЗ': (435942, 1), 'УСТЬ-КАМЕНОГОРСК': (358031, 1), 'ОСКЕМЕН-1': (358031, 1),
        'ПАВЛОДАР': (336547, 1), 'АТЫРАУ': (326638, 1), 'СЕМЕЙ': (313648, 1),
        'ОРАЛ': (300000, 1), 'ОРАЛ-ТОВАРНАЯ': (300000, 1), 'АКТАУ': (285598, 1),
        'КЫЗЫЛОРДА': (285542, 1), 'КОСТАНАЙ': (265000, 1), 'КОКШЕТАУ': (175000, 1),
        'КОКШЕТАУ 1': (175000, 1), 'КОКШЕТАУ 2': (175000, 1), 'ЖЕЗКАЗГАН': (90000, 1),
        'БАЛХАШ 1': (80000, 1), 'БАЛХАШ 2': (80000, 1), 'БАЙКОНЫР': (35000, 1) 
    }
    df['from_data'] = df[station_from_col].map(city_dict)
    df['to_data']   = df[station_to_col].map(city_dict)

    df['pop_from']     = df['from_data'].apply(lambda x: x[0] if isinstance(x, tuple) else 0)
    df['airport_from'] = df['from_data'].apply(lambda x: x[1] if isinstance(x, tuple) else 0)
    
    df['pop_to']       = df['to_data'].apply(lambda x: x[0] if isinstance(x, tuple) else 0)
    df['airport_to']   = df['to_data'].apply(lambda x: x[1] if isinstance(x, tuple) else 0)

    df.drop(columns=['from_data', 'to_data'], inplace=True)

    # Категории населения
    df['from_pop_over_1m']   = (df['pop_from'] >= 1000000).astype(int)
    df['from_pop_over_500k'] = (df['pop_from'] >= 500000).astype(int)
    df['from_pop_over_100k'] = (df['pop_from'] >= 100000).astype(int)

    df['to_pop_over_1m']   = (df['pop_to'] >= 1000000).astype(int)
    df['to_pop_over_500k'] = (df['pop_to'] >= 500000).astype(int)
    df['to_pop_over_100k'] = (df['pop_to'] >= 100000).astype(int)

    # Типы маршрутов
    df['is_mega_to_mega']  = (df['from_pop_over_1m'] & df['to_pop_over_1m']).astype(int)
    df['is_to_megacity']   = ((df['from_pop_over_1m'] == 0) & (df['to_pop_over_1m'] == 1)).astype(int)
    df['is_from_megacity'] = ((df['from_pop_over_1m'] == 1) & (df['to_pop_over_1m'] == 0)).astype(int)
    df['is_local_route']   = ((df['from_pop_over_100k'] == 0) & (df['to_pop_over_100k'] == 0)).astype(int)

    # Авиа-фичи
    df['is_aviation_competitor'] = ((df['airport_from'] == 1) & (df['airport_to'] == 1)).astype(int)
    df['is_airport_feeder'] = ((df['airport_from'] + df['airport_to']) == 1).astype(int)

    # Погодный коллапс авиации
    bad_weather_from = df.get('from_is_fog', 0) | df.get('from_is_storm', 0)
    bad_weather_to   = df.get('to_is_fog', 0)   | df.get('to_is_storm', 0)
    
    airport_weather_block_from = df['airport_from'] * bad_weather_from
    airport_weather_block_to   = df['airport_to'] * bad_weather_to

    df['is_flight_weather_collapse'] = ((airport_weather_block_from == 1) | (airport_weather_block_to == 1)).astype(int)

    df.drop(columns=['pop_from', 'pop_to', 'airport_from', 'airport_to'], inplace=True)
    return df