import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv('customer_service_interactions.csv')
    print('shape:', df.shape)
    print('columns:', list(df.columns))
    print(df.head(3).to_dict(orient='records'))
