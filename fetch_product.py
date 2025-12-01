import os
from database_utils import DatabaseConnector  

db = DatabaseConnector()

def fetch_product_name_with_barcode(barcode):
    connection = db.ini_db_engine()
    if connection is None:
        return None
    try:
        cursor = connection.cursor()
        cursor.execute("""SELECT Description FROM dbo.Item_Barcode WHERE Barcode = ?""", (barcode,))
        product_name = cursor.fetchone()
        print(product_name)
        if product_name:
            return product_name[0]
        else:
            print(f"No product found with the barcode: {barcode}")
            return None
    except Exception as e:
        print(f"Error fetching product {e}")
        return None
    finally:
        if connection:
            db.close_connection(connection)

def fetch_barcode_with_product_name(product_name):
    connection = db.ini_db_engine()
    if connection is None:
        return None
    try:
        cursor = connection.cursor()
        cursor.execute("""SELECT Barcode FROM dbo.Item_Barcode WHERE Description = ?""", (product_name,))
        barcode = cursor.fetchone()
        print(barcode)
        if barcode:
            return barcode[0]
        else:
            print(f"No barcode found with the product name: {product_name}")
            return None
    except Exception as e:
        print(f"Error fetching product {e}")
        return None
    finally:
        if connection:
            db.close_connection(connection)
        
if __name__ == "__main__":
    product_name = input()
    barcode = fetch_barcode_with_product_name(product_name)
    print(f"Product Name: {barcode}" if barcode else "No product found.")