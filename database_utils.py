import pyodbc
import os
import sys
import yaml

def resource_path(rel_path: str) -> str:
    """Read-only files packaged with PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, rel_path)
    # running from source
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)

CREDENTIALS = resource_path(os.path.join('db_cred.yaml'))

class DatabaseConnector:
    def read_yaml(self):
        try:
           
            with open(CREDENTIALS, 'r') as f:
                credentials = yaml.safe_load(f)
            return credentials
        except FileNotFoundError:
            print("Error: The 'db_cred.yaml' file is missing.")
            return None
        except yaml.YAMLError as e:
            print(f"Error: YAML parsing error - {e}")
            return None
    
    def ini_db_engine(self):
        credentials = self.read_yaml()

        if credentials is None:
            return None

        server = credentials.get("server")
        database = credentials.get("database")
        username = credentials.get("username")
        password = credentials.get("password")

        if not all([server, database, username, password]):
            print("Error: Missing database credentials.")
            return None

        # Prefer modern SQL Server ODBC drivers when available
        preferred = [
            "ODBC Driver 18 for SQL Server",
            "ODBC Driver 17 for SQL Server",
            "SQL Server",
        ]
        available = []
        try:
            available = [d for d in pyodbc.drivers()]
        except Exception:
            pass

        driver = None
        for cand in preferred:
            if not available or cand in available:
                driver = cand
                break

        if driver is None:
            print("Error: No suitable SQL Server ODBC driver found. Please install 'ODBC Driver 17/18 for SQL Server'.")
            return None

        conn_str = f"DRIVER={{{driver}}};SERVER={server};DATABASE={database};UID={username};PWD={password}"
        try:
            conn = pyodbc.connect(conn_str)
            print("Database connection successful.")
            return conn
        except pyodbc.Error as e:
            print(f"Error: Failed to connect to the database with driver '{driver}'. {e}")
            return None
    
    def close_connection(self, connection):
        """Safely closes a pyodbc connection."""
        if connection:
            try:
                connection.close()
                print("Database connection closed.")
            except pyodbc.Error as e:
                print(f"Error closing the database connection: {e}")

if __name__ == "__main__":
    db_connector = DatabaseConnector()
    connection = db_connector.ini_db_engine()
    
    if connection:
        db_connector.close_connection(connection)
