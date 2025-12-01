from database_utils import DatabaseConnector
import numpy as np
import pyodbc
import traceback

TABLE_Name = "dbo.Embedding_hospitality" 
db = DatabaseConnector()


def create_embedding_table():
    conn = None
    try:
        conn = db.ini_db_engine() 
        if conn is None:
            print("No DB connection.")
            return
        cursor = conn.cursor()

        cursor.execute(f"""
            IF OBJECT_ID('{TABLE_Name}', 'U') IS NULL
            BEGIN
                CREATE TABLE {TABLE_Name} (
                    id INT IDENTITY(1,1) PRIMARY KEY, -- noqa
                    label NVARCHAR(255) NOT NULL, -- noqa
                    embedding VARBINARY(MAX) NOT NULL, -- noqa
                    ImagePath NVARCHAR(512) NULL, -- noqa
                    color_label NVARCHAR(64) NULL, -- noqa
                    color_score REAL NULL, -- noqa
                    color_hist VARBINARY(MAX) NULL, -- noqa
                    color_hbins INT NULL, -- noqa
                    color_sbins INT NULL, -- noqa
                    color_hist_version INT NULL -- noqa
                )
            END
        """)
        #If table already exists, ensure color columns are present
        cursor.execute(f"""
            IF OBJECT_ID('{TABLE_Name}', 'U') IS NOT NULL
            BEGIN
                IF COL_LENGTH('{TABLE_Name}', 'color_label') IS NULL ALTER TABLE {TABLE_Name} ADD color_label NVARCHAR(64) NULL;
                IF COL_LENGTH('{TABLE_Name}', 'color_score') IS NULL ALTER TABLE {TABLE_Name} ADD color_score REAL NULL;
                IF COL_LENGTH('{TABLE_Name}', 'color_hist') IS NULL ALTER TABLE {TABLE_Name} ADD color_hist VARBINARY(MAX) NULL;
                IF COL_LENGTH('{TABLE_Name}', 'color_hbins') IS NULL ALTER TABLE {TABLE_Name} ADD color_hbins INT NULL;
                IF COL_LENGTH('{TABLE_Name}', 'color_sbins') IS NULL ALTER TABLE {TABLE_Name} ADD color_sbins INT NULL;
                IF COL_LENGTH('{TABLE_Name}', 'color_hist_version') IS NULL ALTER TABLE {TABLE_Name} ADD color_hist_version INT NULL;
            END
        """)
        conn.commit()
    except Exception as e:
        print(f"Error Creating table: {e}")
    finally:
        if conn:
            db.close_connection(conn)


def Save_embedding_to_db(data):
    """
    Saves one or more embeddings to the database in a single batch transaction.
    `data` should be a list of tuples, where each tuple is (label, embedding, path).
    A single tuple will be handled but is less efficient.
    """
    conn = db.ini_db_engine()
    if conn is None:
        return False
    try:
        # If a single tuple is passed, wrap it in a list for consistency
        if isinstance(data, tuple) and len(data) == 3 and isinstance(data[1], np.ndarray):
            data = [data]

        cursor = conn.cursor()

        # Detect driver; prefer fast_executemany only for modern msodbcsql drivers
        drv = None
        try:
            drv = conn.getinfo(pyodbc.SQL_DRIVER_NAME)  # e.g., 'msodbcsql17.dll' or 'SQLSRV32.DLL'
        except Exception:
            pass
        try:
            if drv and 'msodbcsql' in drv.lower():
                cursor.fast_executemany = True
            else:
                cursor.fast_executemany = False
        except Exception:
            pass

        # Prepare data for executemany in chunks to avoid huge parameter arrays
        def _normalize_row(row):
            # Support 3-tuple (label, embedding, image_path) or extended with color fields
            # Extended: (label, embedding, image_path, color_label, color_score, color_hist_bytes, hbins, sbins, hist_version)
            label = row[0]
            embedding = row[1]
            image_path = row[2] if len(row) >= 3 else None
            # Ensure 1-D contiguous float32
            emb_arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
            emb_arr = np.ascontiguousarray(emb_arr, dtype=np.float32)
            # Wrap as pyodbc.Binary for reliable VARBINARY binding across drivers
            emb_blob = pyodbc.Binary(emb_arr.tobytes())
            # Optional color fields
            if len(row) >= 9:
                color_label = row[3]
                color_score = float(row[4]) if row[4] is not None else None
                color_hist_bytes = row[5]
                hbins = int(row[6]) if row[6] is not None else None
                sbins = int(row[7]) if row[7] is not None else None
                hist_version = int(row[8]) if row[8] is not None else None
                return (
                    str(label), emb_blob, str(image_path) if image_path is not None else None,
                    str(color_label) if color_label is not None else None,
                    color_score,
                    pyodbc.Binary(color_hist_bytes) if isinstance(color_hist_bytes, (bytes, bytearray)) else color_hist_bytes,
                    hbins, sbins, hist_version
                )
            # Pass raw bytes for VARBINARY(MAX); avoid pyodbc.Binary for legacy drivers
            return (str(label), emb_blob, str(image_path) if image_path is not None else None)

        # Decide insert SQL based on presence of color columns and payload shape
        use_color = False
        try:
            cursor.execute(f"SELECT TOP 0 color_label, color_score, color_hist, color_hbins, color_sbins, color_hist_version FROM {TABLE_Name}")
            use_color = True
        except Exception:
            use_color = False

        insert_sql_basic = f"INSERT INTO {TABLE_Name} (label, embedding, ImagePath) VALUES (?, ?, ?)"
        insert_sql_color = (
            f"INSERT INTO {TABLE_Name} (label, embedding, ImagePath, color_label, color_score, color_hist, color_hbins, color_sbins, color_hist_version) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        CHUNK = 500
        try:
            for i in range(0, len(data), CHUNK):
                batch = [_normalize_row(r) for r in data[i:i+CHUNK]]
                # Optional: arraysize hint
                try:
                    cursor.arraysize = len(batch)
                except Exception:
                    pass
                # Choose SQL by row shape
                if use_color and len(batch) > 0 and len(batch[0]) == 9:
                    cursor.executemany(insert_sql_color, batch)
                else:
                    cursor.executemany(insert_sql_basic, batch)
            conn.commit()
            return True
        except Exception as e:
            # Retry once without fast_executemany (some drivers handle varbinary better per-row)
            try:
                conn.rollback()
            except Exception:
                pass
            try:
                try:
                    cursor.fast_executemany = False
                except Exception:
                    pass
                for i in range(0, len(data), CHUNK):
                    batch = [_normalize_row(r) for r in data[i:i+CHUNK]]
                    for row in batch:
                        if use_color and len(row) == 9:
                            cursor.execute(insert_sql_color, row)
                        else:
                            cursor.execute(insert_sql_basic, row)
                conn.commit()
                return True
            except Exception as e2:
                print("Error saving embedding (batch + fallback failed):")
                traceback.print_exc()
                try:
                    conn.rollback()
                except Exception:
                    pass
                # Best-effort: identify the first problematic record for diagnosis
                try:
                    problem = None
                    try:
                        cursor.fast_executemany = False
                    except Exception:
                        pass
                    for idx, r in enumerate(data):
                        row = _normalize_row(r)
                        try:
                            insert_sql = insert_sql_color if (use_color and len(row) == 9) else insert_sql_basic
                            cursor.execute(insert_sql, row)
                        except Exception as row_err:
                            problem = (idx, r[0], r[2], str(row_err))
                            break
                    if problem:
                        print(f"First failing record at index {problem[0]} label={problem[1]} path={problem[2]} error={problem[3]}")
                except Exception:
                    pass
                return False
    finally:
        if conn:
            db.close_connection(conn)



def fetch_embedding_from_db():
    conn = db.ini_db_engine()
    if conn is None:
            print("No DB connection.")
            return {}
    try:
        cursor = conn.cursor()
        cursor.execute(f"SELECT label, embedding FROM {TABLE_Name}")
        rows = cursor.fetchall()

        embeddings = {}
        for row in rows:
            label = row.label if hasattr(row, 'label') else row[0]
            emb_blob = row.embedding if hasattr(row, 'embedding') else row[1]

            emb = np.frombuffer(emb_blob, dtype=np.float32)
            if label not in embeddings:
                embeddings[label] = []
            embeddings[label].append(emb)

        return embeddings

    except Exception as e:
        print(f"Error fetching embeddings: {e}")
        return {}

    finally:
        if conn:
            db.close_connection(conn)


def fetch_all_records_with_images():
    """Fetches all records from the DB that have a non-empty ImagePath."""
    conn = db.ini_db_engine()
    if conn is None:
        print("No DB connection.")
        return []
    try:
        cursor = conn.cursor()
        # Select only records that have a valid ImagePath
        cursor.execute(f"SELECT id, label, ImagePath FROM {TABLE_Name} WHERE ImagePath IS NOT NULL AND ImagePath != '' ORDER BY id DESC")
        rows = cursor.fetchall()

        records = []
        for row in rows:
            records.append({"id": row.id, "label": row.label, "image_path": row.ImagePath})
        return records

    except Exception as e:
        print(f"Error fetching records with images: {e}")
        return []
    finally:
        if conn:
            db.close_connection(conn)

create_embedding_table()
