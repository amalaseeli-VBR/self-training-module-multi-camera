import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from database_utils import DatabaseConnector
from color_features import hs_hist, saturated_mask, hist_to_blob


TABLE_NAME = "dbo.ColorRefs"


class ColorRefStore:
    def __init__(self):
        self.db = DatabaseConnector()

    def ensure_table(self):
        conn = self.db.ini_db_engine()
        if conn is None:
            print("No DB connection for ColorRefStore.")
            return False
        try:
            cur = conn.cursor()
            cur.execute(f"""
                IF OBJECT_ID('{TABLE_NAME}', 'U') IS NULL
                BEGIN
                    CREATE TABLE {TABLE_NAME} (
                        id INT IDENTITY(1,1) PRIMARY KEY, -- noqa
                        label NVARCHAR(255) NOT NULL, -- noqa
                        ref_hist VARBINARY(MAX) NOT NULL, -- noqa
                        hbins INT NOT NULL, -- noqa
                        sbins INT NOT NULL, -- noqa
                        version INT NOT NULL, -- noqa
                        n_samples INT NOT NULL, -- noqa
                        updated_at BIGINT NOT NULL -- unix ns ts
                    )
                END
            """)
            conn.commit()
            return True
        except Exception as e:
            print(f"Error ensuring ColorRefs table: {e}")
            return False
        finally:
            self.db.close_connection(conn)

    def upsert(self, label: str, ref_hist: np.ndarray, hbins: int, sbins: int, version: int, n_samples: int) -> bool:
        conn = self.db.ini_db_engine()
        if conn is None:
            return False
        try:
            cur = conn.cursor()
            self.ensure_table()
            ts = int(time.time_ns())
            # Try update
            cur.execute(
                f"""
                IF EXISTS (SELECT 1 FROM {TABLE_NAME} WHERE label=? AND hbins=? AND sbins=? AND version=?)
                    UPDATE {TABLE_NAME}
                    SET ref_hist=?, n_samples=?, updated_at=?
                    WHERE label=? AND hbins=? AND sbins=? AND version=?
                ELSE
                    INSERT INTO {TABLE_NAME}(label, ref_hist, hbins, sbins, version, n_samples, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    label, hbins, sbins, version,
                    hist_to_blob(ref_hist), n_samples, ts,
                    label, hbins, sbins, version,
                    label, hist_to_blob(ref_hist), hbins, sbins, version, n_samples, ts,
                ),
            )
            conn.commit()
            return True
        except Exception as e:
            print(f"Error upserting color ref for {label}: {e}")
            return False
        finally:
            self.db.close_connection(conn)

    def load_refs(self, hbins: int, sbins: int, version: int) -> Dict[str, np.ndarray]:
        conn = self.db.ini_db_engine()
        if conn is None:
            return {}
        try:
            cur = conn.cursor()
            self.ensure_table()
            cur.execute(
                f"SELECT label, ref_hist FROM {TABLE_NAME} WHERE hbins=? AND sbins=? AND version=?",
                (hbins, sbins, version),
            )
            rows = cur.fetchall()
            refs = {}
            for row in rows:
                label = row.label if hasattr(row, 'label') else row[0]
                blob = row.ref_hist if hasattr(row, 'ref_hist') else row[1]
                arr = np.frombuffer(blob, dtype=np.float32)
                refs[label] = arr.reshape((hbins, sbins))
            return refs
        except Exception as e:
            print(f"Error loading color refs: {e}")
            return {}
        finally:
            self.db.close_connection(conn)


def compute_label_ref_from_dir(label: str, dir_path: str, hbins: int, sbins: int, use_mask: bool = True) -> Tuple[np.ndarray, int]:
    """Compute mean HS histogram for all images under dir_path recursively."""
    hists: List[np.ndarray] = []
    n = 0
    for root, _dirs, files in os.walk(dir_path):
        for fn in files:
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                continue
            p = os.path.join(root, fn)
            img = cv2.imread(p)
            if img is None:
                continue
            mask = saturated_mask(img) if use_mask else None
            hist = hs_hist(img, hbins=hbins, sbins=sbins, mask=mask)
            hists.append(hist)
            n += 1
    if not hists:
        raise ValueError(f"No images found for label {label} in {dir_path}")
    ref = np.mean(np.stack(hists, axis=0), axis=0).astype(np.float32)
    ref_sum = ref.sum()
    if ref_sum > 0:
        ref /= ref_sum
    return ref, n


def compare_histograms(query_hist: np.ndarray, refs: Dict[str, np.ndarray]) -> List[Tuple[str, float]]:
    """Return list of (label, distance) sorted by ascending Bhattacharyya distance."""
    scores: List[Tuple[str, float]] = []
    for label, rh in refs.items():
        d = cv2.compareHist(rh, query_hist, cv2.HISTCMP_BHATTACHARYYA)
        scores.append((label, float(d)))
    scores.sort(key=lambda x: x[1])
    return scores
