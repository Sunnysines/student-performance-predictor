import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), 'student_performance.db')

def column_exists(conn, table, column):
    cur = conn.cursor()
    cur.execute("PRAGMA table_info('%s')" % table)
    cols = [row[1] for row in cur.fetchall()]
    return column in cols


def add_position_column():
    if not os.path.exists(DB_PATH):
        print(f"Database not found at {DB_PATH}")
        return
    conn = sqlite3.connect(DB_PATH)
    try:
        if column_exists(conn, 'lifestyle_entry', 'position'):
            print("Column 'position' already exists. No action taken.")
            return
        cur = conn.cursor()
        cur.execute("ALTER TABLE lifestyle_entry ADD COLUMN position INTEGER")
        conn.commit()
        print("Column 'position' added successfully.")
    except sqlite3.OperationalError as e:
        print("OperationalError:", e)
    finally:
        conn.close()


if __name__ == '__main__':
    add_position_column()
