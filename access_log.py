import sqlite3

conn = sqlite3.connect('access_log.db')
cur = conn.cursor()

# cur.execute("DELETE FROM access_log")
# conn.commit()
def load_log():
    cur.execute("SELECT * FROM access_log")
    rows = cur.fetchall()
    data = []
    for row in rows:
        data.append(row)
    return data

logs = load_log()
for log in logs:
    print(log)