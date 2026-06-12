"""
Build a larger sample database for trying out the assistant.

This creates a richer online-store database than the basic init_db.py: more
tables (so schema retrieval / RAG actually kicks in) and more rows (so window
functions, CTEs, rankings, and running totals produce interesting results).

Usage:
    python sample_dataset.py

By default it writes to data/store_demo.sqlite. To make the app use it, set
DB_PATH=data/store_demo.sqlite in your .env, then run:
    python build_index.py
    streamlit run app.py

Try questions like:
    - top 5 products by total revenue
    - monthly revenue running total for 2024
    - rank customers by how much they have spent
    - which category brings in the most revenue
    - average order value by country
"""

import os
import random
import sqlite3
from datetime import date, timedelta

DB_PATH = os.getenv("DB_PATH", "data/store_demo.sqlite")

random.seed(42)  # reproducible data


def build() -> None:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    tables = [
        "order_items", "orders", "payments", "reviews", "inventory",
        "products", "categories", "customers", "suppliers", "employees",
    ]
    for t in tables:
        cur.execute(f"DROP TABLE IF EXISTS {t};")

    # --- Schema ---------------------------------------------------------
    cur.execute("""
        CREATE TABLE categories (
            category_id   INTEGER PRIMARY KEY,
            category_name TEXT
        );""")
    cur.execute("""
        CREATE TABLE suppliers (
            supplier_id   INTEGER PRIMARY KEY,
            supplier_name TEXT,
            country       TEXT
        );""")
    cur.execute("""
        CREATE TABLE products (
            product_id   INTEGER PRIMARY KEY,
            product_name TEXT,
            category_id  INTEGER,
            supplier_id  INTEGER,
            price        REAL,
            FOREIGN KEY(category_id) REFERENCES categories(category_id),
            FOREIGN KEY(supplier_id) REFERENCES suppliers(supplier_id)
        );""")
    cur.execute("""
        CREATE TABLE inventory (
            product_id  INTEGER PRIMARY KEY,
            stock_level INTEGER,
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );""")
    cur.execute("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name        TEXT,
            email       TEXT,
            country     TEXT,
            signup_date TEXT
        );""")
    cur.execute("""
        CREATE TABLE orders (
            order_id     INTEGER PRIMARY KEY,
            customer_id  INTEGER,
            order_date   TEXT,
            total_amount REAL,
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
        );""")
    cur.execute("""
        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id      INTEGER,
            product_id    INTEGER,
            quantity      INTEGER,
            price         REAL,
            FOREIGN KEY(order_id)   REFERENCES orders(order_id),
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );""")
    cur.execute("""
        CREATE TABLE payments (
            payment_id  INTEGER PRIMARY KEY,
            order_id    INTEGER,
            amount      REAL,
            method      TEXT,
            paid_date   TEXT,
            FOREIGN KEY(order_id) REFERENCES orders(order_id)
        );""")
    cur.execute("""
        CREATE TABLE reviews (
            review_id   INTEGER PRIMARY KEY,
            product_id  INTEGER,
            customer_id INTEGER,
            rating      INTEGER,
            comment     TEXT,
            FOREIGN KEY(product_id)  REFERENCES products(product_id),
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
        );""")
    cur.execute("""
        CREATE TABLE employees (
            employee_id INTEGER PRIMARY KEY,
            name        TEXT,
            role        TEXT,
            hire_date   TEXT,
            salary      REAL
        );""")

    # --- Reference data -------------------------------------------------
    categories = ["Electronics", "Home", "Toys", "Books", "Sports"]
    cur.executemany("INSERT INTO categories VALUES (?, ?);",
                    [(i + 1, c) for i, c in enumerate(categories)])

    suppliers = [
        ("Globex", "USA"), ("Initech", "Canada"), ("Umbrella", "UK"),
        ("Hooli", "Germany"), ("Soylent", "India"),
    ]
    cur.executemany("INSERT INTO suppliers VALUES (?, ?, ?);",
                    [(i + 1, n, c) for i, (n, c) in enumerate(suppliers)])

    product_names = [
        "Wireless Mouse", "Mechanical Keyboard", "USB-C Hub", "Desk Lamp",
        "Coffee Maker", "Yoga Mat", "Running Shoes", "Board Game",
        "Mystery Novel", "Bluetooth Speaker", "Standing Desk", "Water Bottle",
        "Backpack", "Notebook Set", "Phone Stand", "LED Monitor",
        "Gaming Chair", "Plant Pot", "Cookbook", "Tennis Racket",
    ]
    products = []
    for i, name in enumerate(product_names, start=1):
        cat = random.randint(1, len(categories))
        sup = random.randint(1, len(suppliers))
        price = round(random.uniform(10, 400), 2)
        products.append((i, name, cat, sup, price))
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?);", products)

    cur.executemany("INSERT INTO inventory VALUES (?, ?);",
                    [(p[0], random.randint(0, 500)) for p in products])

    countries = ["USA", "Canada", "UK", "Germany", "India", "Australia"]
    customers = []
    for i in range(1, 41):
        name = f"Customer {i}"
        email = f"customer{i}@example.com"
        country = random.choice(countries)
        signup = date(2023, 1, 1) + timedelta(days=random.randint(0, 500))
        customers.append((i, name, email, country, signup.isoformat()))
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?);", customers)

    # --- Orders, items, payments (spread across 2024 for time-series) ---
    orders, items, payments = [], [], []
    order_id = item_id = pay_id = 0
    for _ in range(200):
        order_id += 1
        cust = random.randint(1, 40)
        order_date = date(2024, 1, 1) + timedelta(days=random.randint(0, 364))
        n_items = random.randint(1, 4)
        order_total = 0.0
        for _ in range(n_items):
            item_id += 1
            prod = random.choice(products)
            qty = random.randint(1, 5)
            line_price = prod[4]
            order_total += qty * line_price
            items.append((item_id, order_id, prod[0], qty, line_price))
        orders.append((order_id, cust, order_date.isoformat(), round(order_total, 2)))

        pay_id += 1
        method = random.choice(["card", "paypal", "bank transfer"])
        payments.append((pay_id, order_id, round(order_total, 2), method,
                         order_date.isoformat()))

    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?);", orders)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?);", items)
    cur.executemany("INSERT INTO payments VALUES (?, ?, ?, ?, ?);", payments)

    # --- Reviews --------------------------------------------------------
    reviews = []
    for rid in range(1, 121):
        prod = random.randint(1, len(products))
        cust = random.randint(1, 40)
        rating = random.randint(1, 5)
        reviews.append((rid, prod, cust, rating, f"Review comment {rid}"))
    cur.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?, ?);", reviews)

    # --- Employees ------------------------------------------------------
    roles = ["Analyst", "Manager", "Engineer", "Support", "Sales"]
    employees = []
    for i in range(1, 16):
        role = random.choice(roles)
        hire = date(2021, 1, 1) + timedelta(days=random.randint(0, 1200))
        salary = round(random.uniform(45000, 120000), 2)
        employees.append((i, f"Employee {i}", role, hire.isoformat(), salary))
    cur.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?);", employees)

    conn.commit()
    conn.close()

    print(f"Sample store database created at {DB_PATH}")
    print("Tables: categories, suppliers, products, inventory, customers,")
    print("        orders, order_items, payments, reviews, employees")
    print("\nNext steps:")
    print(f"  1. set DB_PATH={DB_PATH} in your .env")
    print("  2. python build_index.py")
    print("  3. streamlit run app.py")


if __name__ == "__main__":
    build()
