-- Unrelated tables appended to spike prompts until they reach the target token length, so
-- memory and step time are measured at Spider-like prompt sizes. Never executed.
CREATE TABLE suppliers (supplier_id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT, contact_email TEXT, rating REAL);
CREATE TABLE shipments (shipment_id INTEGER PRIMARY KEY, supplier_id INTEGER REFERENCES suppliers(supplier_id), store_id INTEGER, shipped_date TEXT, received_date TEXT, carrier TEXT, cost REAL);
CREATE TABLE reviews (review_id INTEGER PRIMARY KEY, book_id INTEGER, customer_id INTEGER, stars INTEGER, review_text TEXT, review_date TEXT);
CREATE TABLE promotions (promotion_id INTEGER PRIMARY KEY, name TEXT, discount_percent REAL, start_date TEXT, end_date TEXT, store_id INTEGER);
CREATE TABLE inventory_log (log_id INTEGER PRIMARY KEY, store_id INTEGER, book_id INTEGER, change INTEGER, reason TEXT, logged_at TEXT);
CREATE TABLE returns (return_id INTEGER PRIMARY KEY, order_id INTEGER, book_id INTEGER, quantity INTEGER, refund_amount REAL, return_reason TEXT);
CREATE TABLE payments (payment_id INTEGER PRIMARY KEY, order_id INTEGER, method TEXT, amount REAL, paid_at TEXT, status TEXT);
CREATE TABLE addresses (address_id INTEGER PRIMARY KEY, customer_id INTEGER, line1 TEXT, line2 TEXT, city TEXT, postcode TEXT, country TEXT);
CREATE TABLE staff (staff_id INTEGER PRIMARY KEY, store_id INTEGER, name TEXT, role TEXT, hired_date TEXT, salary REAL, manager_id INTEGER);
CREATE TABLE events (event_id INTEGER PRIMARY KEY, store_id INTEGER, title TEXT, event_date TEXT, author_id INTEGER, attendance INTEGER);
CREATE TABLE loyalty_accounts (account_id INTEGER PRIMARY KEY, customer_id INTEGER, points INTEGER, tier TEXT, created_at TEXT, last_activity TEXT);
CREATE TABLE publishers (publisher_id INTEGER PRIMARY KEY, name TEXT, city TEXT, founded_year INTEGER, website TEXT);
