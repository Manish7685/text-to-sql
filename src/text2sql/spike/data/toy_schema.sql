-- Toy bookstore database for the SQL-1 GRPO feasibility spike and for executor tests.
-- Written for this project (no third-party data). Built at runtime into a temporary SQLite file.
CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT,
    birth_year INTEGER
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    author_id INTEGER NOT NULL REFERENCES authors(author_id),
    category_id INTEGER REFERENCES categories(category_id),
    published_year INTEGER,
    price REAL NOT NULL
);
CREATE TABLE stores (
    store_id INTEGER PRIMARY KEY,
    city TEXT NOT NULL,
    opened_year INTEGER
);
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT,
    joined_year INTEGER
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    store_id INTEGER NOT NULL REFERENCES stores(store_id),
    order_year INTEGER NOT NULL
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    quantity INTEGER NOT NULL,
    PRIMARY KEY (order_id, book_id)
);

INSERT INTO authors VALUES
    (1, 'Asha Rao', 'India', 1970),
    (2, 'Liam Byrne', 'Ireland', 1982),
    (3, 'Mei Chen', 'China', 1965),
    (4, 'Sara Okafor', 'Nigeria', 1990);
INSERT INTO categories VALUES (1, 'Fiction'), (2, 'Science'), (3, 'History');
INSERT INTO books VALUES
    (1, 'River Lines', 1, 1, 2015, 12.5),
    (2, 'Quiet Atoms', 3, 2, 2018, 30.0),
    (3, 'Old Roads', 2, 3, 2009, 18.0),
    (4, 'Salt and Sky', 1, 1, 2021, 15.0),
    (5, 'The Long Census', 3, 3, 2012, 22.0),
    (6, 'Small Engines', 4, 2, 2023, 27.5);
INSERT INTO stores VALUES (1, 'Pune', 2010), (2, 'Dublin', 2016), (3, 'Lagos', 2020);
INSERT INTO customers VALUES
    (1, 'Ravi', 'Pune', 2019),
    (2, 'Aoife', 'Dublin', 2020),
    (3, 'Tunde', 'Lagos', 2021),
    (4, 'Neha', 'Pune', 2022);
INSERT INTO orders VALUES
    (1, 1, 1, 2022), (2, 2, 2, 2022), (3, 1, 1, 2023), (4, 3, 3, 2023), (5, 4, 1, 2024);
INSERT INTO order_items VALUES
    (1, 1, 2), (1, 2, 1), (2, 1, 1), (3, 4, 3), (4, 6, 1), (4, 5, 2), (5, 1, 1), (5, 2, 2);
