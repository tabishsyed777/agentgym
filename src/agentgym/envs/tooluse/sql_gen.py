"""Procedural SQLite task generator (Family A) for ToolUseEnv."""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class GeneratedSQLTask:
    """Complete procedurally generated SQL problem and ground-truth result set."""

    domain: str
    difficulty: int
    prompt: str
    schema_description: str
    sql_script: str
    reference_sql: str
    expected_columns: tuple[str, ...]
    expected_rows: tuple[tuple[Any, ...], ...]
    order_sensitive: bool


def _exec_script_and_query(
    sql_script: str,
    query: str,
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(sql_script)
        cur = conn.execute(query)
        cols = tuple(desc[0] for desc in (cur.description or ()))
        rows = tuple(tuple(row) for row in cur.fetchall())
        return cols, rows
    finally:
        conn.close()


def _sql_lit(val: str | int | float | None) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, str):
        return "'" + val.replace("'", "''") + "'"
    return str(val)


def _build_ecommerce_sql(rng: random.Random, difficulty: int) -> GeneratedSQLTask:
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Books", "Home", "Outdoors"]
    statuses = ["completed", "completed", "completed", "pending", "cancelled"]
    first_names = ["Ada", "Liam", "Maya", "Noah", "Zoe", "Omar", "Eli", "Nora", "Kai", "Iris"]
    last_names = [
        "Chen",
        "Patel",
        "Kim",
        "Diaz",
        "Rossi",
        "Singh",
        "okafor",
        "Berg",
        "Sato",
        "Cole",
    ]

    n_customers = 10 + difficulty * 3
    n_products = 10 + difficulty * 2
    n_orders = 25 + difficulty * 10

    ddl = [
        "CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL, tier TEXT NOT NULL);",
        "CREATE TABLE products (product_id INTEGER PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL, unit_price REAL NOT NULL);",
        "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, product_id INTEGER NOT NULL, qty INTEGER NOT NULL, discount_pct REAL, status TEXT NOT NULL, order_day INTEGER NOT NULL);",
    ]
    inserts: list[str] = []

    cust_rows: list[tuple[int, str, str, str]] = []
    for cid in range(1, n_customers + 1):
        name = f"{rng.choice(first_names)} {rng.choice(last_names).capitalize()}_{cid}"
        region = rng.choice(regions)
        tier = rng.choice(["standard", "plus", "vip"])
        cust_rows.append((cid, name, region, tier))
        inserts.append(
            f"INSERT INTO customers VALUES ({cid}, {_sql_lit(name)}, {_sql_lit(region)}, {_sql_lit(tier)});"
        )

    prod_rows: list[tuple[int, str, str, float]] = []
    for pid in range(1, n_products + 1):
        cat = categories[(pid - 1) % len(categories)] if pid <= 8 else rng.choice(categories)
        title = f"{cat[:4]}-Item-{pid}"
        price = round(rng.uniform(12.0, 240.0), 2)
        prod_rows.append((pid, title, cat, price))
        inserts.append(
            f"INSERT INTO products VALUES ({pid}, {_sql_lit(title)}, {_sql_lit(cat)}, {price});"
        )

    # Leave the last customer with 0 orders in D4+ to test LEFT JOIN / HAVING meaningfully
    max_ordering_cust = n_customers - 1 if difficulty >= 4 else n_customers
    for oid in range(1, n_orders + 1):
        cid = rng.randint(1, max_ordering_cust)
        pid = rng.randint(1, n_products)
        qty = rng.randint(1, 5)
        disc = rng.choice([None, 0.0, 0.05, 0.10, 0.15]) if difficulty >= 4 else 0.0
        status = rng.choice(statuses) if oid > 4 else "completed"
        day = rng.randint(1, 30)
        inserts.append(
            f"INSERT INTO orders VALUES ({oid}, {cid}, {pid}, {qty}, {_sql_lit(disc)}, {_sql_lit(status)}, {day});"
        )

    script = "\n".join([*ddl, *inserts])
    schema_desc = (
        "Tables:\n"
        "- customers(customer_id, name, region, tier)\n"
        "- products(product_id, title, category, unit_price)\n"
        "- orders(order_id, customer_id, product_id, qty, discount_pct, status, order_day)\n"
        "Note: order line net total = qty * unit_price * (1.0 - COALESCE(discount_pct, 0.0))."
    )

    if difficulty == 1:
        target_cat = rng.choice(categories)
        cat_prices = sorted(p[3] for p in prod_rows if p[2] == target_cat)
        threshold = round(cat_prices[len(cat_prices) // 2] - 1.0, 2) if cat_prices else 10.0
        ref_sql = (
            "SELECT product_id, title, unit_price FROM products "
            f"WHERE category = {_sql_lit(target_cat)} AND unit_price > {threshold};"
        )
        prompt = (
            f"Query the SQLite database to list `(product_id, title, unit_price)` for all products "
            f"in category `{target_cat}` with `unit_price > {threshold}`. Order does not matter."
        )
        order_sensitive = False
    elif difficulty == 2:
        target_status = "completed"
        ref_sql = (
            "SELECT c.region, COUNT(o.order_id) AS order_count, SUM(o.qty) AS total_units "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            f"WHERE o.status = {_sql_lit(target_status)} "
            "GROUP BY c.region;"
        )
        prompt = (
            "For each customer `region`, compute `(region, order_count, total_units)` considering only "
            f"orders with `status = '{target_status}'`. Order does not matter."
        )
        order_sensitive = False
    elif difficulty == 3:
        top_k = rng.choice([3, 4, 5])
        ref_sql = (
            "SELECT p.category, ROUND(SUM(o.qty * p.unit_price), 2) AS gross_revenue "
            "FROM orders o "
            "JOIN products p ON o.product_id = p.product_id "
            "WHERE o.status = 'completed' "
            "GROUP BY p.category "
            "ORDER BY gross_revenue DESC, p.category ASC "
            f"LIMIT {top_k};"
        )
        prompt = (
            f"Return the top {top_k} product categories by completed gross revenue "
            "`(category, gross_revenue)` where `gross_revenue = ROUND(SUM(qty * unit_price), 2)` "
            "for `status = 'completed'`. Order by `gross_revenue` descending, then `category` ascending."
        )
        order_sensitive = True
    elif difficulty == 4:
        min_orders = 2
        ref_sql = (
            "SELECT c.customer_id, c.name, COUNT(o.order_id) AS completed_orders, "
            "ROUND(SUM(o.qty * p.unit_price * (1.0 - COALESCE(o.discount_pct, 0.0))), 2) AS net_spend "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id AND o.status = 'completed' "
            "JOIN products p ON o.product_id = p.product_id "
            "GROUP BY c.customer_id, c.name "
            f"HAVING COUNT(o.order_id) >= {min_orders} "
            "ORDER BY net_spend DESC, c.customer_id ASC;"
        )
        prompt = (
            f"Find all customers with at least {min_orders} completed orders. Return "
            "`(customer_id, name, completed_orders, net_spend)` where `net_spend` is "
            "`ROUND(SUM(qty * unit_price * (1.0 - COALESCE(discount_pct, 0.0))), 2)`. "
            "Order by `net_spend` descending, then `customer_id` ascending."
        )
        order_sensitive = True
    else:
        top_k = rng.choice([3, 4])
        ref_sql = (
            "WITH cust_totals AS ("
            "  SELECT c.customer_id, c.name, c.region, "
            "  ROUND(SUM(o.qty * p.unit_price * (1.0 - COALESCE(o.discount_pct, 0.0))), 2) AS net_spend "
            "  FROM customers c "
            "  JOIN orders o ON c.customer_id = o.customer_id AND o.status = 'completed' "
            "  JOIN products p ON o.product_id = p.product_id "
            "  GROUP BY c.customer_id, c.name, c.region"
            ") "
            "SELECT customer_id, name, region, net_spend "
            "FROM cust_totals "
            "WHERE net_spend > (SELECT AVG(net_spend) FROM cust_totals) "
            "ORDER BY net_spend DESC, customer_id ASC "
            f"LIMIT {top_k};"
        )
        prompt = (
            f"Return up to {top_k} customers whose completed `net_spend` strictly exceeds the "
            "average completed `net_spend` across all active customers. Output "
            "`(customer_id, name, region, net_spend)` ordered by `net_spend` descending, then `customer_id` ascending."
        )
        order_sensitive = True

    cols, rows = _exec_script_and_query(script, ref_sql)
    return GeneratedSQLTask(
        domain="ecommerce",
        difficulty=difficulty,
        prompt=prompt,
        schema_description=schema_desc,
        sql_script=script,
        reference_sql=ref_sql,
        expected_columns=cols,
        expected_rows=rows,
        order_sensitive=order_sensitive,
    )


def _build_university_sql(rng: random.Random, difficulty: int) -> GeneratedSQLTask:
    depts = ["CS", "Math", "Physics", "Biology"]
    terms = ["Fall", "Spring"]
    names = ["Alex", "Priya", "Lucas", "Mei", "Sam", "Tara", "Jon", "Leila", "Devon", "Yuki"]

    n_students = 12 + difficulty * 3
    n_courses = 8 + difficulty * 2
    n_enrollments = 30 + difficulty * 12

    ddl = [
        "CREATE TABLE students (student_id INTEGER PRIMARY KEY, name TEXT NOT NULL, major TEXT NOT NULL, grad_year INTEGER NOT NULL);",
        "CREATE TABLE courses (course_id INTEGER PRIMARY KEY, code TEXT NOT NULL, dept TEXT NOT NULL, credits INTEGER NOT NULL);",
        "CREATE TABLE enrollments (enroll_id INTEGER PRIMARY KEY, student_id INTEGER NOT NULL, course_id INTEGER NOT NULL, term TEXT NOT NULL, score REAL);",
    ]
    inserts: list[str] = []

    for sid in range(1, n_students + 1):
        name = f"{rng.choice(names)}-{sid}"
        major = depts[(sid - 1) % len(depts)]
        year = rng.choice([2025, 2026, 2027])
        inserts.append(
            f"INSERT INTO students VALUES ({sid}, {_sql_lit(name)}, {_sql_lit(major)}, {year});"
        )

    course_rows: list[tuple[int, str, str, int]] = []
    for cid in range(1, n_courses + 1):
        dept = depts[(cid - 1) % len(depts)]
        code = f"{dept[:3].upper()}{100 + cid}"
        credits = rng.choice([3, 4, 5])
        course_rows.append((cid, code, dept, credits))
        inserts.append(
            f"INSERT INTO courses VALUES ({cid}, {_sql_lit(code)}, {_sql_lit(dept)}, {credits});"
        )

    seen_pairs: set[tuple[int, int]] = set()
    eid = 0
    for _ in range(n_enrollments * 2):
        if eid >= n_enrollments:
            break
        sid = rng.randint(1, n_students)
        cid = rng.randint(1, n_courses)
        if (sid, cid) in seen_pairs:
            continue
        seen_pairs.add((sid, cid))
        eid += 1
        term = rng.choice(terms)
        # Include some NULL scores (dropped/incomplete) for D4+
        score: float | None = (
            None if (difficulty >= 4 and eid % 7 == 0) else round(rng.uniform(55.0, 99.0), 1)
        )
        inserts.append(
            f"INSERT INTO enrollments VALUES ({eid}, {sid}, {cid}, {_sql_lit(term)}, {_sql_lit(score)});"
        )

    script = "\n".join([*ddl, *inserts])
    schema_desc = (
        "Tables:\n"
        "- students(student_id, name, major, grad_year)\n"
        "- courses(course_id, code, dept, credits)\n"
        "- enrollments(enroll_id, student_id, course_id, term, score)"
    )

    if difficulty == 1:
        target_year = rng.choice([2025, 2026, 2027])
        target_major = rng.choice(depts)
        ref_sql = (
            "SELECT student_id, name FROM students "
            f"WHERE major = {_sql_lit(target_major)} AND grad_year = {target_year};"
        )
        prompt = (
            f"List `(student_id, name)` for students whose `major = '{target_major}'` and "
            f"`grad_year = {target_year}`. Order does not matter."
        )
        order_sensitive = False
    elif difficulty == 2:
        target_term = rng.choice(terms)
        ref_sql = (
            "SELECT s.major, COUNT(e.enroll_id) AS graded_count, ROUND(AVG(e.score), 2) AS avg_score "
            "FROM enrollments e JOIN students s ON e.student_id = s.student_id "
            f"WHERE e.term = {_sql_lit(target_term)} AND e.score IS NOT NULL "
            "GROUP BY s.major;"
        )
        prompt = (
            f"For term `{target_term}`, return `(major, graded_count, avg_score)` grouped by student `major`, "
            "excluding NULL scores and rounding `avg_score` to 2 decimals. Order does not matter."
        )
        order_sensitive = False
    elif difficulty == 3:
        top_k = rng.choice([3, 4])
        ref_sql = (
            "SELECT c.code, c.dept, ROUND(AVG(e.score), 2) AS mean_score "
            "FROM enrollments e JOIN courses c ON e.course_id = c.course_id "
            "WHERE e.score IS NOT NULL "
            "GROUP BY c.course_id, c.code, c.dept "
            "ORDER BY mean_score DESC, c.code ASC "
            f"LIMIT {top_k};"
        )
        prompt = (
            f"Return the top {top_k} courses `(code, dept, mean_score)` by average non-NULL score "
            "rounded to 2 decimals. Order by `mean_score` descending, then `code` ascending."
        )
        order_sensitive = True
    elif difficulty == 4:
        min_courses = 2
        ref_sql = (
            "SELECT s.student_id, s.name, SUM(c.credits) AS earned_credits, "
            "ROUND(SUM(e.score * c.credits) / SUM(c.credits), 2) AS weighted_avg "
            "FROM students s "
            "JOIN enrollments e ON s.student_id = e.student_id AND e.score IS NOT NULL "
            "JOIN courses c ON e.course_id = c.course_id "
            "GROUP BY s.student_id, s.name "
            f"HAVING COUNT(e.enroll_id) >= {min_courses} "
            "ORDER BY weighted_avg DESC, s.student_id ASC;"
        )
        prompt = (
            f"For students with at least {min_courses} graded (non-NULL) enrollments, compute "
            "`(student_id, name, earned_credits, weighted_avg)` where `weighted_avg` is credit-weighted "
            "mean score rounded to 2 decimals. Order by `weighted_avg` descending, then `student_id` ascending."
        )
        order_sensitive = True
    else:
        top_k = rng.choice([3, 4])
        ref_sql = (
            "WITH student_avg AS ("
            "  SELECT s.student_id, s.name, s.major, ROUND(AVG(e.score), 2) AS avg_score "
            "  FROM students s JOIN enrollments e ON s.student_id = e.student_id "
            "  WHERE e.score IS NOT NULL "
            "  GROUP BY s.student_id, s.name, s.major"
            "), major_avg AS ("
            "  SELECT major, AVG(avg_score) AS maj_mean FROM student_avg GROUP BY major"
            ") "
            "SELECT sa.student_id, sa.name, sa.major, sa.avg_score "
            "FROM student_avg sa JOIN major_avg ma ON sa.major = ma.major "
            "WHERE sa.avg_score > ma.maj_mean "
            "ORDER BY sa.avg_score DESC, sa.student_id ASC "
            f"LIMIT {top_k};"
        )
        prompt = (
            f"Return up to {top_k} students `(student_id, name, major, avg_score)` whose non-NULL "
            "average score (`ROUND(AVG(score), 2)`) strictly exceeds their own major's average of student averages. "
            "Order by `avg_score` descending, then `student_id` ascending."
        )
        order_sensitive = True

    cols, rows = _exec_script_and_query(script, ref_sql)
    # Guarantee non-empty result set in D1 if rare filter had 0 matches
    if not rows and difficulty == 1:
        fallback_sql = "SELECT student_id, name FROM students WHERE grad_year = 2026;"
        cols, rows = _exec_script_and_query(script, fallback_sql)
        ref_sql = fallback_sql
        prompt = "List `(student_id, name)` for all students with `grad_year = 2026`. Order does not matter."

    return GeneratedSQLTask(
        domain="university",
        difficulty=difficulty,
        prompt=prompt,
        schema_description=schema_desc,
        sql_script=script,
        reference_sql=ref_sql,
        expected_columns=cols,
        expected_rows=rows,
        order_sensitive=order_sensitive,
    )


def generate_sql_task(rng: random.Random, difficulty: int) -> GeneratedSQLTask:
    """Generate a deterministic SQL task using `rng` and `difficulty` in 1..5."""
    builder = rng.choice([_build_ecommerce_sql, _build_university_sql])
    return builder(rng, difficulty)
