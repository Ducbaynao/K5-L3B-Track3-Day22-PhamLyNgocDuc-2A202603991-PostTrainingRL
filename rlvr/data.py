"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_VALID_SPLITS = frozenset(_SPLIT_PRIORITY)


def _parse_expr(expr: str):
    """Parse an integer arithmetic expression (+, -, *, parentheses, unary - before literal)."""
    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_add_sub():
        nonlocal pos
        left = parse_mul()
        while True:
            skip_ws()
            if pos < n and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_mul()
                left = (op, left, right)
            else:
                break
        return left

    def parse_mul():
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                left = ("*", left, right)
            else:
                break
        return left

    def parse_factor():
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression.")
        if expr[pos] == "(":
            pos += 1
            node = parse_add_sub()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis.")
            pos += 1
            return node
        start = pos
        if expr[pos] == "-":
            pos += 1
            if pos >= n or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Unary minus must immediately precede an ASCII integer literal.")
        if pos >= n or not ("0" <= expr[pos] <= "9"):
            raise ValueError(f"Expected integer literal at position {pos}.")
        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1
        return int(expr[start:pos])

    tree = parse_add_sub()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character at position {pos}.")
    return tree


def _canonical_expr(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left_str = _canonical_expr(left)
    right_str = _canonical_expr(right)
    if op in {"+", "*"} and right_str < left_str:
        left_str, right_str = right_str, left_str
    return f"({left_str}{op}{right_str})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str.")
    tree = _parse_expr(expr)
    return _canonical_expr(tree)


def _is_valid_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    seen_ids: set[str] = set()
    validated: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate entry must be a dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Passrate row id must be a non-empty str.")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate passrate id: {row_id}")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("Passrate row family must be a non-empty str.")
        if not _is_valid_int(c) or not (0 <= c <= 8):
            raise ValueError(f"Invalid c value for {row_id}: {c!r}")
        if "n" in row:
            row_n = row["n"]
            if not _is_valid_int(row_n) or row_n != 8:
                raise ValueError(f"Invalid n value for {row_id}: {row_n!r}")
        validated.append(row)
    return validated


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    heldout_set = set(heldout_families)
    prepared: list[tuple[str, int, str, str, str, str, dict]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Row id must be a non-empty str.")
        if not isinstance(family, str) or not family:
            raise ValueError("Row family must be a non-empty str.")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str.")
        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("Row prompt must be a list of message dicts.")
        if not isinstance(orig_split, str) or orig_split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {orig_split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if orig_split == "heldout":
                raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'.")
            target_split = orig_split

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Row contains non-JSON-serializable values.") from exc

        prepared.append((row_id, _SPLIT_PRIORITY[target_split], canonical_json, target_split, p_hash, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for row_id, _, _, target_split, p_hash, fp, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite real number in [0, 1].")
    p_val = float(p)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError("p must be a finite real number in [0, 1].")
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1.")

    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_valid_int(n) or n < 0:
        raise ValueError("n must be a non-negative int.")
    if not _is_valid_int(lo) or not _is_valid_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool.")

    validated = _validate_passrates(passrates)
    eligible = [row for row in validated if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible items ({len(eligible)}) to select {n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    family_names = sorted(by_family.keys())
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            if by_family[family]:
                selected.append(by_family[family].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1.")

    validated = _validate_passrates(passrates)
    c_by_id = {row["id"]: row["c"] for row in validated}

    seen_query_ids: set[str] = set()
    query_ids: list[str] = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in c_by_id:
            raise ValueError(f"Unknown or invalid id: {task_id!r}")
        if task_id in seen_query_ids:
            raise ValueError(f"Duplicate id in ids: {task_id!r}")
        seen_query_ids.add(task_id)
        query_ids.append(task_id)

    if not query_ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in query_ids)
    return total / len(query_ids)
