"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if type(row.get("label")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
        if not row["label"]:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    total = len(negatives)
    return {"weak": weak_fp / total, "strict": strict_fp / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            val = row.get(key)
            if not isinstance(val, str) or not val:
                raise ValueError(f"{key} phải là str khác rỗng.")
        for key in ("text", "answer"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{key} phải là str.")
        sample_idx = row.get("sample_idx")
        if type(sample_idx) is not int:
            raise ValueError("sample_idx phải là int.")
        if type(row.get("greedy")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("greedy và truncated phải là bool.")

        task_id = row["id"]
        family = row["family"]
        if task_id in id_family and id_family[task_id] != family:
            raise ValueError("Mỗi ID chỉ được thuộc một họ.")
        id_family[task_id] = family

        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError("Cặp id và sample_idx không được lặp.")
        seen_pairs.add(pair)

        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        by_family_id[family][task_id].append(delta)

    if not by_family_id:
        return {}

    return {
        family: sum(sum(deltas) / len(deltas) for deltas in id_map.values()) / len(id_map)
        for family, id_map in sorted(by_family_id.items())
    }
