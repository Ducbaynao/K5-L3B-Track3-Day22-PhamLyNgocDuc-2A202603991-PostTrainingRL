"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng và ít nhất một ID.")

    grouped: dict[str, list[str]] = defaultdict(list)
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        if not (_is_finite_number(a[task_id]) and _is_finite_number(b[task_id])):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        family = families[task_id]
        if not _is_nonempty_str(family):
            raise ValueError("Tên họ phải là str khác rỗng.")
        grouped[family].append(task_id)

    family_deltas: list[list[float]] = []
    for family in sorted(grouped):
        ids = sorted(grouped[family])
        family_deltas.append([float(a[task_id]) - float(b[task_id]) for task_id in ids])

    total_n = len(a)
    point = sum(delta for deltas in family_deltas for delta in deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(group_rows: list[dict], pair_samples: dict[str, list[dict]], k_values: list[int]) -> dict:
    n_rows = len(group_rows)
    greedy_rows = [row for row in group_rows if row["greedy"]]
    result: dict[str, float] = {}
    for k in k_values:
        scores = []
        for sampled_rows in pair_samples.values():
            n = len(sampled_rows)
            c = sum(row["correct"] for row in sampled_rows)
            scores.append(pass_at_k(n, c, k))
        result[f"pass_at_{k}"] = sum(scores) / len(scores)
    result["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
    result["format_rate"] = sum(int(row["formatted"]) for row in group_rows) / n_rows
    result["truncation_rate"] = sum(int(row["truncated"]) for row in group_rows) / n_rows
    result["mean_length"] = sum(row["length"] for row in group_rows) / n_rows
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, dict, set)):
        raise ValueError("k_list phải là dãy int dương.")
    try:
        k_values = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương.") from error
    if not k_values or not all(_is_int(k) and k > 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list phải là dãy int dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    pair_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for str_key in ("checkpoint", "family", "id"):
            if not _is_nonempty_str(row.get(str_key)):
                raise ValueError(f"{str_key} phải là str khác rỗng.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        for bool_key in ("greedy", "formatted", "truncated"):
            if type(row.get(bool_key)) is not bool:
                raise ValueError(f"{bool_key} phải là bool.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")

        key = (row["checkpoint"], row["id"])
        if key in pair_family and pair_family[key] != row["family"]:
            raise ValueError("Mỗi cặp checkpoint và id chỉ được có một họ.")
        pair_family[key] = row["family"]
        if row["sample_idx"] in pair_sample_idxs[key]:
            raise ValueError("Không được trùng sample_idx trong cùng cặp checkpoint và id.")
        pair_sample_idxs[key].add(row["sample_idx"])
        pair_rows[key].append(row)

    by_ckpt_rows: dict[str, list[dict]] = defaultdict(list)
    by_ckpt_samples: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    by_ckpt_fam_rows: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    by_ckpt_fam_samples: dict[str, dict[str, dict[str, list[dict]]]] = defaultdict(lambda: defaultdict(dict))

    max_k = max(k_values)
    for (ckpt, task_id), grp_rows in pair_rows.items():
        greedy_count = sum(1 for r in grp_rows if r["greedy"])
        sampled = [r for r in grp_rows if not r["greedy"]]
        if greedy_count != 1 or len(sampled) < 1:
            raise ValueError("Mỗi cặp checkpoint và id phải có đúng 1 greedy và ít nhất 1 mẫu thường.")
        if max_k > len(sampled):
            raise ValueError("k không được vượt quá số mẫu thường của mọi cặp.")
        family = pair_family[(ckpt, task_id)]
        by_ckpt_rows[ckpt].extend(grp_rows)
        by_ckpt_samples[ckpt][task_id] = sampled
        by_ckpt_fam_rows[ckpt][family].extend(grp_rows)
        by_ckpt_fam_samples[ckpt][family][task_id] = sampled

    summaries: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt_rows):
        ckpt_summary = _aggregate_group(by_ckpt_rows[ckpt], by_ckpt_samples[ckpt], k_values)
        ckpt_summary["by_family"] = {
            family: _aggregate_group(by_ckpt_fam_rows[ckpt][family], by_ckpt_fam_samples[ckpt][family], k_values)
            for family in sorted(by_ckpt_fam_rows[ckpt])
        }
        summaries[ckpt] = ckpt_summary
    return summaries
