"""离线事实判定。只比较同一断言里的数值、局部单位和显式组别。"""
import re
import unicodedata
from typing import NamedTuple


ALIASES = {
    "人": ("人", "名", "位"), "次": ("次", "例"), "岁": ("岁",),
    "年": ("年",), "个月": ("个月", "月"), "天": ("天", "日"),
    "小时": ("小时", "h"), "%": ("%", "％"), "个": ("个",),
}
_NUM = re.compile(r"[-+]?(?:\d{1,3}(?:[, ]\d{3})+|\d+)(?:\.\d+)?")
_DIGITS = "零一二三四五六七八九"
_GROUP = re.compile(r"(?<![a-z\d])([a-z][a-z\d_-]*|[甲乙丙丁])\s*组(?:别)?[^\d。，,；：:]{0,10}$")
_LABEL = re.compile(r"(?<![a-z\d])([a-z][a-z\d_-]*|[甲乙丙丁])\s*(?:为|有|共|使用|用了|纳入|[:=])?\s*$")
_BOUNDS = {
    ">": ("超过", "多于", "大于", "高于", ">"), "<": ("不到", "小于", "低于", "少于", "<"),
    ">=": ("至少", "不低于", "不少于", "≥", ">="), "<=": ("至多", "不超过", "不高于", "≤", "<="),
}


class _Amount(NamedTuple):
    value: float
    unit: str
    group: str
    bound: str


def _integer(m):
    """转换量词前的中文整数，保留其余汉字。"""
    total = n = 0
    for ch in m[0].replace("两", "二").replace("〇", "零"):
        if ch in _DIGITS:
            n = 10 * n + _DIGITS.index(ch)
        else:
            total += (n or 1) * {"十": 10, "百": 100, "千": 1000}[ch]
            n = 0
    return str(total + n)


def _clean(text, units):
    s = unicodedata.normalize("NFKC", text).lower().replace("−", "-")
    s = re.sub(r"(?m)^\s*(?:[-*]\s+|\d+[.、](?!\d))", "", s)
    s = re.sub(r"(?:图|表|figure|fig\.?|table)\s*\d+[a-z]?|\b(?:p|pp)\.\s*\d+", " ", s)
    s = re.sub(r"(?<=[a-z])\s+(?:19|20)\d\d(?!\d|\s*(?:" + units + "))", " ", s)
    s = re.sub(r"(?<=\d)\s*[-–—~至到]\s*(?=\d)", "至", s)
    s = re.sub(r"[–—](?=\d)", "-", s)
    s = re.sub(r"百分之\s*(\d+(?:\.\d+)?)", r"\1%", s)
    return re.sub(r"[零〇一二两三四五六七八九十百千]+(?=\s*(?:" + units + "))", _integer, s)


def _amounts(text, pattern):
    s = _clean(text, pattern)
    values = []
    for m in _NUM.finditer(s):
        prefix, tail = s[:m.start()].rstrip(), s[m.end():].lstrip()
        if re.search(r"(?:不是|并非|而非|不等于|≠|不为)$", prefix):
            continue  # 不能用被否定的数值补齐目标
        if m.start() and re.match(r"[a-z_]", s[m.start()-1]):
            continue  # 字母数字标识符
        value = float(m[0].replace(",", "").replace(" ", ""))
        # 两端共用单位，例如 3–6 天。单位不得从其他数值借用。
        tail = re.sub(r"^至" + _NUM.pattern + r"\s*", "", tail)
        unit = re.match(pattern, tail)
        unit = unit[0] if unit else ""
        if unit == "%" and re.search(r"(?:下降|减少|降低|下跌)(?:了|约|为|至多)*$", prefix):
            value = -abs(value)
        label = _GROUP.search(prefix) or _LABEL.search(prefix)
        group = label[1] if label and label[1] not in ("n", "ci", "p") else ""
        bound = next((k for k in ("<=", ">=", "<", ">") if prefix.endswith(_BOUNDS[k])), "")
        values.append(_Amount(value, unit, group, bound))
    return values


def match(text, answer, units, tolerance):
    """无数值返回 None。明确错误与缺少局部单位等未决情况分开返回。"""
    if units == "qualitative" and not re.search(r"\d", text):
        return None  # “一个符号代表一次操作”应判断含义，不能仅匹配量词
    declared = [u.strip().lower() for u in units.split("/") if u.strip() and u != "qualitative"]
    aliases = {a: k for k, group in ALIASES.items() for a in group}
    pattern = "|".join(map(re.escape, sorted(set(aliases) | set(declared), key=lambda u: (-len(u), u))))
    wanted = _amounts(text, pattern)
    if not wanted:
        return None
    got = _amounts(answer, pattern)
    # 先约束有单位和组别的值。相同的数值也不能在同一事实中重复使用。
    review = ""
    absolute, relative = tolerance
    for value, unit, label, bound in sorted(wanted, key=lambda x: (bool(x.group), bool(x.unit)), reverse=True):
        if not unit and len(declared) == 1 and len(wanted) == 1:
            unit = declared[0]
        margin = absolute + abs(value) * relative
        matches = [v for v in got if abs(value - v.value) <= margin + 1e-10
                   and value * v.value >= 0]
        if not matches:
            return "missing_value"
        if label:
            matches = [v for v in matches if not v.group or label == v.group]
            if not matches:
                return "group_mismatch"
        matches = [v for v in matches if not (bound and v.bound) or bound[0] == v.bound[0]]
        if not matches:
            return "bound_mismatch"
        compatible = [v for v in matches if not unit or aliases.get(unit, unit) == aliases.get(v.unit, v.unit)]
        if not compatible:
            compatible = [v for v in matches if not v.unit]
            if not compatible:
                return "unit_mismatch"
            review = "unit_unclear"
        best = min(compatible, key=lambda v: (v.group != label, v.bound != bound, abs(value - v.value)))
        if best.bound != bound:
            review = "bound_unclear"
        if label and not best.group and re.search(re.escape(label) + r"\s*组", text.lower()):
            review = "group_unclear"
        got.remove(best)
    if "%/年" in units and not re.search(r"每年|年均|年化|[/／]\s*年", answer):
        review = "unit_unclear"
    return review or "matched"
