"""The read-out of ledger 0050, as amended by 0051 (descriptive, nothing sealed): controls on the own run's weight change, read on float32 caches.
Every number is recomputed here from the per-token values in the readers' records
(`tools/weight_controls.py`), and a record that is missing, short, twice there or outside a registered limit is refused.

Per kept step and text, a reader's value is (B1): the median over the sequences of the mean KL per token. Per arm: every
draw, their mean, least and greatest. The ratios are taken on the means:
  trained over each control, and gauss over whole (0042's noise), as numbers;
  rotation / gauss, signs / gauss and signs / rotation, which are called different only if no draw of one arm lies among the
  draws of the other.
A reader within `floor_factor` of its floor is at the floor (0012); its floor is the larger of its own (one pass of the prefix
against two) and step 0's under jitter. Such a draw counts as `floor_factor` times its floor where an arm with it bounds a
ratio: over it the ratio is a lower bound, under it an upper bound, and with one on each side it is unread and no arm is called
different.
Per arm it names the matrix and the vector that miss their size most, and what that miss moves the part of a quadratic reading
that the tensor carries alone (0051). Where a reader has a vector further off than `vector_size`, it is named and the arms, the
ratios and the comparisons are given a second time without such readers. `--earlier DIR` sets the readers beside those of a run that ended early: same weights, and the ratio of the values.
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
import tomllib
from pathlib import Path

from lag_ladder import REPO_ROOT

CONFIG = Path("config") / "ownrun_weight_controls.toml"
SCHEMA = "weight-controls-v1"
SINGLE = ("trained", "equal")
CONTROLS = ("equal", "whole", "gauss", "signs", "rotation")
LIMITS = (("matrix", "matrix_size"), ("vector", "vector_size"), ("spectrum", "spectrum"), ("lean", "lean_max"),
          ("cosine", "matrix_cosine_max"), ("vector_cosine", "vector_cosine_max"), ("single", "single_size"), ("vector_single", "vector_size"))
OWN_SIZE = {("equal", "matrix"): "equal_matrix_size", ("gauss", "vector"): "drawn_vector_size", ("rotation", "vector"): "drawn_vector_size"}      # 0051
HELD = {"trained": (), "whole": ("cosine",), "equal": ("matrix",), "gauss": ("matrix", "lean", "cosine"),
        "signs": ("matrix", "lean", "cosine", "single"), "rotation": ("matrix", "lean", "cosine", "spectrum")}
PAIRS = (("rotation", "gauss"), ("signs", "gauss"), ("signs", "rotation"))


def _refuse(msg: str) -> ValueError:
    return ValueError(f"summarize_weight_controls REFUSED: {msg}")


def load_config(path: Path) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))["weight_controls"]


def planned(cfg: dict) -> dict:
    """{reader name: (arm, step, draw)} from the configuration."""
    out = {}
    for arm, per in cfg["draws"].items():
        for g, n in per.items():
            for i in range(n):
                out[f"{arm}-{g}" if arm in SINGLE else f"{arm}-{g}-{i}"] = (arm, int(g), i)
    return out


def seed_of(arm: str, step: int, draw: int, key: str) -> int | None:
    """The registered seed of a draw, as the tool derives it."""
    if arm in SINGLE:
        return None
    return draw if arm == "whole" else int.from_bytes(hashlib.sha256(f"{key}/{arm}/{step}/{draw}".encode()).digest()[:8], "big") >> 1


def _median(rows: list[dict], key: str) -> float:
    return statistics.median(math.fsum(r[key]) / len(r[key]) for r in rows)


def read_reader(rec: dict, name: str, plan: tuple, cfg: dict, jitter: dict) -> dict:
    """One record, checked: {text: {value, floor, at_floor, ...}} and what its making recorded."""
    arm, step, draw = plan
    made, lim = rec["made"], cfg["limits"]
    if rec.get("schema") != SCHEMA or rec["reader"] != name or (made["arm"], made["step"], made["draw"]) != plan:
        raise _refuse(f"{name}: the record is not this reader's")
    if made["seed"] != seed_of(arm, step, draw, cfg["seed_key"]):
        raise _refuse(f"{name}: not the registered seed")
    over = [k for k, lk in LIMITS if not made["worst"][k][0] <= lim[OWN_SIZE.get((arm, k), lk)]]
    if over or not made["whole_size_miss"] <= lim["whole_size"]:
        raise _refuse(f"{name}: outside a registered limit ({', '.join(over) or 'whole'})")
    unheld = [k for k in HELD[arm] if made["worst"][k][2] != cfg["matrices"]]
    if unheld:
        raise _refuse(f"{name}: not every matrix was held to {', '.join(unheld)}")
    if arm == "equal" and not abs(made["cosine_with_trained"] - lim["equal_cosine"][str(step)]) <= lim["equal_cosine_off"]:
        raise _refuse(f"{name}: a cosine of {made['cosine_with_trained']:.4f} with the trained change")
    if arm not in SINGLE and not abs(made["cosine_with_trained"]) <= lim["cosine_max"]:
        raise _refuse(f"{name}: a control with a cosine of {made['cosine_with_trained']:.2e} with the trained change")
    want = {"trained": cfg["weights_sha256"].get(str(step)), "whole": cfg["noise_sha256"].get(f"{step}-{draw}")}
    if arm in want and made["weights_sha256"] != want[arm]:
        raise _refuse(f"{name}: its weights are not the recorded ones")
    texts, seen = {}, {}
    if len(rec["rows"]) != sum(t["rows"][1] - t["rows"][0] for t in cfg["texts"]):
        raise _refuse(f"{name}: the sequences are not the registered ones")
    for t in cfg["texts"]:
        rows = [r for r in rec["rows"] if r["text"] == t["name"]]
        if [r["seq"] for r in rows] != list(range(*t["rows"])):
            raise _refuse(f"{name}: the sequences on {t['name']} are not the registered ones")
        keys = ["kl", "floor"] + (["kl16", "floor16", "scrambled"] if arm == "trained" else [])
        for r in rows:
            if "prefix_len" in t and (r["prefix_len"], r["tokens"]) != (t["prefix_len"], t["length"] - t["prefix_len"]):
                raise _refuse(f"{name}: {t['name']} sequence {r['seq']} was cut at another place")
            seen[(t["name"], r["seq"])] = (r["prefix_len"], r["tokens"], r["row_sha256"])
            for k in keys:
                if len(r[k]) != r["tokens"] or not all(math.isfinite(v) for v in r[k]):
                    raise _refuse(f"{name}: {k} on {t['name']} sequence {r['seq']} is short or not finite")
        v, f = _median(rows, "kl"), max(_median(rows, "floor"), jitter[t["name"]]["jitter"])
        texts[t["name"]] = {"value": v, "floor": f, "at_floor": v <= lim["floor_factor"] * f,
                            "ceiling": max(v, lim["floor_factor"] * f)}
        if arm == "trained":
            if any(r["identity"] != 0 for r in rows):
                raise _refuse(f"{name}: identity is not 0 on {t['name']}")
            texts[t["name"]] |= {"float16": _median(rows, "kl16"), "float16_floor": _median(rows, "floor16"),
                                 "scrambled": _median(rows, "scrambled")}
            if not texts[t["name"]]["scrambled"] >= lim["scrambled_min"]:
                raise _refuse(f"{name}: the scrambled cache reads under {lim['scrambled_min']} on {t['name']}")
    if arm == "trained" and not abs(texts["rollout"]["float16"] / lim["path"][str(step)] - 1) <= lim["path_rel"]:
        raise _refuse(f"{name}: the float16 path does not give 0044's reading")
    return {"name": name, "texts": texts, "made": made, "seen": seen}


def arm_of(readers: list[dict], text: str) -> dict:
    v = [r["texts"][text]["value"] for r in readers]
    top = [r["texts"][text]["ceiling"] if r["texts"][text]["at_floor"] else r["texts"][text]["value"] for r in readers]
    return {"draws": v, "mean": math.fsum(v) / len(v), "least": min(v), "greatest": max(v),
            "at_floor": sum(r["texts"][text]["at_floor"] for r in readers), "mean_ceiling": math.fsum(top) / len(top)}


def ratio(a: dict, b: dict) -> dict:
    """a over b on the means, with the bound a floor makes of it."""
    if a["at_floor"] and b["at_floor"]:
        return {"value": None, "bound": "unread"}
    bound = "lower" if b["at_floor"] else "upper" if a["at_floor"] else None
    return {"value": a["mean_ceiling"] / b["mean_ceiling"], "bound": bound}       # without a floor the ceiling is the mean


def apart(a: dict, b: dict) -> bool | None:
    """None when a draw of either arm is at its floor: its place among the others is rounding."""
    if a["at_floor"] or b["at_floor"]:
        return None
    return a["least"] > b["greatest"] or b["least"] > a["greatest"]


def compare(at: dict, text: str) -> dict:
    """The arms on one text, the ratios and the comparisons, from the readers given."""
    arms = {a: arm_of(rs, text) for a, rs in at.items() if rs}
    return {"arms": arms, "trained_over": {a: ratio(arms["trained"], arms[a]) for a in CONTROLS if a in arms},
            "gauss_over_whole": ratio(arms["gauss"], arms["whole"]) if "gauss" in arms and "whole" in arms else None,
            "pairs": {f"{a}/{b}": {**ratio(arms[a], arms[b]), "apart": apart(arms[a], arms[b])}
                      for a, b in PAIRS if a in arms and b in arms}}


def size_misses(readers: list[dict]) -> dict:
    """Over an arm's readers, the matrix and the vector furthest off their size, and what that moves a square: (1 + miss)^2 - 1."""
    out = {}
    for kind in ("matrix", "vector"):
        miss, name = max((r["made"]["worst"][kind][:2] for r in readers), key=lambda x: x[0])
        out[kind] = {"tensor": name, "miss": miss, "moves": (1 + miss) ** 2 - 1}
    return out


def beside(cfg: dict, results: Path, earlier: Path) -> dict:
    """{reader: {text: value here over value there}} for every reader the earlier run has on record. Not a part of any arm."""
    out = {}
    for p in sorted((earlier / "readers").glob("*.json")):
        a, b = (json.loads((d / "readers" / p.name).read_text(encoding="utf-8")) for d in (results, earlier))
        if a["made"]["weights_sha256"] != b["made"]["weights_sha256"]:
            raise _refuse(f"{p.stem}: the earlier run read other weights")
        out[p.stem] = {}
        for t in (x["name"] for x in cfg["texts"]):
            x, y = ([r for r in rec["rows"] if r["text"] == t] for rec in (a, b))
            if [(r["seq"], r["row_sha256"], r["prefix_len"], r["tokens"]) for r in x] != [(r["seq"], r["row_sha256"], r["prefix_len"], r["tokens"]) for r in y]:
                raise _refuse(f"{p.stem}: the earlier run read other tokens on {t}")
            out[p.stem][t] = _median(x, "kl") / _median(y, "kl")
    if not out:
        raise _refuse(f"no reader on record in {earlier}")
    return out


def summarize(cfg: dict, results: Path) -> dict:
    env = json.loads((results / "run.json").read_text(encoding="utf-8"))
    if env.get("schema") != SCHEMA or env["registered_by"] != cfg["registered_by"]:
        raise _refuse("run.json is not of this entry")
    if not all(v <= cfg["limits"]["floor_max"] for f in env["step_0_floor"].values() for v in f.values()):
        raise _refuse("step 0's floor is over the registered limit")
    plan, got = planned(cfg), {}
    on_disk = {p.stem for p in (results / "readers").glob("*.json")}
    if on_disk != set(plan):
        raise _refuse(f"readers missing {sorted(set(plan) - on_disk)}, not planned {sorted(on_disk - set(plan))}")
    for name, p in plan.items():
        got[name] = read_reader(json.loads((results / "readers" / f"{name}.json").read_text(encoding="utf-8")), name, p, cfg, env["step_0_floor"])
    if len({json.dumps(sorted((*k, *v) for k, v in r["seen"].items())) for r in got.values()}) != 1:
        raise _refuse("the readers did not read the same tokens")
    digests = [r["made"]["weights_sha256"] for r in got.values()]
    if len(set(digests)) != len(digests):
        raise _refuse("two readers have the same weights")
    out = {"registered_by": cfg["registered_by"], "run": env, "readers": len(got), "steps": {}}
    for g in sorted({s for _, s, _ in plan.values()}):
        at = {arm: [got[n] for n, (a, s, _) in plan.items() if (a, s) == (arm, g)] for arm in ("trained",) + CONTROLS}
        made = at["trained"][0]["made"]
        row = {"unchanged_share": made["unchanged"] / made["weights"], "texts": {},
               "cosine_equal": at["equal"][0]["made"]["cosine_with_trained"] if at["equal"] else None,
               "size_misses": {a: size_misses(rs) for a, rs in at.items() if rs and a not in ("trained", "whole")}}
        off = sorted(n for n, (a, s, _) in plan.items() if s == g and a in CONTROLS and a != "whole"
                     and got[n]["made"]["worst"]["vector"][0] > cfg["limits"]["vector_size"])
        near = {a: [r for r in rs if r["name"] not in off] for a, rs in at.items()}
        row["vector_off"] = off
        for t in (x["name"] for x in cfg["texts"]):
            tr = at["trained"][0]["texts"][t]
            row["texts"][t] = {"trained_float16": tr["float16"], "trained_floor": tr["floor"], "trained_float16_floor": tr["float16_floor"],
                               **compare(at, t), "without_vector_off": compare(near, t) if off else None}
        out["steps"][str(g)] = row
    return out


def render(s: dict) -> str:
    def f(r):
        return "  --  " if r is None or r["value"] is None else {"lower": ">", "upper": "<", "unread": "~"}.get(r["bound"], "") + f"{r['value']:.3g}"
    lines = [f"{s['readers']} readers; step 0 floor {s['run']['step_0_floor']}"]
    for g, row in s["steps"].items():
        lines.append(f"g={g}: unchanged weights {row['unchanged_share']:.4%}")
        for a, m in row["size_misses"].items():
            lines.append(f"  {a} is off its size by at most " + ", ".join(f"{x['miss']:.2e} in a {k} ({x['tensor']}; moves its square by {x['moves']:.2e})" for k, x in m.items()))
        for t, x in row["texts"].items():
            lines.append(f"  {t}: trained {x['arms']['trained']['mean']:.4e} (float16 caches {x['trained_float16']:.4e})")
            for a, v in x["arms"].items():
                if a != "trained":
                    lines.append(f"    {a:9s}{v['mean']:.3e}  [{v['least']:.3e}, {v['greatest']:.3e}] n={len(v['draws'])}"
                                 f"  at floor {v['at_floor']}  trained over it {f(x['trained_over'][a])}")
            for k, v in x["pairs"].items():
                lines.append(f"    {k} {f(v)}: { {True: 'apart', False: 'the draws overlap', None: 'at the floor, no verdict'}[v['apart']]}")
            if x["gauss_over_whole"]:
                lines.append(f"    gauss/whole {f(x['gauss_over_whole'])}, no verdict")
            if x["without_vector_off"]:
                w = x["without_vector_off"]
                lines.append(f"    without {', '.join(row['vector_off'])}: " + ", ".join(f"{a} {w['arms'][a]['mean']:.3e} n={len(w['arms'][a]['draws'])}" for a in w["arms"] if a != "trained")
                             + "; " + ", ".join(f"{k} {f(v)} { {True: 'apart', False: 'overlap', None: 'no verdict'}[v['apart']]}" for k, v in w["pairs"].items()))
    for n, x in s.get("over_the_earlier_run", {}).items():
        lines.append(f"{n} over the earlier run: " + ", ".join(f"{t} {v:.6f}" for t, v in x.items()))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ledger 0050's read-out, recomputed from the readers' records")
    ap.add_argument("--results", default=None, help="default: the configuration's results_dir")
    ap.add_argument("--earlier", default=None, help="the results of a run that ended early, to set beside")
    a = ap.parse_args(argv)
    cfg = load_config(REPO_ROOT / CONFIG)
    results = Path(a.results) if a.results else REPO_ROOT / cfg["results_dir"]
    try:
        s = summarize(cfg, results)
        if a.earlier:
            s["over_the_earlier_run"] = beside(cfg, results, Path(a.earlier))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(str(e) if isinstance(e, ValueError) else f"summarize_weight_controls REFUSED: {e!r}", file=sys.stderr)
        return 2
    (results / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(render(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
